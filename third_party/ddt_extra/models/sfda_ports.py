"""Method-specific pieces for the same-backbone SFDA comparison on Deformable-DETR.

Every method in the camera-ready "same backbone" table (CGSA, WSCo, MIC,
Adaptive Teacher; DDT and TITAN already live here) shares one detector
(`models/deformable_detr.py`, ResNet-50 + Def-DETR), one source checkpoint,
one data pipeline (`datasets/augmentations.py` weak/strong), one criterion
(`models/criterion.py`) and one optimiser recipe. Only the adaptation
mechanism differs, and those mechanisms live in this file so each port is
auditable against the upstream code it was taken from:

  CGSA  (2026, RT-DETRv2)            sota_baselines/CGSA/src/{zoo/rtdetr/rtdetrv2_decoder.py,
                                       zoo/rtdetr/rtdetrv2_criterion.py, solver/det_engine.py}
  WSCo  (PR'25 / arXiv 2410.05557,     baselines/WSCo/detectron2/modeling/meta_arch/
         Faster R-CNN R50-C4)          {student_sfda_rcnn_wscol.py, losses.py, memorybank.py}
  MIC   (2023, Faster R-CNN)        lhoyer/MIC det config e2e_da_faster_rcnn_R_50_FPN_masking_cs.yaml
  AT    (2022, Faster R-CNN)        setup/sota_baselines/setup_adaptive_teacher.sh (paper run config)

Where a Faster R-CNN concept has no literal Def-DETR counterpart the mapping is:
  RPN proposal / RoI feature  ->  decoder object query / its last-layer hidden state
  "same proposal in teacher and student" -> Hungarian box match between the two
                                            models' query sets (see match_queries_to_boxes)
  softmax over C+1 classes    ->  [sigmoid logits, 0] (a 2-way softmax of [z, 0] equals
                                  sigmoid(z) for C = 1, which every dataset here is)
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import nms, box_iou
from scipy.optimize import linear_sum_assignment

from utils.box_utils import box_cxcywh_to_xyxy, generalized_box_iou
from models.hsa_model import hsa_forward


# =============================================================================
# CGSA: HSA slot fusion into the decoder content queries
# (verbatim from rtdetrv2_decoder.py; zero-init option is the port's own)
# =============================================================================
class SlotMapperMLP_tgt(nn.Module):
    """slot (B,1,D) -> (B, segment_length, D)."""

    def __init__(self, d_model, segment_length, hidden_dim=512, zero_init=True):
        super().__init__()
        self.segment_length = segment_length
        self.net = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, d_model * segment_length)
        )
        if zero_init:
            # CGSA trains the mapper during its HSA source-pretraining stage. The
            # same-backbone protocol starts every method from ONE source checkpoint
            # that never saw slots, so the mapper starts as an exact identity
            # (fused query == original query) and grows in during adaptation.
            nn.init.zeros_(self.net[2].weight)
            nn.init.zeros_(self.net[2].bias)

    def forward(self, slot):
        B, _, D = slot.shape
        slot = slot.squeeze(1)
        mapped = self.net(slot)
        return mapped.view(B, self.segment_length, D)


def fuse_tgt_slots_with_mlp(tgt, slots, slot_mapper):
    """tgt (B,Q,D) + per-segment mapped slots (B,S,D); Q must be divisible by S."""
    segment_length = tgt.size(1) // slots.size(1)
    num_segments = slots.size(1)
    fused_segments = []
    for i in range(num_segments):
        start, end = i * segment_length, (i + 1) * segment_length
        tgt_segment = tgt[:, start:end, :]
        mapped_slot_i = slot_mapper(slots[:, i:i + 1, :])
        fused_segments.append(tgt_segment + mapped_slot_i)
    return torch.cat(fused_segments, dim=1)


class CGSCContrast(nn.Module):
    """Class-Guided Slot Contrast: port of RTDETRCriterionv2.loss_contrastive_das.

    q_feats: student last-layer decoder queries (B,N,D); weighted_slots: HSA's
    mask-weighted DINO features (B,S,768) projected to D; indices: Hungarian
    matches between queries and (pseudo) targets. Returns the UNWEIGHTED loss
    (upstream multiplies by weight_dict['loss_contrastive'] = 0.05) or None.
    At C = 1 the InfoNCE denominator contains only the positive, so the term is
    pure self-alignment; kept as-is.
    """

    def __init__(self, num_classes, hidden_dim=256, slot_feat_dim=768, temperature=0.07, momentum=0.9):
        super().__init__()
        self.num_classes = num_classes
        self.temperature = temperature
        self.momentum = momentum
        self.slot_proj = nn.Linear(slot_feat_dim, hidden_dim, bias=False)
        self.register_buffer("dataset_prototypes", torch.zeros(num_classes, hidden_dim))

    @staticmethod
    def _assign_slots_by_similarity(q_feats, slot_feats, use_hungarian=True):
        q_norm = F.normalize(q_feats, dim=-1)
        s_norm = F.normalize(slot_feats, dim=-1)
        sim = torch.einsum('bnd,bsd->bns', q_norm, s_norm)
        slot_idx = sim.argmax(dim=-1)
        if use_hungarian:
            for b in range(sim.size(0)):
                cost = -sim[b].detach().cpu().numpy()
                row, col = linear_sum_assignment(cost)
                slot_idx[b, torch.as_tensor(row, device=slot_idx.device)] = \
                    torch.as_tensor(col, device=slot_idx.device)
        idx_exp = slot_idx.unsqueeze(-1).expand(-1, -1, slot_feats.size(-1))
        return slot_feats.gather(1, idx_exp), slot_idx

    def forward(self, q_feats, weighted_slots, indices, targets):
        device = q_feats.device
        C, D = self.num_classes, q_feats.size(-1)
        slot_feats = F.normalize(self.slot_proj(weighted_slots), dim=-1)
        chosen_slot, _ = self._assign_slots_by_similarity(q_feats, slot_feats, use_hungarian=True)
        feat_tgt, feat_slot = q_feats, chosen_slot

        P_ST = torch.zeros(C, D, device=device)
        P_SS = torch.zeros(C, D, device=device)
        cnt_src = torch.zeros(C, device=device)
        for img_i, (I, J) in enumerate(indices):
            if I.numel() == 0:
                continue
            I, J = I.to(device), J.to(device)
            lbl = targets[img_i]["labels"][J]
            lbl = lbl[(0 <= lbl) & (lbl < C)]
            if lbl.numel() == 0:
                continue
            ft = feat_tgt[img_i, I[:lbl.size(0)]]
            fs = feat_slot[img_i, I[:lbl.size(0)]]
            for cls in lbl.unique():
                m = (lbl == cls)
                P_ST[cls] += ft[m].mean(0)
                P_SS[cls] += fs[m].mean(0)
                cnt_src[cls] += 1
        mask_src = cnt_src > 0
        if mask_src.any():
            P_ST[mask_src] /= cnt_src[mask_src].unsqueeze(-1)
            P_SS[mask_src] /= cnt_src[mask_src].unsqueeze(-1)

        update = cnt_src > 0
        proto_new = torch.where(cnt_src.unsqueeze(-1) > 0, P_ST, torch.zeros_like(P_ST))
        with torch.no_grad():
            self.dataset_prototypes[update] = (
                self.momentum * self.dataset_prototypes[update]
                + (1 - self.momentum) * proto_new[update].detach())

        if cnt_src.sum() <= 0:
            return None
        p_SS = F.normalize(P_SS, dim=-1)
        p_set = F.normalize(self.dataset_prototypes, dim=-1)
        loss, valid = 0., 0
        for cls in range(C):
            if cnt_src[cls] > 0:
                pos = torch.exp((p_SS[cls] @ p_set[cls]) / self.temperature)
                neg = torch.exp((p_SS @ p_set[cls])).sum()
                loss = loss + (-torch.log(pos / (neg + 1e-8)))
                valid += 1
        return loss / valid if valid else None


def apply_nms_to_pseudo_labels(logits, boxes, score_thresh=0.3, iou_thresh=0.5):
    """CGSA det_engine.apply_nms_to_pseudo_labels, verbatim (logits [Q,C], boxes cxcywh)."""
    scores, labels = logits.sigmoid().max(dim=-1)
    keep = scores > score_thresh
    scores, labels, boxes = scores[keep], labels[keep], boxes[keep]
    wh = boxes[:, 2:4]
    size_ok = (wh[:, 0] > 1e-3) & (wh[:, 1] > 1e-3)
    boxes, scores, labels = boxes[size_ok], scores[size_ok], labels[size_ok]
    boxes_xyxy = box_cxcywh_to_xyxy(boxes)
    keep_indices = []
    for cls in labels.unique():
        cls_mask = labels == cls
        cls_indices = nms(boxes_xyxy[cls_mask], scores[cls_mask], iou_thresh)
        keep_indices.append(torch.nonzero(cls_mask, as_tuple=True)[0][cls_indices])
    if len(keep_indices) == 0:
        return (torch.empty((0, 4), device=boxes.device),
                torch.empty((0,), dtype=torch.long, device=boxes.device),
                torch.empty((0,), device=boxes.device))
    keep_indices = torch.cat(keep_indices, dim=0)
    return boxes[keep_indices], labels[keep_indices], scores[keep_indices]


def cgsa_threshold(epoch, total_epochs, burn_epochs=0, t_max=0.55, t_min=0.4, method='cos',
                   fixed=0.4, beta=0.25):
    """CGSA DetSolver.get_threshold (cosine schedule from t_max down to t_min)."""
    if epoch < burn_epochs:
        return None
    step = epoch - burn_epochs
    total = max(1, total_epochs - burn_epochs)
    if method == 'fixed':
        return fixed
    if method == 'exp':
        return t_min + (t_max - t_min) * math.exp(-beta * step)
    if method == 'cos':
        return t_min + (t_max - t_min) * 0.5 * (1 + math.cos(math.pi * step / total))
    if method == 'sigmoid':
        x = step / total
        return t_min + (t_max - t_min) / (1.0 + math.exp(-10 * (x - 0.5)))
    raise ValueError(method)


def cgsa_ramped_decay(base_decay, n_updates, tau=2000):
    """RT-DETR ModelEMA decay_fn: decay * (1 - exp(-n/tau)). With one update per
    EPOCH (stock CGSA) this is ~5e-4 on the first update, i.e. the teacher is
    overwritten by the student -- the documented CGSA defect. Reproduced for the
    stock arm; the `emafix` arm uses a constant per-iteration decay instead."""
    return base_decay * (1 - math.exp(-n_updates / tau))


@torch.no_grad()
def ema_update_(teacher, student, decay):
    """teacher <- decay * teacher + (1 - decay) * student, over the state dict."""
    t_sd, s_sd = teacher.state_dict(), student.state_dict()
    for k, v in t_sd.items():
        if v.dtype.is_floating_point:
            v.mul_(decay).add_(s_sd[k].detach(), alpha=1 - decay)
        else:
            v.copy_(s_sd[k])


# =============================================================================
# WSCo
# =============================================================================
class WSCoHead(nn.Module):
    """Student-side projection stack: `CNN` (RoI 2048x7x7 -> 2048) + `fc_pol` (2048 -> 512).

    On Def-DETR the "RoI feature" is the 256-d decoder query, so `CNN` becomes
    an MLP 256 -> 1024 -> 2048 (same output width, same ReLU placement).
    `aux_cls` stands in for the detector's box predictor that upstream applies
    to CNN features inside the gradient-discrepancy term; upstream freezes that
    predictor for the term, so aux_cls is never trained and stays frozen too.
    """

    def __init__(self, in_dim=256, num_classes=1):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(in_dim, 1024), nn.ReLU(inplace=True), nn.Linear(1024, 2048))
        self.fc_pol = nn.Linear(2048, 512)
        self.aux_cls = nn.Linear(2048, num_classes + 1)
        for p in self.aux_cls.parameters():
            p.requires_grad_(False)

    def cnn(self, feats):
        return self.proj(feats)

    def pol(self, cnn_feats):
        return self.fc_pol(F.relu(cnn_feats))


class MemoryBank(nn.Module):
    """memorybank.py, verbatim semantics (per-class FIFO of teacher features + logits)."""

    def __init__(self, num_classes=1, capacity=10):
        super().__init__()
        self.num_classes = num_classes
        self.capacity = capacity
        self.reset()

    def update(self, features, logits, labels):
        for feature, logit, label in zip(features, logits, labels):
            label = int(label)
            if label not in self.memory:
                continue
            if len(self.memory[label]) >= self.capacity:
                self.memory[label].pop(0)
            self.memory[label].append((feature.detach(), logit.detach()))

    def read(self, num_samples_per_class=5):
        from random import sample
        feats, logits, labels = [], [], []
        for label, q in self.memory.items():
            n = min(num_samples_per_class, len(q))
            if n > 0:
                for f, l in sample(q, n):
                    feats.append(f)
                    logits.append(l)
                    labels.append(label)
        return feats, logits, labels

    def reset(self):
        self.memory = {label: [] for label in range(self.num_classes)}


def con_loss(s_feat, labels, temp, pos_weight_matrix=None, merge=None, alpha=0.5):
    """losses.con_loss, verbatim."""
    label_matrix = labels.unsqueeze(1) == labels.unsqueeze(0)
    mask = label_matrix.float()
    mask.fill_diagonal_(1)
    anchor_feat = F.normalize(s_feat, dim=1)
    ss_anchor_dot_contrast = torch.div(torch.matmul(anchor_feat, anchor_feat.T), temp)
    if pos_weight_matrix is not None and merge == 'weight':
        ss_anchor_dot_contrast = ss_anchor_dot_contrast * pos_weight_matrix
    logits_max, _ = torch.max(ss_anchor_dot_contrast, dim=1, keepdim=True)
    ss_graph_logits = ss_anchor_dot_contrast - logits_max.detach()
    ss_graph_all_logits = torch.exp(ss_graph_logits)
    ss_log_prob = ss_graph_logits - torch.log(ss_graph_all_logits.sum(1, keepdim=True))
    eps = 1e-5
    if merge == 'merge' and pos_weight_matrix is not None and pos_weight_matrix.sum() != 0:
        mask_hp = pos_weight_matrix
        mask_nhp = mask * (1 - pos_weight_matrix)
        pos_hp = (mask_hp * ss_log_prob).sum(1) / (mask_hp.sum(1) + eps)
        posn_hp = (mask_nhp * ss_log_prob).sum(1) / (mask_nhp.sum(1) + eps)
        loss_hp = - (temp / (temp * 2)) * pos_hp
        loss_nhp = - (temp / (temp * 2)) * posn_hp
        index_hp = torch.where(loss_hp != 0)[0]
        loss_hp = loss_hp[index_hp].mean() if index_hp.numel() else loss_hp.sum() * 0
        index_nhp = torch.where(loss_nhp != 0)[0]
        loss_nhp = loss_nhp[index_nhp].mean() if index_nhp.numel() else loss_nhp.sum() * 0
        return alpha * loss_hp + (1 - alpha) * loss_nhp
    ss_mean_log_prob_pos = (mask * ss_log_prob).sum(1) / mask.sum(1)
    ss_loss = - (temp / (temp * 2)) * ss_mean_log_prob_pos
    index = torch.where(ss_loss != 0)[0]
    return ss_loss[index].mean() if index.numel() else ss_loss.sum() * 0


def classify_samples(features, labels, num_class, th_con=1.0, merge=None):
    """student_sfda_rcnn_wscol.classify_samples (reliability matrix), verbatim semantics."""
    N = features.shape[0]
    features = F.normalize(features, dim=1)
    if merge == 'weight':
        weight_matrix = torch.ones(N, N, device=features.device)
    else:
        weight_matrix = torch.zeros(N, N, device=features.device)
        th_con = 1.0
    valid_idx = torch.where(labels != num_class)[0]
    for i in valid_idx:
        label_i = labels[i].item()
        same_class_mask = (labels == label_i)
        same_class_indices = same_class_mask.nonzero(as_tuple=False).squeeze(1)
        if same_class_indices.numel() <= 1:
            continue
        sim = torch.matmul(features, features[i])
        sim_masked = sim.clone()
        sim_masked[i] = -1e9
        topK = same_class_indices.numel() - 1
        topk_indices = torch.topk(sim_masked, k=topK).indices
        topk_mask = torch.zeros(N, dtype=torch.bool, device=features.device)
        topk_mask[topk_indices] = True
        trusted_pos_mask = topk_mask & same_class_mask
        trusted_pos_mask[i] = False
        non_trusted_pos_mask = same_class_mask.clone()
        non_trusted_pos_mask[i] = False
        non_trusted_pos_mask &= ~trusted_pos_mask
        weight_matrix[i][non_trusted_pos_mask] = th_con
    return weight_matrix


def pro_obtain_label(all_fea, aff, K, prototype, step, pro_index, fg_index, fg_labels, num_class):
    """student_sfda_rcnn_wscol.pro_obtain_label, verbatim (prototype-seeded k-means)."""
    act = len(pro_index) == num_class
    all_output = F.softmax(aff, dim=1)
    _, predict = torch.max(all_output, 1)
    all_fea = torch.cat((prototype, all_fea), dim=0)
    all_fea = torch.cat((all_fea, torch.ones(all_fea.size(0), 1, device=all_fea.device)), dim=1)
    all_fea = all_fea / (all_fea.norm(p=2, dim=1, keepdim=True))
    all_fea = all_fea.float()
    aff = all_output.float()
    prototype = all_fea[:K - 1]
    all_fea = all_fea[K - 1:]
    dd, labelset = None, None
    for i in range(step):
        initc = aff.T @ all_fea
        initc = initc / (1e-8 + aff.sum(axis=0)[:, None])
        if i == 0 and act:
            initc[:K - 1] = prototype
        cls_count = torch.eye(K, device=all_fea.device)[predict].sum(dim=0)
        ls = torch.nonzero(cls_count > 0).squeeze()
        if ls.dim() == 0:
            # every proposal landed in ONE cluster: keep the previous iteration's (dd, labelset) pair, which
            # stay consistent with each other (the count-term AnimalTrack WSCo run hit this at
            # epoch 7 and crashed at `labelset[pred_label]` below with a 0-dim labelset)
            break
        labelset = ls
        dd = torch.cdist(all_fea, initc[labelset], p=2)
        pred_label = dd.argmin(dim=1)
        predict = labelset[pred_label]
        predict[fg_index] = fg_labels
        aff = torch.eye(K, device=all_fea.device)[predict]
    if dd is None:
        return None, None, predict.int()
    pred_label = dd.argmin(dim=1)
    predict = labelset[pred_label]
    return dd, labelset, predict.int()


def obtain_label(all_fea, aff, K, step, fg_index, fg_labels):
    """student_sfda_rcnn_wscol.obtain_label, verbatim (cosine k-means on memory+proposals)."""
    device = all_fea.device
    all_output = F.softmax(aff, dim=1)
    _, predict = torch.max(all_output, 1)
    all_fea = torch.cat((all_fea, torch.ones(all_fea.size(0), 1, device=device)), dim=1)
    all_fea = all_fea / (all_fea.norm(p=2, dim=1, keepdim=True) + 1e-8)
    aff = all_output.clone().detach()
    predict = predict.clone().detach()
    dd, labelset = None, None
    for _ in range(step):
        initc = aff.T @ all_fea
        initc = initc / (1e-8 + aff.sum(dim=0, keepdim=True).T)
        cls_count = torch.eye(K, device=device)[predict].sum(dim=0)
        ls = torch.nonzero(cls_count > 0).squeeze()
        if ls.dim() == 0:
            break   # same guard as pro_obtain_label: keep the last consistent (dd, labelset)
        labelset = ls
        fea_norm = F.normalize(all_fea, p=2, dim=1)
        cent_norm = F.normalize(initc[labelset], p=2, dim=1)
        dd = 1 - torch.matmul(fea_norm, cent_norm.T)
        pred_label = dd.argmin(dim=1)
        predict = labelset[pred_label]
        predict[fg_index] = fg_labels
        aff = torch.eye(K, device=device)[predict]
    if dd is None:
        return None, None, predict.int()
    pred_label = dd.argmin(dim=1)
    predict = labelset[pred_label]
    return dd, labelset, predict.int()


def gradient_discrepancy_loss(params, lossa, lossb):
    """losses.gradient_discrepancy_loss over an explicit parameter list (upstream: model.CNN)."""
    grad_losses = []
    for p in params:
        if not p.requires_grad:
            continue
        grad_a = torch.autograd.grad([lossa], [p], create_graph=True, only_inputs=True, allow_unused=True)[0]
        grad_b = torch.autograd.grad([lossb], [p], create_graph=True, only_inputs=True, allow_unused=True)[0]
        if grad_a is None or grad_b is None:
            continue
        if len(p.shape) > 1:
            _cossim = F.cosine_similarity(grad_a.detach(), grad_b, dim=1).mean()
        else:
            _cossim = F.cosine_similarity(grad_a.detach(), grad_b, dim=0)
        grad_losses.append(_cossim)
    if not grad_losses:
        return lossa * 0
    return (1.0 - torch.stack(grad_losses)).mean()


def proposal_variance(boxes_xyxy, scores, iou_thresholds=(0.0, 0.1, 0.2, 0.3, 0.4, 0.5)):
    """Variance of NMS survivor counts across IoU thresholds (calculate_proposal_variance)."""
    if boxes_xyxy.numel() == 0:
        return 0.0
    counts = [len(nms(boxes_xyxy, scores, float(t))) for t in iou_thresholds]
    return float(torch.tensor(counts, dtype=torch.float32).var(unbiased=False))


def bernoulli_kl(student_logits, teacher_logits):
    """KL(teacher || student) summed over per-class Bernoullis, mean over rows.

    Def-DETR heads are sigmoid per class; this is the sigmoid analogue of the
    softmax KD_loss (batchmean KL over the C+1 softmax) WSCo applies to
    student/teacher class logits on shared proposals.
    """
    t = teacher_logits.detach().sigmoid().clamp(1e-6, 1 - 1e-6)
    s_logp = F.logsigmoid(student_logits)
    s_log1mp = F.logsigmoid(-student_logits)
    kl = t * (torch.log(t) - s_logp) + (1 - t) * (torch.log(1 - t) - s_log1mp)
    return kl.sum(-1).mean()


@torch.no_grad()
def match_queries_to_boxes(pred_boxes, ref_boxes, coef_bbox=5.0, coef_giou=2.0):
    """Hungarian match of a model's query boxes (Q,4 cxcywh) to reference boxes (K,4).

    Returns the query index assigned to each reference box (K,). This is the
    DETR replacement for "RoI-pool the *same* proposal box in both models":
    a proposal is represented in the student by the query whose box it matched.
    Box-only cost (L1 + GIoU, DETR's coefficients), no class term.
    """
    if ref_boxes.numel() == 0:
        return torch.empty(0, dtype=torch.long, device=pred_boxes.device)
    cost = coef_bbox * torch.cdist(pred_boxes, ref_boxes, p=1) \
        - coef_giou * generalized_box_iou(box_cxcywh_to_xyxy(pred_boxes), box_cxcywh_to_xyxy(ref_boxes))
    row, col = linear_sum_assignment(cost.cpu().numpy())
    out = torch.empty(ref_boxes.shape[0], dtype=torch.long, device=pred_boxes.device)
    out[torch.as_tensor(col, device=pred_boxes.device)] = torch.as_tensor(row, device=pred_boxes.device)
    return out


@torch.no_grad()
def label_proposals(prop_boxes, pl_boxes, pl_labels, num_class, iou_thr=0.5):
    """ROIHeads.label_and_sample_proposals_withoutgt analogue.

    prop/pl boxes cxcywh normalised. Returns (fg_index, fg_labels, all_labels
    with background = num_class, pseudo_matrix = matched pseudo-box id or -1).
    """
    K = prop_boxes.shape[0]
    all_labels = torch.full((K,), num_class, dtype=torch.long, device=prop_boxes.device)
    pseudo_matrix = torch.full((K,), -1, dtype=torch.long, device=prop_boxes.device)
    if pl_boxes.numel() == 0 or K == 0:
        return torch.empty(0, dtype=torch.long, device=prop_boxes.device), \
            torch.empty(0, dtype=torch.long, device=prop_boxes.device), all_labels, pseudo_matrix
    iou = box_iou(box_cxcywh_to_xyxy(prop_boxes), box_cxcywh_to_xyxy(pl_boxes))
    val, idx = iou.max(dim=1)
    fg = val >= iou_thr
    fg_index = torch.nonzero(fg, as_tuple=True)[0]
    fg_labels = pl_labels[idx[fg]]
    all_labels[fg_index] = fg_labels
    pseudo_matrix[fg_index] = idx[fg]
    return fg_index, fg_labels, all_labels, pseudo_matrix


def logits_with_bg(logits):
    """[sigmoid logits z (K,C), 0] so a softmax over C+1 reproduces sigmoid(z) at C = 1."""
    return torch.cat([logits, torch.zeros(logits.shape[0], 1, device=logits.device, dtype=logits.dtype)], dim=1)


class WSCoPrototypeState:
    """`prototype_pol` / `init` buffers + prototype_update_pol of the WSCo student."""

    def __init__(self, num_classes, dim, device):
        self.prototype_pol = torch.zeros(num_classes, dim, device=device)
        self.init = torch.ones(num_classes, device=device)

    @torch.no_grad()
    def update(self, fea, labels, ema):
        for cls in labels.unique():
            fea_mean = fea[labels == cls].mean(dim=0)
            if self.init[cls]:
                self.prototype_pol[cls] = fea_mean
                self.init[cls] = 0
            else:
                self.prototype_pol[cls] = (1 - ema) * self.prototype_pol[cls] + ema * fea_mean
        return self.prototype_pol


class SlotConditionedDETR(nn.Module):
    """Detector + HSA bundle exposing the plain `forward(images, masks)` interface.

    Lets DDT's `evaluate` and predict.py's DeformableDETRDetector run a CGSA-port
    checkpoint unchanged: slots are recomputed from the input on every call.
    """

    def __init__(self, detr, dinosaur, vis_encoder, resize_to=(320, 320)):
        super().__init__()
        self.detr = detr
        self.dinosaur = dinosaur
        self.vis_encoder = vis_encoder
        self.resize_to = tuple(resize_to)

    @property
    def num_classes(self):
        return self.detr.num_classes

    def forward(self, images, masks):
        with torch.no_grad():
            _, _, slots, _ = hsa_forward(self.vis_encoder, self.dinosaur, images, self.resize_to)
        return self.detr(images, masks, slots=slots)
