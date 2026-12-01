"""Training epochs for the same-backbone SFDA ports on Deformable-DETR.

    teaching_cgsa  CGSA stage-2 (HSA slot fusion + reconstruction + CGSC contrast,
                   mean teacher with cosine-scheduled pseudo-label threshold + NMS)
    teaching_wsco  WSCo core (weak->strong mean teacher, st_const KD, memory-bank
                   prototypes, prototype-seeded label refinement, reliability-
                   weighted SupCon, weak/strong SupCon, gradient discrepancy)
    teaching_mic   MIC, two-stage source-free conversion (fixed stage-1 pseudo
                   labels as the "source" stream + masked-image consistency
                   against an EMA teacher)
    teaching_at    Adaptive Teacher (labelled source stream + class-only pseudo-
                   label loss on strong target views, EMA teacher; optional GRL
                   discriminator; source-free variant uses fixed stage-1 labels)

Every loop consumes the same `build_dataloader_teaching` batches DDT/TITAN use
(images[0] = weak view for the teacher, images[1] = strong view for the
student) and the same `SetCriterion`. See models/sfda_ports.py for the
method-specific modules and the Faster R-CNN -> Def-DETR mapping.
"""

import datetime
import time
from collections import defaultdict

import torch
import torch.nn.functional as F

from datasets.coco_style_dataset import DataPreFetcher
from models.criterion import get_pseudo_labels
from models.hsa_model import hsa_forward
from models.count_port import count_str
from models.sfda_ports import (apply_nms_to_pseudo_labels, ema_update_, bernoulli_kl,
                               match_queries_to_boxes, label_proposals, logits_with_bg,
                               pro_obtain_label, obtain_label, classify_samples, con_loss,
                               gradient_discrepancy_loss, proposal_variance)
from utils.box_utils import box_cxcywh_to_xyxy, generalized_box_iou
from utils.distributed_utils import is_main_process


def _to_dev(annotations, device):
    return [{k: (v.to(device) if torch.is_tensor(v) else v) for k, v in a.items()} for a in annotations]


def _all_params(optimizer):
    return [p for g in optimizer.param_groups for p in g['params'] if p.requires_grad]


def _add_count(loss, loss_dict, count_loss, count_weight, logits, annotations):
    """TRACE's per-frame count term (models/count_port.py) on the student's strong-view logits.
    Returns (loss, stats); stats is {} when the term is off or no frame had a count."""
    if count_loss is None or count_weight <= 0:
        return loss, {}
    c_loss, c_stats = count_loss(logits, annotations)
    if c_loss is None:
        return loss, {}
    for k, v in c_stats.items():
        loss_dict[k] += v
    return loss + count_weight * c_loss, c_stats


def _finish(epoch, tag, start_time, epoch_loss, loss_dict, n_iters, flush):
    epoch_loss = epoch_loss / max(1, n_iters)
    for k in list(loss_dict.keys()):
        loss_dict[k] /= max(1, n_iters)
    total_time_str = str(datetime.timedelta(seconds=int(time.time() - start_time)))
    print(f'{tag} epoch {epoch} finished. Time cost: {total_time_str} Epoch loss: {epoch_loss:.4f} '
          + ' '.join(f'{k}={v:.4f}' for k, v in sorted(loss_dict.items())), flush=flush)
    return epoch_loss, loss_dict


@torch.no_grad()
def generate_fixed_pseudo_labels(model, loader, threshold, device, num_classes):
    """One no-flip pass of `model` over the target train set -> {image_id: (boxes cxcywh, labels)}.

    This is the "pseudo-label the target with the stage-1 model" step of the
    paper's MIC conversion (setup_mic.sh PSEUDO_CONF_THRESHOLD=0.7) and the
    source-free Adaptive-Teacher variant. The dict is injected into the teaching
    dataset so the boxes follow every augmentation like real GT would.
    """
    model.eval()
    out, n_boxes = {}, 0
    for images, masks, annotations in loader:
        images, masks = images.to(device), masks.to(device)
        o = model(images, masks)
        pls = get_pseudo_labels(o['logit_all'][-1], o['boxes_all'][-1], [threshold] * num_classes)
        for anno, pl in zip(annotations, pls):
            out[int(anno['image_id'].item())] = (pl['boxes'].cpu(), pl['labels'].cpu())
            n_boxes += int(pl['boxes'].shape[0])
    return out, n_boxes


# =============================================================================
# CGSA
# =============================================================================
def train_one_epoch_teaching_cgsa(student_model, teacher_model, criterion, cgsc, dinosaur, vis_encoder,
                                  target_loader, optimizer, device, epoch, score_thr, nms_iou,
                                  ema_decay, ema_per_iter, recon_weight, contrast_weight,
                                  clip_max_norm=0.0, print_freq=20, flush=True, resize_to=(320, 320),
                                  count_loss=None, count_weight=0.0):
    start_time = time.time()
    student_model.train()
    teacher_model.eval()
    criterion.train()
    dinosaur.train()
    fetcher = DataPreFetcher(target_loader, device=device)
    images, masks, annotations = fetcher.next()
    t_img, s_img = images[0], images[1]
    total_iters = len(target_loader)
    epoch_loss, loss_dict = 0.0, defaultdict(float)
    n_pl, n_img = 0, 0
    params = _all_params(optimizer)
    cs = {}
    for it in range(total_iters):
        with torch.no_grad():
            _, _, slots_w, _ = hsa_forward(vis_encoder, dinosaur, t_img, resize_to)
            t_out = teacher_model(t_img, masks, slots=slots_w)
            pseudo = []
            for lg, bx in zip(t_out['logit_all'][-1], t_out['boxes_all'][-1]):
                b, l, s = apply_nms_to_pseudo_labels(lg, bx, score_thresh=score_thr, iou_thresh=nms_iou)
                pseudo.append({'boxes': b, 'labels': l, 'scores': s})
                n_pl += int(b.shape[0])
            n_img += len(pseudo)
        feat_s, recon_l2, slots_s, wslots = hsa_forward(vis_encoder, dinosaur, s_img, resize_to)
        s_out = student_model(s_img, masks, slots=slots_s)
        det_loss, det_dict = criterion(s_out, pseudo)
        recon_loss = F.mse_loss(recon_l2, feat_s.detach())
        loss = det_loss + recon_weight * recon_loss
        loss_dict['loss_recon'] += recon_loss.item()
        loss, cs = _add_count(loss, loss_dict, count_loss, count_weight, s_out['logit_all'][-1], annotations)
        indices = criterion.matcher(s_out['logit_all'][-1], s_out['boxes_all'][-1], pseudo)
        c_loss = cgsc(s_out['hs_last'], wslots, indices, pseudo)
        if c_loss is not None:
            loss = loss + contrast_weight * c_loss
            loss_dict['loss_contrast'] += c_loss.item()
        optimizer.zero_grad()
        loss.backward()
        if clip_max_norm > 0:
            torch.nn.utils.clip_grad_norm_(params, clip_max_norm)
        optimizer.step()
        if ema_per_iter:
            ema_update_(teacher_model, student_model, ema_decay)
        epoch_loss += loss.item()
        for k, v in det_dict.items():
            loss_dict[k] += float(v)
        images, masks, next_annotations = fetcher.next()
        if images is not None:
            t_img, s_img = images[0], images[1]
            annotations = next_annotations
        if is_main_process() and (it + 1) % print_freq == 0:
            print(f'CGSA epoch {epoch} : [ {it + 1}/{total_iters} ] total loss: {loss.item():.4f} '
                  f'recon: {recon_loss.item():.4f} pl/img: {n_pl / max(1, n_img):.2f} thr: {score_thr:.3f}'
                  + count_str(cs), flush=flush)
    epoch_loss, loss_dict = _finish(epoch, 'CGSA', start_time, epoch_loss, loss_dict, total_iters, flush)
    loss_dict['pseudo_labels_per_image'] = n_pl / max(1, n_img)
    return epoch_loss, loss_dict


# =============================================================================
# WSCo
# =============================================================================
def train_one_epoch_teaching_wsco(student_model, teacher_model, criterion, head, bank, pstate,
                                  target_loader, optimizer, device, epoch, cfg,
                                  clip_max_norm=0.0, print_freq=20, flush=True,
                                  count_loss=None, count_weight=0.0):
    """cfg keys: num_classes, pl_threshold, topk, cmaweight, emaweight, cluster_step, temp,
    st_weight, unsup_weight, grad_weight, use_estimate, memory_read."""
    start_time = time.time()
    student_model.train()
    teacher_model.eval()
    criterion.train()
    head.train()
    C, K = cfg['num_classes'], cfg['topk']
    fetcher = DataPreFetcher(target_loader, device=device)
    images, masks, annotations = fetcher.next()
    cs = {}
    t_img, s_img = images[0], images[1]
    total_iters = len(target_loader)
    epoch_loss, loss_dict = 0.0, defaultdict(float)
    n_pl, n_img, n_skipped = 0, 0, 0
    params = _all_params(optimizer)
    for it in range(total_iters):
        with torch.no_grad():
            t_out = teacher_model(t_img, masks)
        t_log_all, t_box_all, t_feat_all = t_out['logit_all'][-1], t_out['boxes_all'][-1], t_out['hs_last']
        pseudo = get_pseudo_labels(t_log_all, t_box_all, [cfg['pl_threshold']] * C)
        n_pl += sum(int(p['boxes'].shape[0]) for p in pseudo)
        n_img += len(pseudo)
        # Upstream (train_cfc22_sfda_net.py, batch 1) does `continue` when the teacher
        # finds no box: the image is not trained on AT ALL. Keeping such images in the
        # detection loss trains every query toward background, the teacher (an EMA of
        # the student) then finds even fewer boxes, and the loop collapses to zero
        # pseudo-labels within a few epochs (observed at epochs 7-9,
        # loss 0.0000, mAP50 0.59 -> 0.11). So drop no-label images from the batch.
        keep = [b for b, p in enumerate(pseudo) if p['boxes'].shape[0] > 0]
        n_skipped += len(pseudo) - len(keep)
        if not keep:
            images, masks, next_annotations = fetcher.next()
            if images is not None:
                t_img, s_img = images[0], images[1]
                annotations = next_annotations
            continue
        keep_t = torch.as_tensor(keep, device=device)
        s_img_k, t_img_k, masks_k = s_img[keep_t], t_img[keep_t], masks[keep_t]
        pseudo = [pseudo[b] for b in keep]
        t_log_all, t_box_all, t_feat_all = t_log_all[keep_t], t_box_all[keep_t], t_feat_all[keep_t]
        s_out = student_model(s_img_k, masks_k)
        det_loss, det_dict = criterion(s_out, pseudo)
        loss = det_loss
        # count term on the images the student forwards (upstream skips no-label images entirely)
        loss, cs = _add_count(loss, loss_dict, count_loss, count_weight, s_out['logit_all'][-1],
                              [annotations[b] for b in keep])
        s_out_w = student_model(t_img_k, masks_k) if cfg['use_estimate'] else None
        move = it / max(1, total_iters)
        st_terms, cont_terms, unsup_terms, grad_terms = [], [], [], []
        for b in range(t_log_all.shape[0]):
            pl = pseudo[b]
            scores_b = t_log_all[b].sigmoid().max(-1).values
            topk = scores_b.topk(min(K, scores_b.numel())).indices
            P, t_log, t_feat = t_box_all[b][topk], t_log_all[b][topk], t_feat_all[b][topk]
            si = match_queries_to_boxes(s_out['boxes_all'][-1][b].detach(), P)
            s_feat, s_log = s_out['hs_last'][b][si], s_out['logit_all'][-1][b][si]
            # ---- st_const: student/teacher class-distribution KD on shared proposals
            st_terms.append(bernoulli_kl(s_log, t_log))
            # ---- proposal labels from the teacher's pseudo boxes (IoU >= 0.5)
            fg_index, fg_labels, _, pseudo_matrix = label_proposals(P, pl['boxes'], pl['labels'], C, 0.5)
            # ---- memory bank of teacher features at the pseudo boxes
            pl_q = torch.nonzero(scores_b > cfg['pl_threshold'], as_tuple=True)[0]
            bank.update(t_feat_all[b][pl_q], t_log_all[b][pl_q], pl['labels'])
            me_f, me_lg, me_l = bank.read(cfg['memory_read'])
            m_f, m_logits = torch.stack(me_f), torch.stack(me_lg)
            m_l = torch.tensor(me_l, device=device, dtype=torch.long)
            with torch.no_grad():
                memory_cnn_pol = head.pol(head.cnn(m_f))
                t_pol = head.pol(head.cnn(t_feat))
            s_cnn = head.cnn(s_feat)
            s_pol = head.pol(s_cnn)
            prototype_pol = pstate.update(memory_cnn_pol, m_l, cfg['emaweight'])
            pro_index = torch.where(pstate.init != 1)[0]
            aff_t = logits_with_bg(t_log)
            dd_c, labelset_c, all_labels = pro_obtain_label(t_pol, aff_t, C + 1, prototype_pol,
                                                            cfg['cluster_step'], pro_index,
                                                            fg_index, fg_labels, C)
            all_labels = all_labels.long()
            if epoch == 0 and dd_c is not None:
                # upstream: the first adaptation epoch blends a memory-seeded clustering in
                memory_fea = torch.cat((t_feat, m_f), dim=0)
                memory_logits = logits_with_bg(torch.cat((t_log, m_logits), dim=0))
                dd, labelset_m, _ = obtain_label(memory_fea, memory_logits, C + 1, 2, fg_index, fg_labels)
                if dd is not None and labelset_m.shape == labelset_c.shape and torch.equal(labelset_c, labelset_m):
                    ddm = (1 - move) * dd[:t_feat.shape[0]] + move * dd_c
                    all_labels = labelset_m[ddm.argmin(dim=1)].long()
            all_labels = all_labels[:t_feat.shape[0]].clone()
            all_labels[fg_index] = fg_labels
            sel = scores_b[topk] > 0.5
            pv = proposal_variance(box_cxcywh_to_xyxy(P[sel]), scores_b[topk][sel])
            # ---- weak/strong consistency (upstream `estimate=True` branch)
            if s_out_w is not None and fg_index.numel() > 0:
                si_w = match_queries_to_boxes(s_out_w['boxes_all'][-1][b].detach(), P)
                s_cnn_w = head.cnn(s_out_w['hs_last'][b][si_w])
                s_pol_w = head.pol(s_cnn_w)
                pm = pseudo_matrix.clone()
                pm[pm == -1] = int(pl['boxes'].shape[0])
                unsup_terms.append(con_loss(torch.cat((s_pol_w, s_pol)), torch.cat((pm, pm)), cfg['temp']))
                ce1 = F.cross_entropy(head.aux_cls(s_cnn_w)[fg_index], fg_labels)
                ce2 = F.cross_entropy(head.aux_cls(s_cnn)[fg_index], fg_labels)
                grad_terms.append(gradient_discrepancy_loss(list(head.proj.parameters()), 1e4 * ce1, 1e4 * ce2))
            # ---- reliability-weighted supervised contrast
            rel = classify_samples(t_pol, all_labels, C, 1.0, merge='merge')
            fg = torch.where(all_labels != C)[0]
            if fg.numel() > 2:
                if pv > 20:
                    cont_terms.append(con_loss(s_pol[fg], all_labels[fg], cfg['temp'], rel[fg][:, fg],
                                               merge='merge', alpha=0.0))
                else:
                    cont_terms.append(con_loss(s_pol, all_labels, cfg['temp'], rel, merge='merge', alpha=0.0))
        for name, terms, w in (('loss_st_const', st_terms, cfg['st_weight']),
                               ('loss_cont', cont_terms, cfg['cmaweight']),
                               ('loss_unsup', unsup_terms, cfg['unsup_weight']),
                               ('loss_merge_grad', grad_terms, cfg['grad_weight'])):
            if terms:
                term = torch.stack(terms).mean()
                loss = loss + w * term
                loss_dict[name] += term.item()
        optimizer.zero_grad()
        loss.backward()
        if clip_max_norm > 0:
            torch.nn.utils.clip_grad_norm_(params, clip_max_norm)
        optimizer.step()
        epoch_loss += loss.item()
        for k, v in det_dict.items():
            loss_dict[k] += float(v)
        images, masks, next_annotations = fetcher.next()
        if images is not None:
            t_img, s_img = images[0], images[1]
            annotations = next_annotations
        if is_main_process() and (it + 1) % print_freq == 0:
            print(f'WSCo epoch {epoch} : [ {it + 1}/{total_iters} ] total loss: {loss.item():.4f} '
                  f'pl/img: {n_pl / max(1, n_img):.2f} no-pl imgs: {n_skipped}' + count_str(cs), flush=flush)
    epoch_loss, loss_dict = _finish(epoch, 'WSCo', start_time, epoch_loss, loss_dict, total_iters, flush)
    loss_dict['pseudo_labels_per_image'] = n_pl / max(1, n_img)
    return epoch_loss, loss_dict


# =============================================================================
# MIC (source-free two-stage conversion)
# =============================================================================
def train_one_epoch_teaching_mic(student_model, teacher_model, criterion, masking, target_loader, optimizer,
                                 device, epoch, threshold, num_classes, alpha_ema, mic_lambda, sup_weight,
                                 clip_max_norm=0.0, print_freq=20, flush=True,
                                 count_loss=None, count_weight=0.0):
    start_time = time.time()
    student_model.train()
    teacher_model.eval()
    criterion.train()
    fetcher = DataPreFetcher(target_loader, device=device)
    images, masks, annotations = fetcher.next()
    t_img, s_img = images[0], images[1]
    total_iters = len(target_loader)
    epoch_loss, loss_dict = 0.0, defaultdict(float)
    n_pl, n_img = 0, 0
    params = _all_params(optimizer)
    for it in range(total_iters):
        with torch.no_grad():
            t_out = teacher_model(t_img, masks)
            pseudo = get_pseudo_labels(t_out['logit_all'][-1], t_out['boxes_all'][-1], [threshold] * num_classes)
        n_pl += sum(int(p['boxes'].shape[0]) for p in pseudo)
        n_img += len(pseudo)
        fixed = _to_dev(annotations, device)  # stage-1 pseudo labels = the "source" stream
        s_out = student_model(s_img, masks)
        sup_loss, sup_dict = criterion(s_out, fixed)
        m_out = student_model(masking(s_img), masks)
        mic_loss, mic_dict = criterion(m_out, pseudo)
        loss = sup_weight * sup_loss + mic_lambda * mic_loss
        loss, cs = _add_count(loss, loss_dict, count_loss, count_weight, s_out['logit_all'][-1], annotations)
        optimizer.zero_grad()
        loss.backward()
        if clip_max_norm > 0:
            torch.nn.utils.clip_grad_norm_(params, clip_max_norm)
        optimizer.step()
        ema_update_(teacher_model, student_model, alpha_ema)
        epoch_loss += loss.item()
        loss_dict['loss_sup'] += sup_loss.item()
        loss_dict['loss_mic'] += mic_loss.item()
        for k, v in mic_dict.items():
            loss_dict[k + '_masked'] += float(v)
        images, masks, next_annotations = fetcher.next()
        if images is not None:
            t_img, s_img = images[0], images[1]
            annotations = next_annotations
        if is_main_process() and (it + 1) % print_freq == 0:
            print(f'MIC epoch {epoch} : [ {it + 1}/{total_iters} ] total loss: {loss.item():.4f} '
                  f'sup: {sup_loss.item():.4f} mic: {mic_loss.item():.4f} teacher pl/img: {n_pl / max(1, n_img):.2f}'
                  + count_str(cs), flush=flush)
    epoch_loss, loss_dict = _finish(epoch, 'MIC', start_time, epoch_loss, loss_dict, total_iters, flush)
    loss_dict['pseudo_labels_per_image'] = n_pl / max(1, n_img)
    return epoch_loss, loss_dict


# =============================================================================
# Adaptive Teacher
# =============================================================================
class _Cycle:
    def __init__(self, loader, device):
        self.loader, self.device = loader, device
        self.it = iter(loader)

    def next(self):
        try:
            batch = next(self.it)
        except StopIteration:
            self.it = iter(self.loader)
            batch = next(self.it)
        images, masks, annotations = batch
        return images.to(self.device), masks.to(self.device), _to_dev(annotations, self.device)


def train_one_epoch_teaching_at(student_model, teacher_model, criterion, criterion_cls, target_loader,
                                source_cycle, optimizer, device, epoch, threshold, num_classes, alpha_ema,
                                sup_weight, unsup_weight, dis_weight=0.0, disc=None, burn_up_iters=0,
                                iters_done=0, clip_max_norm=0.0, print_freq=20, flush=True,
                                count_loss=None, count_weight=0.0):
    """AT mutual learning. source_cycle=None -> source-free variant (fixed stage-1 labels
    ride in `annotations`). Returns (epoch_loss, loss_dict, iters_done)."""
    start_time = time.time()
    student_model.train()
    teacher_model.eval()
    criterion.train()
    criterion_cls.train()
    fetcher = DataPreFetcher(target_loader, device=device)
    images, masks, annotations = fetcher.next()
    t_img, s_img = images[0], images[1]
    total_iters = len(target_loader)
    epoch_loss, loss_dict = 0.0, defaultdict(float)
    n_pl, n_img = 0, 0
    params = _all_params(optimizer)
    cs = {}
    for it in range(total_iters):
        burn_up = iters_done < burn_up_iters
        # ---- supervised ("source") stream
        if source_cycle is not None:
            src_imgs, src_masks, src_anns = source_cycle.next()
            out_w = student_model(src_imgs[0], src_masks)
            out_s = student_model(src_imgs[1], src_masks)
            sup_w, _ = criterion(out_w, src_anns)
            sup_s, _ = criterion(out_s, src_anns)
            sup_loss = sup_w + sup_s
            src_tokens = out_s['inter_memory'][:, -1] if dis_weight > 0 else None
            src_mask = out_s['token_mask'] if dis_weight > 0 else None
        else:
            fixed = _to_dev(annotations, device)
            s_out_fixed = student_model(s_img, masks)
            sup_loss, _ = criterion(s_out_fixed, fixed)
            src_tokens = src_mask = None
        loss = sup_weight * sup_loss
        loss_dict['loss_sup'] += sup_loss.item()
        unsup_loss = None
        if not burn_up:
            with torch.no_grad():
                t_out = teacher_model(t_img, masks)
                pseudo = get_pseudo_labels(t_out['logit_all'][-1], t_out['boxes_all'][-1],
                                           [threshold] * num_classes)
            n_pl += sum(int(p['boxes'].shape[0]) for p in pseudo)
            n_img += len(pseudo)
            s_out = student_model(s_img, masks)
            unsup_loss, _ = criterion_cls(s_out, pseudo)  # AT: box-regression losses on pseudo labels are zero
            loss = loss + unsup_weight * unsup_loss
            loss_dict['loss_unsup'] += unsup_loss.item()
            loss, cs = _add_count(loss, loss_dict, count_loss, count_weight, s_out['logit_all'][-1], annotations)
            if dis_weight > 0 and disc is not None and src_tokens is not None:
                from models.domain_adv import grad_reverse
                tgt_tokens, tgt_mask = s_out['inter_memory'][:, -1], s_out['token_mask']
                d_loss = 0.0
                for tok, msk, lbl in ((src_tokens, src_mask, 0.0), (tgt_tokens, tgt_mask, 1.0)):
                    logits = disc(grad_reverse(tok, 1.0))
                    target = torch.full_like(logits, lbl)
                    l = F.binary_cross_entropy_with_logits(logits, target, reduction='none')
                    valid = ~msk
                    d_loss = d_loss + (l * valid).sum() / valid.sum().clamp(min=1)
                loss = loss + dis_weight * d_loss
                loss_dict['loss_dis'] += float(d_loss)
        optimizer.zero_grad()
        loss.backward()
        if clip_max_norm > 0:
            torch.nn.utils.clip_grad_norm_(params, clip_max_norm)
        optimizer.step()
        iters_done += 1
        if burn_up and iters_done == burn_up_iters:
            # end of burn-up: teacher <- student (AT copies the burned-up weights)
            ema_update_(teacher_model, student_model, 0.0)
            print(f'AT burn-up finished at iter {iters_done}: teacher re-initialised from student', flush=flush)
        elif not burn_up:
            ema_update_(teacher_model, student_model, alpha_ema)
        epoch_loss += loss.item()
        images, masks, next_annotations = fetcher.next()
        if images is not None:
            t_img, s_img = images[0], images[1]
            annotations = next_annotations
        if is_main_process() and (it + 1) % print_freq == 0:
            print(f'AT epoch {epoch} : [ {it + 1}/{total_iters} ] total loss: {loss.item():.4f} '
                  f'sup: {sup_loss.item():.4f} unsup: {unsup_loss.item() if unsup_loss is not None else -1:.4f} '
                  f'teacher pl/img: {n_pl / max(1, n_img):.2f}' + count_str(cs), flush=flush)
    epoch_loss, loss_dict = _finish(epoch, 'AT', start_time, epoch_loss, loss_dict, total_iters, flush)
    loss_dict['pseudo_labels_per_image'] = n_pl / max(1, n_img)
    return epoch_loss, loss_dict, iters_done
