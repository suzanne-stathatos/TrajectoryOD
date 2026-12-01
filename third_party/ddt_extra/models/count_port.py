"""TRACE's count term for the same-backbone ports (experiments/count_loss_other_methods).

Every other method on the shared Def-DETR is unsupervised while
TRACE consumes a per-window object count. This module hands each port the SAME count
label through the SAME loss term (paper sec. 3, "A count loss term"; the per-frame block
of detector_adapt_train.py, --track-count-method soft_sum):

    on each frame t:   L_count = Huber( sum_{j in K_t} p_j ,  N_i )

    K_t  the K highest-scoring predictions of the frame, K = the number of boxes the frame's
         inference pass keeps above the detection gate, floored at 10 and capped at 100
         (trainer: topk_k = min(max(n_filtered, 10), max_track_queries); gate = the 0.1 low gate)
    p_j  sigmoid class score of query j (max over classes, as get_pseudo_labels scores a query)
    N_i  the count of the window that holds frame t = number of distinct GT track ids with a box
         in the window (trainer: get_fish_count_from_mot over the window; 100-frame windows)
    weight 5.0 on Def-DETR, ramped linearly from 5% over 10 epochs (tab:lossweights)

Def-DETR's soft count IS a count head with no parameters, so no extra module is attached.
Nothing else of TRACE's count machinery (the top-K trajectory cap, the count-scaled
background term) is portable to a per-image mean-teacher loop, and none is added.
"""
import json
from collections import defaultdict

import torch
import torch.nn.functional as F


def build_window_count_table(ann_file, window=100, offset=0):
    """{image_id: N_i} from a COCO json carrying images.seq_name / frame_num and annotations.track_id.

    Every sequence is tiled from frame `offset` into non-overlapping windows of `window` frames
    (the last one shorter; frames before `offset` join the first window); N_i = the number of
    distinct track ids with a box in the window. Returns (table, stats)."""
    with open(ann_file) as f:
        d = json.load(f)
    imgs = d.get('images', [])
    if not imgs or 'seq_name' not in imgs[0] or 'frame_num' not in imgs[0]:
        raise ValueError(f'{ann_file}: images need seq_name and frame_num to build the window count table')
    anns = d.get('annotations', [])
    if not anns or 'track_id' not in anns[0]:
        raise ValueError(f'{ann_file}: annotations need track_id to build the window count table '
                         '(an images-only target json has no GT count; pass --count_table instead)')
    tracks = defaultdict(set)  # image_id -> {track_id}
    for a in anns:
        if a.get('iscrowd', 0) == 0:
            tracks[a['image_id']].add(a['track_id'])
    seqs = defaultdict(list)
    for im in imgs:
        seqs[im['seq_name']].append((int(im['frame_num']), int(im['id'])))
    table, win_counts = {}, []
    for seq, frames in seqs.items():
        frames.sort()
        pre = [iid for fn, iid in frames if fn < offset]
        body = [iid for fn, iid in frames if fn >= offset]
        windows = [body[i:i + window] for i in range(0, len(body), window)] or [[]]
        if pre:
            windows[0] = pre + windows[0]
        for w in windows:
            ids = set()
            for iid in w:
                ids |= tracks.get(iid, set())
            for iid in w:
                table[iid] = len(ids)
            win_counts.append(len(ids))
    stats = {'ann_file': str(ann_file), 'window': window, 'offset': offset, 'n_sequences': len(seqs),
             'n_windows': len(win_counts), 'n_images': len(table),
             'count_mean': sum(win_counts) / max(1, len(win_counts)),
             'count_min': min(win_counts) if win_counts else 0,
             'count_max': max(win_counts) if win_counts else 0,
             'n_zero_windows': sum(1 for c in win_counts if c == 0)}
    return table, stats


def count_weight_at_epoch(epoch, weight, warmup_epochs, start_factor):
    """TRACE's ramp (detector_adapt_train.py): start_factor*weight at epoch 0, linear to weight at
    epoch warmup_epochs-1, constant after."""
    if weight <= 0:
        return 0.0
    if warmup_epochs <= 1 or epoch >= warmup_epochs - 1:
        return float(weight)
    progress = epoch / float(warmup_epochs - 1)
    return float(weight) * (start_factor + (1.0 - start_factor) * progress)


class WindowCountLoss:
    """Per-frame Huber(sum of top-K confidences, window count) on the student's last-layer logits."""

    def __init__(self, table, gate=0.1, k_floor=10, k_cap=100):
        self.table, self.gate, self.k_floor, self.k_cap = table, float(gate), int(k_floor), int(k_cap)
        self.n_missing = 0

    def __call__(self, logits, annotations):
        """logits [B, Q, C]; annotations: list of dicts with 'image_id' (tensor or int).
        Returns (loss averaged over the frames that have a count, stats) or (None, {})."""
        losses, softs, tgts, ks = [], [], [], []
        for b, anno in enumerate(annotations):
            iid = anno['image_id']
            iid = int(iid.item()) if torch.is_tensor(iid) else int(iid)
            n = self.table.get(iid)
            if n is None:
                self.n_missing += 1
                continue
            scores = logits[b].sigmoid().max(-1).values  # [Q]
            n_filtered = int((scores.detach() > self.gate).sum().item())
            k = max(1, min(max(n_filtered, self.k_floor), self.k_cap, scores.numel()))
            soft = scores.topk(k).values.sum()
            losses.append(F.smooth_l1_loss(soft, torch.tensor(float(n), device=soft.device)))
            softs.append(soft.detach())
            tgts.append(float(n))
            ks.append(k)
        if not losses:
            return None, {}
        loss = torch.stack(losses).mean()
        stats = {'loss_count': loss.item(),
                 'soft_count': torch.stack(softs).mean().item(),
                 'count_target': sum(tgts) / len(tgts),
                 'count_topk': sum(ks) / len(ks),
                 'n_count_frames': float(len(losses))}
        return loss, stats


def count_str(stats):
    """One short log token for the per-iteration prints."""
    if not stats:
        return ''
    return (f' count: {stats["loss_count"]:.3f} (soft {stats["soft_count"]:.1f} / '
            f'N {stats["count_target"]:.1f}, K {stats["count_topk"]:.0f})')
