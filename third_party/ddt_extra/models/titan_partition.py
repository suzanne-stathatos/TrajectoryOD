"""
TITAN variance-based target-domain partition.

Runs M stochastic forward passes per target image, computes per-image detection
variance v = v_box * v_cls, ranks images by v, and labels the top (1 - sigma)
fraction (rank-normalized variance level >= sigma) as source-similar (d = 0)
and the rest as source-dissimilar (d = 1). Higher detection variance signals
higher recall / source similarity (TITAN, arXiv 2506.21484).

Stochasticity modes:
  - 'aug' (default): M photometric perturbations (brightness/contrast/noise)
    applied to the already-normalized image tensor. Works with dropout-free
    checkpoints, which is how this repo's DDT adaptation configs are built.
  - 'dropout': classic MC-dropout. Forces every nn.Dropout to train() with
    p = dropout_p for the passes (the adaptation configs build the model with
    dropout 0.0, which would otherwise make the variance identically zero).

DETR gives free correspondence across passes: query slot q in pass m is the
same object hypothesis, so variances are computed per query slot and averaged
over confident slots.
"""

import json

import torch


def _perturb(images, generator=None):
    """Photometric perturbation in normalized-tensor space."""
    bs = images.shape[0]
    dev = images.device
    brightness = torch.empty(bs, 1, 1, 1, device=dev).uniform_(-0.1, 0.1, generator=generator)
    contrast = torch.empty(bs, 1, 1, 1, device=dev).uniform_(0.9, 1.1, generator=generator)
    noise = torch.randn(images.shape, device=dev, generator=generator) * 0.02
    return images * contrast + brightness + noise


class _ForcedDropout:
    """Context manager: set every nn.Dropout to train() with p = dropout_p."""

    def __init__(self, model, dropout_p):
        self.model = model
        self.p = dropout_p
        self._saved = []

    def __enter__(self):
        for m in self.model.modules():
            if isinstance(m, torch.nn.Dropout):
                self._saved.append((m, m.p, m.training))
                m.p = self.p
                m.train()
        return self

    def __exit__(self, *exc):
        for m, p, training in self._saved:
            m.p = p
            m.train(training)
        return False


@torch.no_grad()
def estimate_detection_variance(model, images, masks, num_passes=5, mode='aug',
                                dropout_p=0.1, score_thresh=0.3, top_k=10):
    """
    Per-image detection variance for one batch.

    images: [bs, C, H, W] (weak-aug / teacher view), masks: [bs, H, W].
    Returns v: [bs] tensor, v_i = v_box_i * v_cls_i.
    """
    was_training = model.training
    model.eval()
    boxes_all, scores_all = [], []
    if mode == 'dropout':
        ctx = _ForcedDropout(model, dropout_p)
    else:
        ctx = None
    try:
        if ctx is not None:
            ctx.__enter__()
        for _ in range(num_passes):
            inp = images if mode == 'dropout' else _perturb(images)
            out = model(inp, masks)
            boxes_all.append(out['boxes_all'][-1])            # [bs, Q, 4]
            scores_all.append(out['logit_all'][-1].sigmoid().max(-1).values)  # [bs, Q]
    finally:
        if ctx is not None:
            ctx.__exit__()
    model.train(was_training)

    boxes = torch.stack(boxes_all)    # [M, bs, Q, 4]
    scores = torch.stack(scores_all)  # [M, bs, Q]
    v_box_q = boxes.var(dim=0, unbiased=False).sum(-1)   # [bs, Q]
    v_cls_q = scores.var(dim=0, unbiased=False)          # [bs, Q]
    mean_scores = scores.mean(dim=0)                     # [bs, Q]

    # Average per-query variances over confident query slots (fallback: top-k).
    confident = mean_scores >= score_thresh
    v = []
    for i in range(images.shape[0]):
        sel = confident[i]
        if not sel.any():
            sel = torch.zeros_like(sel)
            sel[mean_scores[i].topk(top_k).indices] = True
        v.append(v_box_q[i][sel].mean() * v_cls_q[i][sel].mean())
    return torch.stack(v)


@torch.no_grad()
def partition_target_domain(model, data_loader, device, sigma=0.5, num_passes=5,
                            mode='aug', dropout_p=0.1, score_thresh=0.3,
                            save_path=None):
    """
    Compute the easy/hard partition over the whole target set.

    data_loader must yield teaching batches (teacher_images, student_images,
    annotations); the teacher (weak) view is used. Returns {image_id: d} with
    d = 0 (source-similar) for rank-normalized variance >= sigma, else 1.
    """
    image_ids, variances = [], []
    for images, masks, annotations in data_loader:
        teacher_images = images[0].to(device)  # weak-aug view
        masks = masks.to(device)
        v = estimate_detection_variance(model, teacher_images, masks,
                                        num_passes=num_passes, mode=mode,
                                        dropout_p=dropout_p,
                                        score_thresh=score_thresh)
        variances.append(v.cpu())
        image_ids.extend(int(a['image_id'].item()) for a in annotations)
    variances = torch.cat(variances)

    order = variances.argsort()          # ascending: last = highest variance
    n = len(image_ids)
    domain = {}
    for rank, idx in enumerate(order.tolist(), start=1):
        vl = rank / n
        domain[image_ids[idx]] = 0 if vl >= sigma else 1
    if save_path is not None:
        with open(save_path, 'w') as f:
            json.dump({'sigma': sigma, 'num_passes': num_passes, 'mode': mode,
                       'domain': {str(k): int(d) for k, d in domain.items()},
                       'variance': {str(image_ids[i]): float(variances[i])
                                    for i in range(n)}}, f)
    n_easy = sum(1 for d in domain.values() if d == 0)
    print(f'TITAN partition: {n_easy} source-similar / {n - n_easy} source-dissimilar '
          f'(sigma={sigma}, mode={mode}, M={num_passes})')
    return domain
