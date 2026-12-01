"""
TITAN-style query-token domain-adversarial modules for Deformable DETR.

Implements the simplified variant of TITAN (arXiv 2506.21484): instead of a
learnable domain query prepended to the token sequences (which would require
surgery on deformable attention), the "query" discriminator operates on the
mean-pooled sequence representation (global alignment) and the token-wise
discriminator operates on individual tokens (local alignment).

Domain labels come from the variance-based target partition (titan_partition.py):
d = 0 for source-similar (easy) images, d = 1 for source-dissimilar (hard).
Discriminators are trained to classify the domain; the gradient reversal layer
flips gradients into the detector so its features become domain-invariant.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class _GradientReversalFn(torch.autograd.Function):

    @staticmethod
    def forward(ctx, x, lambd):
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.neg() * ctx.lambd, None


def grad_reverse(x, lambd=1.0):
    return _GradientReversalFn.apply(x, lambd)


class MLPDiscriminator(nn.Module):
    """3-layer MLP domain discriminator (paper: 3-layer MLPs for enc and dec)."""

    def __init__(self, hidden_dim=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)  # [..., ] logits


class DomainAdversarialHead(nn.Module):
    """
    Bundles GRL + {token-wise, pooled-query} discriminators for the encoder
    token sequence and the decoder object-query sequence.

    Loss (per tapped layer l, summed):
        L_enc = L_enc_token + lambda_enc_q * L_enc_query
        L_dec = L_dec_token + lambda_dec_q * L_dec_query
        L_adv = lambda_enc * L_enc + lambda_dec * L_dec
    All terms are BCE-with-logits against per-image domain labels d.
    """

    def __init__(self,
                 hidden_dim=256,
                 lambda_enc=1.0,
                 lambda_dec=0.9,
                 lambda_enc_q=0.1,
                 lambda_dec_q=0.1):
        super().__init__()
        self.lambda_enc = lambda_enc
        self.lambda_dec = lambda_dec
        self.lambda_enc_q = lambda_enc_q
        self.lambda_dec_q = lambda_dec_q
        self.enc_token_disc = MLPDiscriminator(hidden_dim)
        self.enc_query_disc = MLPDiscriminator(hidden_dim)
        self.dec_token_disc = MLPDiscriminator(hidden_dim)
        self.dec_query_disc = MLPDiscriminator(hidden_dim)

    @staticmethod
    def _token_loss(disc, tokens, domain_labels, pad_mask=None):
        """
        tokens: [bs, N, C]; domain_labels: [bs] float in {0,1};
        pad_mask: [bs, N] bool, True = padded (excluded).
        """
        logits = disc(tokens)  # [bs, N]
        target = domain_labels[:, None].expand_as(logits)
        loss = F.binary_cross_entropy_with_logits(logits, target, reduction='none')
        if pad_mask is not None:
            valid = ~pad_mask
            loss = (loss * valid).sum() / valid.sum().clamp(min=1)
        else:
            loss = loss.mean()
        return loss

    @staticmethod
    def _query_loss(disc, tokens, domain_labels, pad_mask=None):
        """Pooled ('domain query' surrogate): mean over valid tokens, then BCE."""
        if pad_mask is not None:
            valid = (~pad_mask).unsqueeze(-1).float()
            pooled = (tokens * valid).sum(1) / valid.sum(1).clamp(min=1)
        else:
            pooled = tokens.mean(1)
        logits = disc(pooled)  # [bs]
        return F.binary_cross_entropy_with_logits(logits, domain_labels)

    def forward(self, inter_memory, inter_object_query, domain_labels,
                token_mask=None, grl_lambda=1.0):
        """
        inter_memory:       [bs, L_enc, sum(HW), C] encoder tokens (tapped layers)
        inter_object_query: [bs, L_dec, num_queries, C] decoder queries
        domain_labels:      [bs] float tensor in {0, 1}
        token_mask:         [bs, sum(HW)] bool, True = padded
        grl_lambda:         gradient reversal strength (warmup-scheduled)
        """
        d = domain_labels.float()
        loss_enc = inter_memory.new_zeros(())
        for l in range(inter_memory.shape[1]):
            tokens = grad_reverse(inter_memory[:, l], grl_lambda)
            loss_enc = loss_enc + self._token_loss(self.enc_token_disc, tokens, d, token_mask)
            loss_enc = loss_enc + self.lambda_enc_q * self._query_loss(self.enc_query_disc, tokens, d, token_mask)
        loss_dec = inter_object_query.new_zeros(())
        for l in range(inter_object_query.shape[1]):
            queries = grad_reverse(inter_object_query[:, l], grl_lambda)
            loss_dec = loss_dec + self._token_loss(self.dec_token_disc, queries, d)
            loss_dec = loss_dec + self.lambda_dec_q * self._query_loss(self.dec_query_disc, queries, d)
        loss = self.lambda_enc * loss_enc + self.lambda_dec * loss_dec
        return loss, {'loss_adv_enc': loss_enc.detach(), 'loss_adv_dec': loss_dec.detach()}
