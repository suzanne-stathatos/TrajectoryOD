"""HSA (hierarchical slot attention) module of CGSA, ported for the Deformable-DETR host.

This is CGSA's `src/core/hsa_model.py` (DINOSAUR++ with two slot-attention
levels over frozen DINO ViT-B/16 patch tokens), trimmed to what the CGSA
adaptation stage actually executes:

  * `Visual_Encoder` loads the DINO ViT from a local weights file through the
    vendored `models/dino_vit.py` (no torch.hub / timm / network).
  * The unused sklearn `AgglomerativeClustering` import is dropped.
  * `DINOSAURpp.forward` is unchanged and returns the same 8-tuple.

Config values are CGSA's (`yaml_config.py`): dino-vitb-16 at 320x320, patch 16
(400 tokens), 5 slots per level (25 second-level slots), 3 iterations,
slot_dim 256, plain SA (ISA=False). The pretrained `hsa.pt` is COCO-trained and
detector-independent, so it is loaded verbatim.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import init

from .dino_vit import vit_base


class DinosaurConfig:
    """CGSA's HSA configuration (values from CGSA `src/core/yaml_config.py`)."""

    def __init__(self, dino_weights, resize_to=(320, 320), patch_size=16, num_slots=5,
                 slot_att_iter=3, slot_dim=256, ISA=False, query_opt=False):
        self.encoder = "dino-vitb-16"
        self.dino_weights = dino_weights
        self.resize_to = tuple(resize_to)
        self.patch_size = patch_size
        self.num_slots = num_slots
        self.slot_att_iter = slot_att_iter
        self.slot_dim = slot_dim
        self.ISA = ISA
        self.query_opt = query_opt
        self.token_num = (resize_to[0] * resize_to[1]) // (patch_size ** 2)


class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, residual=False, layer_order="none"):
        super().__init__()
        self.residual = residual
        self.layer_order = layer_order
        if residual:
            assert input_dim == output_dim
        self.layer1 = nn.Linear(input_dim, hidden_dim)
        self.layer2 = nn.Linear(hidden_dim, output_dim)
        self.activation = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(p=0.1)
        if layer_order in ["pre", "post"]:
            self.norm = nn.LayerNorm(input_dim)
        else:
            assert layer_order == "none"

    def forward(self, x):
        input = x
        if self.layer_order == "pre":
            x = self.norm(x)
        x = self.layer1(x)
        x = self.activation(x)
        x = self.layer2(x)
        x = self.dropout(x)
        if self.residual:
            x = x + input
        if self.layer_order == "post":
            x = self.norm(x)
        return x


class Visual_Encoder(nn.Module):
    """Frozen DINO ViT-B/16 patch tokens (B, token, 768)."""

    def __init__(self, args):
        super().__init__()
        self.resize_to = args.resize_to
        self.token_num = args.token_num
        self.encoder = args.encoder
        assert args.resize_to[0] % args.patch_size == 0
        assert args.resize_to[1] % args.patch_size == 0
        assert args.encoder == "dino-vitb-16", "only the DINO ViT-B/16 encoder CGSA ships is vendored"
        self.model = vit_base(patch_size=args.patch_size)
        state = torch.load(args.dino_weights, map_location="cpu")
        msg = self.model.load_state_dict(state, strict=True)
        print(f"[HSA] DINO ViT-B/16 loaded from {args.dino_weights}: {msg}")
        for p in self.model.parameters():
            p.requires_grad = False

    @torch.no_grad()
    def forward(self, frames):
        B = frames.shape[0]
        self.model.eval()
        x = self.model.prepare_tokens(frames)
        for blk in self.model.blocks:
            x = blk(x)
        x = x[:, 1:]
        assert x.shape[0] == B and x.shape[1] == self.token_num and x.shape[2] == 768
        return x


class Decoder(nn.Module):
    def __init__(self, args):
        super().__init__()
        slot_dim = args.slot_dim
        hidden_dim = 2048
        self.layer1 = nn.Linear(slot_dim, hidden_dim)
        self.layer2 = nn.Linear(hidden_dim, hidden_dim)
        self.layer3 = nn.Linear(hidden_dim, hidden_dim)
        self.layer4 = nn.Linear(hidden_dim, 768 + 1)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, slot_maps):
        slot_maps = self.relu(self.layer1(slot_maps))
        slot_maps = self.relu(self.layer2(slot_maps))
        slot_maps = self.relu(self.layer3(slot_maps))
        slot_maps = self.layer4(slot_maps)
        return slot_maps


class ISA(nn.Module):
    def __init__(self, args, input_dim):
        super().__init__()
        self.num_slots = args.num_slots
        self.scale = args.slot_dim ** -0.5
        self.iters = args.slot_att_iter
        self.slot_dim = args.slot_dim
        self.query_opt = args.query_opt
        self.res_h = args.resize_to[0] // args.patch_size
        self.res_w = args.resize_to[1] // args.patch_size
        self.token = int(self.res_h * self.res_w)
        self.sigma = 5
        xs = torch.linspace(-1, 1, steps=self.res_w)
        ys = torch.linspace(-1, 1, steps=self.res_h)
        xs, ys = torch.meshgrid(xs, ys, indexing='xy')
        xs = xs.reshape(1, 1, -1, 1)
        ys = ys.reshape(1, 1, -1, 1)
        self.abs_grid = nn.Parameter(torch.cat([xs, ys], dim=-1), requires_grad=False)
        assert self.abs_grid.shape[2] == self.token
        self.h = nn.Linear(2, self.slot_dim)
        if self.query_opt:
            self.slots = nn.Parameter(torch.Tensor(1, self.num_slots, self.slot_dim))
            init.xavier_uniform_(self.slots)
        else:
            self.slots_mu = nn.Parameter(torch.randn(1, 1, self.slot_dim))
            self.slots_logsigma = nn.Parameter(torch.zeros(1, 1, self.slot_dim))
            init.xavier_uniform_(self.slots_mu)
            init.xavier_uniform_(self.slots_logsigma)
        self.S_s = nn.Parameter(torch.Tensor(1, self.num_slots, 1, 2))
        self.S_p = nn.Parameter(torch.Tensor(1, self.num_slots, 1, 2))
        init.normal_(self.S_s, mean=0., std=.02)
        init.normal_(self.S_p, mean=0., std=.02)
        self.Q = nn.Linear(self.slot_dim, self.slot_dim, bias=False)
        self.norm = nn.LayerNorm(self.slot_dim)
        self.gru = nn.GRUCell(self.slot_dim, self.slot_dim)
        self.mlp = MLP(self.slot_dim, 4 * self.slot_dim, self.slot_dim, residual=True, layer_order="pre")
        self.K = nn.Linear(self.slot_dim, self.slot_dim, bias=False)
        self.V = nn.Linear(self.slot_dim, self.slot_dim, bias=False)
        self.g = nn.Linear(2, self.slot_dim)
        self.f = nn.Sequential(nn.Linear(self.slot_dim, self.slot_dim), nn.ReLU(inplace=True),
                               nn.Linear(self.slot_dim, self.slot_dim))
        self.initial_mlp = nn.Sequential(nn.LayerNorm(input_dim), nn.Linear(input_dim, input_dim),
                                         nn.ReLU(inplace=True), nn.Linear(input_dim, self.slot_dim),
                                         nn.LayerNorm(self.slot_dim))
        self.final_layer = nn.Linear(self.slot_dim, self.slot_dim)

    def forward(self, inputs):
        B, N, D = inputs.shape
        S = self.num_slots
        D_slot = self.slot_dim
        epsilon = 1e-8
        if self.query_opt:
            slots = self.slots.expand(B, S, D_slot)
        else:
            mu = self.slots_mu.expand(B, S, D_slot)
            sigma = self.slots_logsigma.exp().expand(B, S, D_slot)
            slots = mu + sigma * torch.randn(mu.shape, device=sigma.device, dtype=sigma.dtype)
        slots_init = slots
        inputs = self.initial_mlp(inputs).unsqueeze(dim=1)
        inputs = inputs.expand(B, S, N, D_slot)
        abs_grid = self.abs_grid.expand(B, S, self.token, 2)
        S_s = self.S_s.expand(B, S, 1, 2)
        S_p = self.S_p.expand(B, S, 1, 2)
        for t in range(self.iters + 1):
            if self.query_opt and (t == self.iters - 1):
                slots = slots.detach() + slots_init - slots_init.detach()
            slots_prev = slots
            slots = self.norm(slots)
            rel_grid = (abs_grid - S_p) / (S_s * self.sigma)
            k = self.f(self.K(inputs) + self.g(rel_grid))
            v = self.f(self.V(inputs) + self.g(rel_grid))
            q = self.Q(slots).unsqueeze(dim=-1)
            dots = torch.einsum('bsdi,bsjd->bsj', q, k)
            dots *= self.scale
            attn = dots.softmax(dim=1) + epsilon
            attn = attn / attn.sum(dim=-1, keepdim=True)
            attn = attn.unsqueeze(dim=2)
            updates = torch.einsum('bsjd,bsij->bsd', v, attn)
            S_p = torch.einsum('bsjd,bsij->bsd', abs_grid, attn).unsqueeze(dim=2)
            values_ss = torch.pow(abs_grid - S_p, 2)
            S_s = torch.sqrt(torch.einsum('bsjd,bsij->bsd', values_ss, attn)).unsqueeze(dim=2)
            if t != self.iters:
                slots = self.gru(updates.reshape(-1, self.slot_dim), slots_prev.reshape(-1, self.slot_dim))
                slots = slots.reshape(B, -1, self.slot_dim)
                slots = self.mlp(slots)
        slots = self.final_layer(slots_prev)
        attn = attn.squeeze(dim=2)
        return slots, attn


class SA(nn.Module):
    def __init__(self, args, input_dim):
        super().__init__()
        self.num_slots = args.num_slots
        self.scale = args.slot_dim ** -0.5
        self.iters = args.slot_att_iter
        self.slot_dim = args.slot_dim
        self.query_opt = args.query_opt
        if self.query_opt:
            self.slots = nn.Parameter(torch.Tensor(1, self.num_slots, self.slot_dim))
            init.xavier_uniform_(self.slots)
        else:
            self.slots_mu = nn.Parameter(torch.randn(1, 1, self.slot_dim))
            self.slots_logsigma = nn.Parameter(torch.zeros(1, 1, self.slot_dim))
            init.xavier_uniform_(self.slots_mu)
            init.xavier_uniform_(self.slots_logsigma)
        self.Q = nn.Linear(self.slot_dim, self.slot_dim, bias=False)
        self.norm = nn.LayerNorm(self.slot_dim)
        self.update_norm = nn.LayerNorm(self.slot_dim)
        self.gru = nn.GRUCell(self.slot_dim, self.slot_dim)
        self.mlp = MLP(self.slot_dim, 4 * self.slot_dim, self.slot_dim, residual=True, layer_order="pre")
        self.K = nn.Linear(self.slot_dim, self.slot_dim, bias=False)
        self.V = nn.Linear(self.slot_dim, self.slot_dim, bias=False)
        self.f = nn.Sequential(nn.Linear(self.slot_dim, self.slot_dim), nn.ReLU(inplace=True),
                               nn.Linear(self.slot_dim, self.slot_dim))
        self.initial_mlp = nn.Sequential(nn.LayerNorm(input_dim), nn.Linear(input_dim, input_dim),
                                         nn.ReLU(inplace=True), nn.Linear(input_dim, self.slot_dim),
                                         nn.LayerNorm(self.slot_dim))
        self.final_layer = nn.Linear(self.slot_dim, self.slot_dim)

    def forward(self, inputs):
        B = inputs.shape[0]
        S = self.num_slots
        D_slot = self.slot_dim
        epsilon = 1e-8
        if self.query_opt:
            slots = self.slots.expand(B, S, D_slot)
        else:
            mu = self.slots_mu.expand(B, S, D_slot)
            sigma = self.slots_logsigma.exp().expand(B, S, D_slot)
            slots = mu + sigma * torch.randn(mu.shape, device=sigma.device, dtype=sigma.dtype)
        slots_init = slots
        inputs = self.initial_mlp(inputs)
        keys = self.K(inputs)
        values = self.V(inputs)
        for t in range(self.iters):
            if t == self.iters - 1 and self.query_opt:
                slots = slots.detach() + slots_init - slots_init.detach()
            slots_prev = slots
            slots = self.norm(slots)
            queries = self.Q(slots)
            dots = torch.einsum('bsd,btd->bst', queries, keys)
            dots *= self.scale
            attn = dots.softmax(dim=1) + epsilon
            attn = attn / attn.sum(dim=-1, keepdim=True)
            updates = torch.einsum('bst,btd->bsd', attn, values)
            slots = self.gru(updates.reshape(-1, self.slot_dim), slots_prev.reshape(-1, self.slot_dim))
            slots = slots.reshape(B, -1, self.slot_dim)
            slots = self.mlp(slots)
        # upstream calls final_layer without using its output; kept for parity
        self.final_layer(slots)
        return slots


class DINOSAURpp(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.slot_dim = args.slot_dim
        self.num_slots = args.num_slots
        self.token_num = args.token_num
        self.encoder_l1 = ISA(args, input_dim=768) if args.ISA else SA(args, input_dim=768)
        self.encoder_l2 = ISA(args, input_dim=768) if args.ISA else SA(args, input_dim=768)
        self.decoder_l1 = Decoder(args)
        self.decoder_l2 = Decoder(args)
        self.pos_dec = nn.Parameter(torch.Tensor(1, self.token_num, self.slot_dim))
        init.normal_(self.pos_dec, mean=0., std=.02)

    def sbd_slots(self, slots):
        B, S, D_slot = slots.shape
        slots = slots.view(-1, 1, D_slot)
        slots = slots.tile(1, self.token_num, 1)
        pos_embed = self.pos_dec.expand(slots.shape)
        slots = slots + pos_embed
        slots = slots.view(B, S, self.token_num, D_slot)
        return slots

    def reconstruct_feature_map(self, slot_maps):
        channels, masks = torch.split(slot_maps, [768, 1], dim=-1)
        masks = masks.softmax(dim=1)
        reconstruction = torch.sum(channels * masks, dim=1)
        masks = masks.squeeze(dim=-1)
        return reconstruction, masks

    def compute_weighted_slots(self, masks_l2, feature_tokens):
        masks_norm = masks_l2 / (masks_l2.sum(dim=-1, keepdim=True) + 1e-8)
        return torch.einsum('bsk,btd->bsd', masks_norm, feature_tokens)

    def forward(self, features):
        slots_l1 = self.encoder_l1(features)
        slot_maps_l1 = self.decoder_l1(self.sbd_slots(slots_l1))
        recon_l1, masks_l1 = self.reconstruct_feature_map(slot_maps_l1)
        slot_maps_features = slot_maps_l1[:, :, :, :768]
        slot_maps_list = [s.squeeze(1) for s in torch.split(slot_maps_features, 1, dim=1)]
        slots_l2 = [self.encoder_l2(slot_maps_list[i]) for i in range(self.num_slots)]
        slots_l2 = torch.cat(slots_l2, dim=1)  # (B, S*S, D)
        loss_l2_sub = 0
        slot_maps_l2 = self.decoder_l2(self.sbd_slots(slots_l2))
        recon_l2, masks_l2 = self.reconstruct_feature_map(slot_maps_l2)
        weighted_slots = self.compute_weighted_slots(masks_l2, features)  # (B, 25, 768)
        return recon_l2, slots_l2, masks_l2, loss_l2_sub, recon_l1, masks_l1, slots_l1, weighted_slots


def build_hsa(hsa_ckpt, dino_weights, device):
    """Build (dinosaur, vis_encoder) exactly as CGSA's YAMLConfig.dinosaur does."""
    cfg = DinosaurConfig(dino_weights=dino_weights)
    dinosaur = DINOSAURpp(cfg).to(device)
    vis_encoder = Visual_Encoder(cfg).to(device)
    if hsa_ckpt:
        ckpt = torch.load(hsa_ckpt, map_location="cpu", weights_only=False)
        state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        state = {k.replace("module.", ""): v for k, v in state.items()}
        msg = dinosaur.load_state_dict(state, strict=False)
        print(f"[HSA] DINOSAUR++ loaded from {hsa_ckpt}: missing={len(msg.missing_keys)} "
              f"unexpected={len(msg.unexpected_keys)}")
        if msg.missing_keys:
            print(f"[HSA]   first missing: {msg.missing_keys[:5]}")
    return dinosaur, vis_encoder, cfg


_IMNET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
_IMNET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def hsa_forward(vis_encoder, dinosaur, images, resize_to=(320, 320)):
    """Slots for an ImageNet-normalised DDETR batch.

    CGSA feeds HSA the *unnormalised* [0,1] image resized to 320x320 (its data
    pipeline never applies ImageNet normalisation), and hsa.pt was trained on
    that input. DDT's pipeline normalises, so undo it first.
    Returns (dino_features, recon_l2, slots_l2, weighted_slots_l2).
    """
    x = images * _IMNET_STD.to(images.device) + _IMNET_MEAN.to(images.device)
    x = F.interpolate(x.clamp(0, 1), size=resize_to, mode="bilinear", align_corners=False, antialias=True)
    feat = vis_encoder(x)
    recon_l2, slots_l2, _, _, _, _, _, weighted_slots_l2 = dinosaur(feat)
    return feat, recon_l2, slots_l2, weighted_slots_l2
