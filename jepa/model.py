"""K1 world model. The only online inputs are image history and planned actions."""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

T, N, CELLS, ACTIONS = 5, 8, 64, 5


@dataclass(frozen=True)
class ModelConfig:
    dim: int = 384
    encoder_depth: int = 8
    predictor_depth: int = 8
    heads: int = 6
    decoder_width: int = 512
    decoder_depth: int = 6
    decoder_heads: int = 8
    mlp_ratio: int = 4
    checkpoint_blocks: bool = False

    def __post_init__(self):
        for name, value in asdict(self).items():
            if name == "checkpoint_blocks":
                if not isinstance(value, bool):
                    raise TypeError("checkpoint_blocks must be Boolean")
            elif type(value) is not int or value < 1:
                raise ValueError(f"Invalid {name}: {value}")
        if self.dim % self.heads or self.decoder_width % self.decoder_heads:
            raise ValueError("The channel width must be divisible by the head count")

    @property
    def latent_shape(self):
        return T, CELLS, self.dim


def _init(module):
    if isinstance(module, (nn.Conv2d, nn.Linear, nn.Embedding)):
        nn.init.trunc_normal_(module.weight, std=0.02)
        if getattr(module, "bias", None) is not None:
            nn.init.zeros_(module.bias)


def _pos(*shape):
    return nn.Parameter(nn.init.trunc_normal_(torch.empty(*shape), std=0.02))


class TransformerBlock(nn.Module):
    """Pre-norm joint attention with a residual GELU feed-forward network."""

    def __init__(self, dim: int, heads: int, ratio: int):
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ratio * dim), nn.GELU(), nn.Linear(ratio * dim, dim)
        )

    def forward(self, x: Tensor) -> Tensor:
        b, n, d = x.shape
        qkv = self.qkv(self.norm1(x)).reshape(b, n, 3, self.heads, d // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        y = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)
        x = x + self.proj(y.transpose(1, 2).reshape(b, n, d))
        return x + self.ffn(self.norm2(x))


def _block(module, x, enabled):
    if enabled and module.training and torch.is_grad_enabled():
        return checkpoint(module, x, use_reentrant=False, preserve_rng_state=False)
    return module(x)


def _validate_latent(z, cfg, ndim):
    if z.ndim != ndim or tuple(z.shape[-3:]) != cfg.latent_shape:
        raise ValueError(f"Expected {ndim} dims with trailing shape {cfg.latent_shape}")
    if not z.is_floating_point():
        raise TypeError("Latent must be floating point")


def _validate_actions(a, shape):
    if a.shape != shape or a.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"Expected int32/int64 action indices {tuple(shape)}")
    # nn.Embedding also bounds-checks GPU inputs. Avoid repeated device synchronizations.
    if a.device.type == "cpu" and ((a < 0).any() or (a >= ACTIONS).any()):
        raise ValueError("Action index outside [0,4]")


class Encoder(nn.Module):
    """Five real images -> 5 x 64 contextual tokens. No CLS or pooling."""

    def __init__(self, config: ModelConfig = ModelConfig()):
        super().__init__()
        self.cfg = config
        d = config.dim
        self.patch_embed = nn.Conv2d(1, d, kernel_size=4, stride=4)
        self.spatial_pos = _pos(1, 1, CELLS, d)
        self.temporal_pos = _pos(1, T, 1, d)
        self.blocks = nn.ModuleList(
            TransformerBlock(d, config.heads, config.mlp_ratio) for _ in range(config.encoder_depth)
        )
        self.norm = nn.LayerNorm(d, elementwise_affine=False)
        self.apply(_init)

    def forward(self, history: Tensor) -> Tensor:
        if history.ndim != 5 or tuple(history.shape[1:]) != (T, 1, 32, 32):
            raise ValueError("history must be [B,5,1,32,32]")
        if history.dtype == torch.uint8:
            history = history.float() / 255.0
        elif not history.is_floating_point():
            raise TypeError("Use uint8 images or already normalized floating-point images")
        b = history.shape[0]
        x = self.patch_embed(history.reshape(b * T, 1, 32, 32).to(self.patch_embed.weight.dtype))
        x = x.flatten(2).transpose(1, 2).reshape(b, T, CELLS, self.cfg.dim)
        x = x + self.spatial_pos.to(x.dtype) + self.temporal_pos.to(x.dtype)
        x = x.flatten(1, 2)
        for block in self.blocks:
            x = _block(block, x, self.cfg.checkpoint_blocks)
        return self.norm(x).reshape(b, *self.cfg.latent_shape)


class Predictor(nn.Module):
    """One shared residual transition. Each block receives the current command."""

    def __init__(self, config: ModelConfig = ModelConfig()):
        super().__init__()
        self.cfg = config
        d = config.dim
        self.action_embed = nn.Embedding(ACTIONS, d)
        self.spatial_pos = _pos(1, 1, CELLS, d)
        self.temporal_pos = _pos(1, T, 1, d)
        self.blocks = nn.ModuleList(
            TransformerBlock(d, config.heads, config.mlp_ratio)
            for _ in range(config.predictor_depth)
        )
        self.action_proj = nn.ModuleList(nn.Linear(d, d) for _ in self.blocks)
        self.delta = nn.Linear(d, d)
        self.norm = nn.LayerNorm(d, elementwise_affine=False)
        self.apply(_init)

    def forward(self, z: Tensor, action: Tensor) -> Tensor:
        _validate_latent(z, self.cfg, 4)
        _validate_actions(action, (len(z),))
        a = self.action_embed(action).to(z.dtype)
        x = (z + self.spatial_pos.to(z.dtype) + self.temporal_pos.to(z.dtype)).flatten(1, 2)
        for block, proj in zip(self.blocks, self.action_proj):
            joint = torch.cat((a[:, None], x + proj(a).to(x.dtype)[:, None]), dim=1)
            x = _block(block, joint, self.cfg.checkpoint_blocks)[:, 1:]
        return self.norm(z + self.delta(x).reshape_as(z))

    def rollout(self, z: Tensor, actions: Tensor) -> Tensor:
        if actions.ndim != 2 or actions.shape[1] < 1:
            raise ValueError("Give [B,H] commands with H >= 1")
        _validate_actions(actions, (len(z), actions.shape[1]))
        states = []
        for a in actions.unbind(1):
            z = self(z, a)
            states.append(z)
        return torch.stack(states, 1)  # [B,H,5,64,D], all gradients retained


class PhysicalLogits(NamedTuple):
    robot: Tensor
    static: Tensor
    dynamic: Tensor
    heading: Tensor
    motion: Tensor
    count: Tensor

    def probabilities(self) -> PhysicalProbabilities:
        lead = self.robot.shape[:-1]

        def cells(x):
            return x.reshape(*lead, N, N)

        return PhysicalProbabilities(
            cells(self.robot.float().softmax(-1)),
            cells(self.static.float().sigmoid()),
            cells(self.dynamic.float().sigmoid()),
            self.heading.float().softmax(-1).reshape(*lead, N, N, 4),
            self.motion.float().softmax(-1).reshape(*lead, N, N, 5),
            self.count.float().softmax(-1),
        )


class PhysicalProbabilities(NamedTuple):
    robot: Tensor  # [...,8,8] sums to 1
    static: Tensor  # [...,8,8] independent Bernoulli marginals
    dynamic: Tensor  # [...,8,8] Bernoulli marginals
    heading: Tensor  # [...,8,8,4] conditional on occupancy
    motion: Tensor  # [...,8,8,5] conditional on the destination cell

    count: Tensor  # [...,2] one body, two bodies

    @property
    def heading_joint(self):
        return self.dynamic.unsqueeze(-1) * self.heading

    @property
    def motion_joint(self) -> Tensor:
        """Per-cell P(occupied at h and incoming motion m)."""
        return self.dynamic.unsqueeze(-1) * self.motion


class ProbabilisticPhysicalDecoder(nn.Module):
    """Fuse time at each cell, mix 64 cells, then read six heads from local + context."""

    def __init__(self, config: ModelConfig = ModelConfig()):
        super().__init__()
        self.cfg = config
        w = config.decoder_width
        self.fusion = nn.Sequential(
            nn.Linear(T * config.dim, w), nn.GELU(), nn.Linear(w, w), nn.LayerNorm(w)
        )
        self.pos = _pos(1, CELLS, w)
        self.blocks = nn.ModuleList(
            TransformerBlock(w, config.decoder_heads, config.mlp_ratio)
            for _ in range(config.decoder_depth)
        )
        self.norm = nn.LayerNorm(w)
        self.heads = nn.ModuleDict(
            {
                key: nn.Sequential(nn.Linear(2 * w, w), nn.GELU(), nn.Linear(w, out))
                for key, out in (
                    ("robot", 1),
                    ("static", 1),
                    ("dynamic", 1),
                    ("heading", 4),
                    ("motion", 5),
                )
            }
        )
        self.count_head = nn.Sequential(
            nn.LayerNorm(w), nn.Linear(w, w), nn.GELU(), nn.Linear(w, 2)
        )
        self.apply(_init)
        nn.init.constant_(self.heads["dynamic"][-1].bias, -3.3)

    def forward(self, z: Tensor) -> PhysicalLogits:
        if z.ndim not in (4, 5):
            raise ValueError("Use a single [B,5,64,D] state or [B,H,5,64,D] rollout")
        _validate_latent(z, self.cfg, z.ndim)
        lead = z.shape[:-3]
        # Preserve row-major spatial identity. Mixing B and H is only a batching trick.
        tokens = z.reshape(-1, *self.cfg.latent_shape).transpose(1, 2).flatten(2)
        local = self.fusion(tokens)
        x = local + self.pos.to(local.dtype)
        for block in self.blocks:
            x = _block(block, x, self.cfg.checkpoint_blocks)
        features = torch.cat((local, self.norm(x)), dim=-1)

        def read(key):
            return self.heads[key](features).reshape(*lead, CELLS)

        return PhysicalLogits(
            read("robot"),
            read("static"),
            read("dynamic"),
            self.heads["heading"](features).reshape(*lead, CELLS, 4),
            self.heads["motion"](features).reshape(*lead, CELLS, 5),
            self.count_head(self.norm(x).mean(1)).reshape(*lead, 2),
        )


class Rollout(NamedTuple):
    initial: Tensor
    states: Tensor
    logits: PhysicalLogits


class PlusJEPA(nn.Module):
    """Online prediction, trainable decoder, projection for JEPA alignment, frozen EMA."""

    def __init__(self, config: ModelConfig = ModelConfig()):
        super().__init__()
        self.config = config
        self.encoder = Encoder(config)
        self.predictor = Predictor(config)
        self.decoder = ProbabilisticPhysicalDecoder(config)
        d = config.dim
        # Regress toward EMA token features. Keep the final norm free to express
        # reduced certainty. Never feed projections back into propagation or decoding.
        self.projector = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.projector.apply(_init)
        self.target_encoder = copy.deepcopy(self.encoder).requires_grad_(False).eval()

    def train(self, mode=True):
        super().train(mode)
        self.target_encoder.eval()
        return self

    def trainable_parameters(self):
        return (p for p in self.parameters() if p.requires_grad)

    def forward(self, history: Tensor, actions: Tensor) -> Rollout:
        z0 = self.encoder(history)
        seq = self.predictor.rollout(z0, actions)
        return Rollout(z0, seq, self.decoder(seq))

    @torch.no_grad()
    def forecast(self, history: Tensor, actions: Tensor) -> PhysicalProbabilities:
        return self(history, actions).logits.probabilities()

    @torch.no_grad()
    def update_target(self, momentum=0.99):
        """Call once AFTER an optimizer update. No dropout or running-stat buffers."""
        if not 0 <= momentum < 1:
            raise ValueError("EMA momentum must be in [0,1)")
        for target, online in zip(self.target_encoder.parameters(), self.encoder.parameters()):
            target.lerp_(online, 1.0 - momentum)

    def parameter_counts(self):
        counts = {
            key: sum(p.numel() for p in getattr(self, key).parameters())
            for key in ("encoder", "predictor", "decoder", "projector", "target_encoder")
        }
        counts["trainable"] = sum(p.numel() for p in self.trainable_parameters())
        return counts
