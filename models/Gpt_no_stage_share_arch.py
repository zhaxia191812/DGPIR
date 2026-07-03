# ============================================================
# Restormer + (Task + Degradation) GlobalPrompt
#  - Prompt modulates Attention Q/K/V (gamma,beta)
#  - Prompt modulates GDFN gate branch x2 (hidden-dim)  ✅ Scheme-2
#  - Dimension-safe (per-scale prompts + per-scale DegradationEncoder)
#  - Decoder1 cat+reduce fixed
#  - Ablation variant: no stage-wise prompt sharing
#    Re-estimate the DGPIR prompt before each Transformer block from the current feature.
# ============================================================

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

##########################################################################
# Utils
##########################################################################

def to_3d(x):
    return rearrange(x, "b c h w -> b (h w) c")

def to_4d(x, h, w):
    return rearrange(x, "b (h w) c -> b c h w", h=h, w=w)

##########################################################################
# LayerNorm
##########################################################################

class BiasFree_LayerNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        var = x.var(-1, keepdim=True, unbiased=False)
        return x / torch.sqrt(var + 1e-5) * self.weight


class WithBias_LayerNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim))

    def forward(self, x):
        mean = x.mean(-1, keepdim=True)
        var = x.var(-1, keepdim=True, unbiased=False)
        return (x - mean) / torch.sqrt(var + 1e-5) * self.weight + self.bias


class LayerNorm(nn.Module):
    def __init__(self, dim, norm_type):
        super().__init__()
        self.norm = BiasFree_LayerNorm(dim) if norm_type == "BiasFree" else WithBias_LayerNorm(dim)

    def forward(self, x):
        h, w = x.shape[-2:]
        return to_4d(self.norm(to_3d(x)), h, w)

##########################################################################
# Degradation Encoder (per-scale)
##########################################################################

class DegradationEncoder(nn.Module):
    """
    Take feature map [B,C,H,W] -> global degradation feature [B,C]
    """
    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dim, dim, 1),
            nn.GELU(),
            nn.Conv2d(dim, dim, 1),
        )

    def forward(self, x):
        return self.net(x).flatten(1)  # [B, dim]

##########################################################################
# Global Prompt (QKV + GDFN-gate)
##########################################################################

class GlobalPrompt(nn.Module):
    """
    Returns 8 tensors:
      gamma_q, beta_q, gamma_k, beta_k, gamma_v, beta_v, gamma_g, beta_g
    Each tensor shape: [B, num_heads, head_dim]
    """
    def __init__(self, dim, num_tasks, num_heads):
        super().__init__()
        assert dim % num_heads == 0, "dim must be divisible by num_heads"
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.dim = dim

        self.task_emb = nn.Embedding(num_tasks, dim)

        self.mlp = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.GELU(),
            nn.Linear(dim, dim * 8),
        )

    def forward(self, task_id, deg_feat):
        # task_id: [B] (Long), deg_feat: [B, dim]
        task_feat = self.task_emb(task_id)          # [B, dim]
        x = torch.cat([task_feat, deg_feat], dim=1) # [B, 2*dim]

        params = self.mlp(x)                        # [B, dim*8]
        params = params.view(params.size(0), 8, self.num_heads, self.head_dim)
        return params.unbind(1)  # 8 tensors

##########################################################################
# Attention (prompt-modulated Q/K/V)
##########################################################################

class Attention(nn.Module):
    def __init__(self, dim, num_heads, bias):
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))

        self.qkv = nn.Conv2d(dim, dim * 3, 1, bias=bias)
        self.dwconv = nn.Conv2d(dim * 3, dim * 3, 3, 1, 1, groups=dim * 3, bias=bias)
        self.project_out = nn.Conv2d(dim, dim, 1, bias=bias)

    def forward(self, x, prompt):
        # prompt: 8-tuple; last two are for GDFN, attention uses first 6
        gamma_q, beta_q, gamma_k, beta_k, gamma_v, beta_v, _, _ = prompt

        b, c, h, w = x.shape
        qkv = self.dwconv(self.qkv(x))
        q, k, v = qkv.chunk(3, dim=1)

        q = rearrange(q, "b (hh cc) x y -> b hh cc (x y)", hh=self.num_heads)
        k = rearrange(k, "b (hh cc) x y -> b hh cc (x y)", hh=self.num_heads)
        v = rearrange(v, "b (hh cc) x y -> b hh cc (x y)", hh=self.num_heads)

        # FiLM on Q/K/V in head_dim space
        q = q * gamma_q.unsqueeze(-1) + beta_q.unsqueeze(-1)
        k = k * gamma_k.unsqueeze(-1) + beta_k.unsqueeze(-1)
        v = v * gamma_v.unsqueeze(-1) + beta_v.unsqueeze(-1)

        # normalize along token axis
        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)

        attn = (q @ k.transpose(-2, -1)) * self.temperature
        attn = attn.softmax(dim=-1)

        out = attn @ v
        out = rearrange(out, "b hh cc (x y) -> b (hh cc) x y", x=h, y=w)
        return self.project_out(out)

##########################################################################
# FeedForward (GDFN) + Scheme-2: modulate gate x2 in hidden-dim
##########################################################################

class FeedForward(nn.Module):
    """
    Restormer GDFN:
      x -> 1x1 (dim -> 2*hidden) -> dwconv -> split -> GELU(x1) * x2 -> 1x1 (hidden -> dim)

    Scheme-2:
      Use prompt (gamma_g,beta_g in dim space) -> map to (hidden) -> modulate x2 only.
      Includes "soft start" + amplitude clamp for stability.
    """
    def __init__(self, dim, expansion, bias, gate_alpha=0.1):
        super().__init__()
        hidden = int(dim * expansion)
        self.dim = dim
        self.hidden = hidden
        self.gate_alpha = gate_alpha

        self.project_in = nn.Conv2d(dim, hidden * 2, 1, bias=bias)
        self.dwconv = nn.Conv2d(hidden * 2, hidden * 2, 3, 1, 1, groups=hidden * 2, bias=bias)
        self.project_out = nn.Conv2d(hidden, dim, 1, bias=bias)

        # prompt(dim) -> (gamma_hidden, beta_hidden) in hidden-dim
        self.to_gate = nn.Linear(dim, hidden * 2)

        # soft-start init: initially no effect (raw=0 => gamma=1, beta=0)
        nn.init.zeros_(self.to_gate.weight)
        nn.init.zeros_(self.to_gate.bias)

    def forward(self, x, prompt=None):
        x = self.project_in(x)              # [B, 2H, H, W]
        x1, x2 = self.dwconv(x).chunk(2, 1) # x2: gate branch, [B, H, H, W]

        if prompt is not None:
            # prompt provides gamma_g, beta_g in [B, heads, head_dim] => merge => [B, dim]
            gamma_g, beta_g = prompt[-2], prompt[-1]
            b = x2.size(0)
            p = (gamma_g + beta_g).reshape(b, -1)  # [B, dim]

            raw = self.to_gate(p)                  # [B, 2*hidden]
            raw_gamma, raw_beta = raw.chunk(2, dim=1)

            a = float(self.gate_alpha)
            # clamp amplitudes for stability
            gamma = 1.0 + a * torch.tanh(raw_gamma) # [B, hidden], in (1-a, 1+a)
            beta  = a * torch.tanh(raw_beta)        # [B, hidden], in (-a, a)

            gamma = gamma.unsqueeze(-1).unsqueeze(-1)  # [B, hidden,1,1]
            beta  = beta.unsqueeze(-1).unsqueeze(-1)

            # ✅ only modulate gate x2
            x2 = x2 * gamma + beta

        out = F.gelu(x1) * x2
        return self.project_out(out)

##########################################################################
# Transformer Block
##########################################################################

class TransformerBlock(nn.Module):
    def __init__(self, dim, heads, expansion, bias, norm_type, is_decoder=False, gate_alpha=0.1):
        super().__init__()
        self.norm1 = LayerNorm(dim, norm_type)
        self.attn = Attention(dim, heads, bias)

        self.norm2 = LayerNorm(dim, norm_type)
        self.ffn = FeedForward(dim, expansion, bias, gate_alpha=gate_alpha)

        self.scale = 1.5 if is_decoder else 1.0

    def forward(self, x, prompt):
        x = x + self.scale * self.attn(self.norm1(x), prompt)
        x = x + self.scale * self.ffn(self.norm2(x), prompt)  # ✅ pass prompt into GDFN
        return x

##########################################################################
# Patch / Resize
##########################################################################

class OverlapPatchEmbed(nn.Module):
    def __init__(self, inp, dim):
        super().__init__()
        self.proj = nn.Conv2d(inp, dim, 3, 1, 1)

    def forward(self, x):
        return self.proj(x)

class Downsample(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(dim, dim // 2, 3, 1, 1),
            nn.PixelUnshuffle(2)
        )

    def forward(self, x):
        return self.body(x)

class Upsample(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(dim, dim * 2, 3, 1, 1),
            nn.PixelShuffle(2)
        )

    def forward(self, x):
        return self.body(x)

##########################################################################
# DGPIR (degradation-guided prompt-based image restoration)
##########################################################################

class DGPIR(nn.Module):
    def __init__(
        self,
        inp_channels=3,
        out_channels=3,
        dim=48,
        num_tasks=3,
        num_blocks=[4, 6, 6, 8],
        heads=[1, 2, 4, 8],
        ffn_expansion_factor=2.66,
        num_refinement_blocks=4,
        LayerNorm_type="WithBias",
        bias=False,
        gate_alpha=0.1,  # for Scheme-2 gate modulation range
    ):
        super().__init__()

        self.patch = OverlapPatchEmbed(inp_channels, dim)

        # per-scale degradation encoders
        self.deg_encoders = nn.ModuleList([
            DegradationEncoder(dim),
            DegradationEncoder(dim * 2),
            DegradationEncoder(dim * 4),
            DegradationEncoder(dim * 8),
        ])

        # per-scale prompts
        self.prompts = nn.ModuleList([
            GlobalPrompt(dim * (2 ** i), num_tasks, heads[i])
            for i in range(4)
        ])

        # Encoder 1
        self.enc1 = nn.ModuleList([
            TransformerBlock(dim, heads[0], ffn_expansion_factor, bias, LayerNorm_type, is_decoder=False, gate_alpha=gate_alpha)
            for _ in range(num_blocks[0])
        ])
        self.down1 = Downsample(dim)

        # Encoder 2
        self.enc2 = nn.ModuleList([
            TransformerBlock(dim * 2, heads[1], ffn_expansion_factor, bias, LayerNorm_type, is_decoder=False, gate_alpha=gate_alpha)
            for _ in range(num_blocks[1])
        ])
        self.down2 = Downsample(dim * 2)

        # Encoder 3
        self.enc3 = nn.ModuleList([
            TransformerBlock(dim * 4, heads[2], ffn_expansion_factor, bias, LayerNorm_type, is_decoder=False, gate_alpha=gate_alpha)
            for _ in range(num_blocks[2])
        ])
        self.down3 = Downsample(dim * 4)

        # Latent
        self.latent = nn.ModuleList([
            TransformerBlock(dim * 8, heads[3], ffn_expansion_factor, bias, LayerNorm_type, is_decoder=False, gate_alpha=gate_alpha)
            for _ in range(num_blocks[3])
        ])

        # Decoder 3
        self.up3 = Upsample(dim * 8)
        self.reduce3 = nn.Conv2d(dim * 8, dim * 4, 1, bias=bias)  # cat: (dim*4 + dim*4)=dim*8 -> dim*4
        self.dec3 = nn.ModuleList([
            TransformerBlock(dim * 4, heads[2], ffn_expansion_factor, bias, LayerNorm_type, is_decoder=True, gate_alpha=gate_alpha)
            for _ in range(num_blocks[2])
        ])

        # Decoder 2
        self.up2 = Upsample(dim * 4)
        self.reduce2 = nn.Conv2d(dim * 4, dim * 2, 1, bias=bias)  # cat: (dim*2 + dim*2)=dim*4 -> dim*2
        self.dec2 = nn.ModuleList([
            TransformerBlock(dim * 2, heads[1], ffn_expansion_factor, bias, LayerNorm_type, is_decoder=True, gate_alpha=gate_alpha)
            for _ in range(num_blocks[1])
        ])

        # Decoder 1 (fixed)
        self.up1 = Upsample(dim * 2)
        self.reduce1 = nn.Conv2d(dim * 2, dim, 1, bias=bias)       # cat: (dim + dim)=2dim -> dim
        self.dec1 = nn.ModuleList([
            TransformerBlock(dim, heads[0], ffn_expansion_factor, bias, LayerNorm_type, is_decoder=True, gate_alpha=gate_alpha)
            for _ in range(num_blocks[0])
        ])

        # Refine (fixed at dim)
        self.refine = nn.ModuleList([
            TransformerBlock(dim, heads[0], ffn_expansion_factor, bias, LayerNorm_type, is_decoder=True, gate_alpha=gate_alpha)
            for _ in range(num_refinement_blocks)
        ])

        # Output head (fixed at dim)
        self.output = nn.Conv2d(dim, out_channels, 3, 1, 1, bias=bias)

    def forward(self, x, task_id):
        """
        x: [B, inp_channels, H, W]
        task_id: [B] LongTensor
        """
        fe = self.patch(x)

        # Encoder 1
        for blk in self.enc1:
            deg1 = self.deg_encoders[0](fe)      # [B, dim]
            p1 = self.prompts[0](task_id, deg1)  # re-estimated per block
            fe = blk(fe, p1)
        skip1 = fe

        # Encoder 2
        fe = self.down1(fe)
        for blk in self.enc2:
            deg2 = self.deg_encoders[1](fe)      # [B, 2dim]
            p2 = self.prompts[1](task_id, deg2)
            fe = blk(fe, p2)
        skip2 = fe

        # Encoder 3
        fe = self.down2(fe)
        for blk in self.enc3:
            deg3 = self.deg_encoders[2](fe)      # [B, 4dim]
            p3 = self.prompts[2](task_id, deg3)
            fe = blk(fe, p3)
        skip3 = fe

        # Latent
        fe = self.down3(fe)
        for blk in self.latent:
            deg4 = self.deg_encoders[3](fe)      # [B, 8dim]
            p4 = self.prompts[3](task_id, deg4)
            fe = blk(fe, p4)

        # Decoder 3
        fe = self.up3(fe)
        fe = self.reduce3(torch.cat([fe, skip3], dim=1))
        for blk in self.dec3:
            deg3 = self.deg_encoders[2](fe)
            p3 = self.prompts[2](task_id, deg3)
            fe = blk(fe, p3)

        # Decoder 2
        fe = self.up2(fe)
        fe = self.reduce2(torch.cat([fe, skip2], dim=1))
        for blk in self.dec2:
            deg2 = self.deg_encoders[1](fe)
            p2 = self.prompts[1](task_id, deg2)
            fe = blk(fe, p2)

        # Decoder 1 (fixed)
        fe = self.up1(fe)                         # [B, dim, H, W]
        fe = torch.cat([fe, skip1], dim=1)        # [B, 2dim, H, W]
        fe = self.reduce1(fe)                     # [B, dim, H, W]
        for blk in self.dec1:
            deg1 = self.deg_encoders[0](fe)
            p1 = self.prompts[0](task_id, deg1)
            fe = blk(fe, p1)

        # Refine
        for blk in self.refine:
            deg1 = self.deg_encoders[0](fe)
            p1 = self.prompts[0](task_id, deg1)
            fe = blk(fe, p1)

        return self.output(fe) + x, self.output(fe)


# Backward-compatible alias for checkpoints/scripts created before the
# public naming cleanup.
Gpt_no_stage_share = DGPIR
