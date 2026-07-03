# ============================================================
# File: gpt_gdfn_only.py
# Mode: GDFN Modulation ONLY
# Changes: Removes Attention prompting to fix DDP unused param errors.
# ============================================================

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


def to_3d(x):
    return rearrange(x, "b c h w -> b (h w) c")


def to_4d(x, h, w):
    return rearrange(x, "b (h w) c -> b c h w", h=h, w=w)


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


class DegradationEncoder(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dim, dim, 1),
            nn.GELU(),
            nn.Conv2d(dim, dim, 1),
        )

    def forward(self, x):
        return self.net(x).flatten(1)


# === 修改点 1: GlobalPrompt 只输出 2 个参数 (GDFN gamma/beta) ===
class GlobalPrompt(nn.Module):
    def __init__(self, dim, num_tasks, num_heads):
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.dim = dim

        self.task_emb = nn.Embedding(num_tasks, dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.GELU(),
            nn.Linear(dim, dim * 2),  # <--- Changed from 8 to 2
        )

    def forward(self, task_id, deg_feat):
        task_feat = self.task_emb(task_id)
        x = torch.cat([task_feat, deg_feat], dim=1)
        params = self.mlp(x)
        # View as 2 tensors
        params = params.view(params.size(0), 2, self.num_heads, self.head_dim)
        return params.unbind(1)


# === 修改点 2: Attention 删除了 prompt 逻辑 ===
class Attention(nn.Module):
    def __init__(self, dim, num_heads, bias):
        super().__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))
        self.qkv = nn.Conv2d(dim, dim * 3, 1, bias=bias)
        self.dwconv = nn.Conv2d(dim * 3, dim * 3, 3, 1, 1, groups=dim * 3, bias=bias)
        self.project_out = nn.Conv2d(dim, dim, 1, bias=bias)

    def forward(self, x):  # No prompt arg
        b, c, h, w = x.shape
        qkv = self.dwconv(self.qkv(x))
        q, k, v = qkv.chunk(3, dim=1)
        q = rearrange(q, "b (hh cc) x y -> b hh cc (x y)", hh=self.num_heads)
        k = rearrange(k, "b (hh cc) x y -> b hh cc (x y)", hh=self.num_heads)
        v = rearrange(v, "b (hh cc) x y -> b hh cc (x y)", hh=self.num_heads)

        # Removed FiLM modulation here
        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)
        attn = (q @ k.transpose(-2, -1)) * self.temperature
        attn = attn.softmax(dim=-1)
        out = attn @ v
        out = rearrange(out, "b hh cc (x y) -> b (hh cc) x y", x=h, y=w)
        return self.project_out(out)


class FeedForward(nn.Module):
    def __init__(self, dim, expansion, bias, gate_alpha=0.1):
        super().__init__()
        hidden = int(dim * expansion)
        self.dim = dim
        self.hidden = hidden
        self.gate_alpha = gate_alpha

        self.project_in = nn.Conv2d(dim, hidden * 2, 1, bias=bias)
        self.dwconv = nn.Conv2d(hidden * 2, hidden * 2, 3, 1, 1, groups=hidden * 2, bias=bias)
        self.project_out = nn.Conv2d(hidden, dim, 1, bias=bias)
        self.to_gate = nn.Linear(dim, hidden * 2)

        nn.init.zeros_(self.to_gate.weight)
        nn.init.zeros_(self.to_gate.bias)

    def forward(self, x, prompt):
        x = self.project_in(x)
        x1, x2 = self.dwconv(x).chunk(2, 1)

        # Prompt logic kept intact
        gamma_g, beta_g = prompt[0], prompt[1]  # <--- Index 0 and 1
        b = x2.size(0)
        p = (gamma_g + beta_g).reshape(b, -1)
        raw = self.to_gate(p)
        raw_gamma, raw_beta = raw.chunk(2, dim=1)
        a = float(self.gate_alpha)
        gamma = 1.0 + a * torch.tanh(raw_gamma)
        beta = a * torch.tanh(raw_beta)
        gamma = gamma.unsqueeze(-1).unsqueeze(-1)
        beta = beta.unsqueeze(-1).unsqueeze(-1)
        x2 = x2 * gamma + beta

        out = F.gelu(x1) * x2
        return self.project_out(out)


class TransformerBlock(nn.Module):
    def __init__(self, dim, heads, expansion, bias, norm_type, is_decoder=False, gate_alpha=0.1):
        super().__init__()
        self.norm1 = LayerNorm(dim, norm_type)
        self.attn = Attention(dim, heads, bias)
        self.norm2 = LayerNorm(dim, norm_type)
        self.ffn = FeedForward(dim, expansion, bias, gate_alpha)
        self.scale = 1.5 if is_decoder else 1.0

    def forward(self, x, prompt):
        # Only pass prompt to FFN
        x = x + self.scale * self.attn(self.norm1(x))
        x = x + self.scale * self.ffn(self.norm2(x), prompt)
        return x


class OverlapPatchEmbed(nn.Module):
    def __init__(self, inp, dim):
        super().__init__()
        self.proj = nn.Conv2d(inp, dim, 3, 1, 1)

    def forward(self, x): return self.proj(x)


class Downsample(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(dim, dim // 2, 3, 1, 1), nn.PixelUnshuffle(2))

    def forward(self, x): return self.body(x)


class Upsample(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(dim, dim * 2, 3, 1, 1), nn.PixelShuffle(2))

    def forward(self, x): return self.body(x)


class Restormer(nn.Module):
    def __init__(self, inp_channels=3, out_channels=3, dim=48, num_tasks=3, num_blocks=[4, 6, 6, 8], heads=[1, 2, 4, 8],
                 ffn_expansion_factor=2.66, num_refinement_blocks=4, LayerNorm_type="WithBias", bias=False,
                 gate_alpha=0.1):
        super().__init__()
        self.patch = OverlapPatchEmbed(inp_channels, dim)
        self.deg_encoders = nn.ModuleList([DegradationEncoder(dim * (2 ** i)) for i in range(4)])
        self.prompts = nn.ModuleList([GlobalPrompt(dim * (2 ** i), num_tasks, heads[i]) for i in range(4)])

        self.enc1 = nn.ModuleList(
            [TransformerBlock(dim, heads[0], ffn_expansion_factor, bias, LayerNorm_type) for _ in range(num_blocks[0])])
        self.down1 = Downsample(dim)
        self.enc2 = nn.ModuleList(
            [TransformerBlock(dim * 2, heads[1], ffn_expansion_factor, bias, LayerNorm_type) for _ in
             range(num_blocks[1])])
        self.down2 = Downsample(dim * 2)
        self.enc3 = nn.ModuleList(
            [TransformerBlock(dim * 4, heads[2], ffn_expansion_factor, bias, LayerNorm_type) for _ in
             range(num_blocks[2])])
        self.down3 = Downsample(dim * 4)
        self.latent = nn.ModuleList(
            [TransformerBlock(dim * 8, heads[3], ffn_expansion_factor, bias, LayerNorm_type) for _ in
             range(num_blocks[3])])

        self.up3 = Upsample(dim * 8)
        self.reduce3 = nn.Conv2d(dim * 8, dim * 4, 1, bias=bias)
        self.dec3 = nn.ModuleList(
            [TransformerBlock(dim * 4, heads[2], ffn_expansion_factor, bias, LayerNorm_type, True) for _ in
             range(num_blocks[2])])

        self.up2 = Upsample(dim * 4)
        self.reduce2 = nn.Conv2d(dim * 4, dim * 2, 1, bias=bias)
        self.dec2 = nn.ModuleList(
            [TransformerBlock(dim * 2, heads[1], ffn_expansion_factor, bias, LayerNorm_type, True) for _ in
             range(num_blocks[1])])

        self.up1 = Upsample(dim * 2)
        self.reduce1 = nn.Conv2d(dim * 2, dim, 1, bias=bias)
        self.dec1 = nn.ModuleList(
            [TransformerBlock(dim, heads[0], ffn_expansion_factor, bias, LayerNorm_type, True) for _ in
             range(num_blocks[0])])

        self.refine = nn.ModuleList(
            [TransformerBlock(dim, heads[0], ffn_expansion_factor, bias, LayerNorm_type, True) for _ in
             range(num_refinement_blocks)])
        self.output = nn.Conv2d(dim, out_channels, 3, 1, 1, bias=bias)

    def forward(self, x, task_id):
        fe = self.patch(x)
        # Enc1
        deg1 = self.deg_encoders[0](fe)
        p1 = self.prompts[0](task_id, deg1)
        for blk in self.enc1: fe = blk(fe, p1)
        skip1 = fe
        # Enc2
        fe = self.down1(fe)
        deg2 = self.deg_encoders[1](fe)
        p2 = self.prompts[1](task_id, deg2)
        for blk in self.enc2: fe = blk(fe, p2)
        skip2 = fe
        # Enc3
        fe = self.down2(fe)
        deg3 = self.deg_encoders[2](fe)
        p3 = self.prompts[2](task_id, deg3)
        for blk in self.enc3: fe = blk(fe, p3)
        skip3 = fe
        # Latent
        fe = self.down3(fe)
        deg4 = self.deg_encoders[3](fe)
        p4 = self.prompts[3](task_id, deg4)
        for blk in self.latent: fe = blk(fe, p4)
        # Dec3
        fe = self.up3(fe)
        fe = self.reduce3(torch.cat([fe, skip3], dim=1))
        for blk in self.dec3: fe = blk(fe, p3)
        # Dec2
        fe = self.up2(fe)
        fe = self.reduce2(torch.cat([fe, skip2], dim=1))
        for blk in self.dec2: fe = blk(fe, p2)
        # Dec1
        fe = self.up1(fe)
        fe = torch.cat([fe, skip1], dim=1)
        fe = self.reduce1(fe)
        for blk in self.dec1: fe = blk(fe, p1)
        # Refine
        for blk in self.refine: fe = blk(fe, p1)
        return self.output(fe) + x, self.output(fe)