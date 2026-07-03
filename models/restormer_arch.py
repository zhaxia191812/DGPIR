## Restormer Encoder for 1D Noise Estimation
## Configured for robust handling of 512x512 or any other resolution.

import torch
import torch.nn as nn
import torch.nn.functional as F
import numbers


##########################################################################
## Part 1: 基础组件 (原生 PyTorch 实现)
##########################################################################

def to_3d(x):
    # [B, C, H, W] -> [B, H*W, C]
    b, c, h, w = x.shape
    return x.permute(0, 2, 3, 1).reshape(b, h * w, c)


def to_4d(x, h, w):
    # [B, H*W, C] -> [B, C, H, W]
    b, hw, c = x.shape
    return x.reshape(b, h, w, c).permute(0, 3, 1, 2)


class BiasFree_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(BiasFree_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)
        assert len(normalized_shape) == 1
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return x / torch.sqrt(sigma + 1e-5) * self.weight


class WithBias_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(WithBias_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)
        assert len(normalized_shape) == 1
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        mu = x.mean(-1, keepdim=True)
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return (x - mu) / torch.sqrt(sigma + 1e-5) * self.weight + self.bias


class LayerNorm(nn.Module):
    def __init__(self, dim, LayerNorm_type):
        super(LayerNorm, self).__init__()
        if LayerNorm_type == 'BiasFree':
            self.body = BiasFree_LayerNorm(dim)
        else:
            self.body = WithBias_LayerNorm(dim)

    def forward(self, x):
        h, w = x.shape[-2:]
        return to_4d(self.body(to_3d(x)), h, w)


class FeedForward(nn.Module):
    def __init__(self, dim, ffn_expansion_factor, bias):
        super(FeedForward, self).__init__()
        hidden_features = int(dim * ffn_expansion_factor)
        self.project_in = nn.Conv2d(dim, hidden_features * 2, kernel_size=1, bias=bias)
        self.dwconv = nn.Conv2d(hidden_features * 2, hidden_features * 2, kernel_size=3, stride=1, padding=1,
                                groups=hidden_features * 2, bias=bias)
        self.project_out = nn.Conv2d(hidden_features, dim, kernel_size=1, bias=bias)

    def forward(self, x):
        x = self.project_in(x)
        x1, x2 = self.dwconv(x).chunk(2, dim=1)
        x = F.gelu(x1) * x2
        x = self.project_out(x)
        return x


class Attention(nn.Module):
    def __init__(self, dim, num_heads, bias):
        super(Attention, self).__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))

        self.qkv = nn.Conv2d(dim, dim * 3, kernel_size=1, bias=bias)
        self.qkv_dwconv = nn.Conv2d(dim * 3, dim * 3, kernel_size=3, stride=1, padding=1, groups=dim * 3, bias=bias)
        self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)

    def forward(self, x):
        b, c, h, w = x.shape

        # --- 健壮性检查 ---
        if c % self.num_heads != 0:
            raise ValueError(
                f"[配置错误] 输入通道数 C={c} 无法被头数 Heads={self.num_heads} 整除。请修改 dim 或 heads 参数。")

        # 1. 生成 Q, K, V
        qkv = self.qkv_dwconv(self.qkv(x))
        q, k, v = qkv.chunk(3, dim=1)

        # 2. Reshape (使用原生 PyTorch view，不依赖 einops)
        ch_per_head = c // self.num_heads

        # [B, C, H, W] -> [B, Heads, Ch_per_head, H*W]
        # 注意：这里的 H*W 对于 512x512 就是 262144
        q = q.view(b, self.num_heads, ch_per_head, h * w)
        k = k.view(b, self.num_heads, ch_per_head, h * w)
        v = v.view(b, self.num_heads, ch_per_head, h * w)

        # 3. 计算通道互协方差 Attention (Channel Covariance)
        q = torch.nn.functional.normalize(q, dim=-1)
        k = torch.nn.functional.normalize(k, dim=-1)

        # 形状变化: [B, Heads, Ch, HW] @ [B, Heads, HW, Ch] -> [B, Heads, Ch, Ch]
        # 这里的计算量只与通道数有关，与 HW (512x512) 无关，所以 Restormer 处理大图很快
        attn = (q @ k.transpose(-2, -1)) * self.temperature
        attn = attn.softmax(dim=-1)

        # 4. 聚合
        out = (attn @ v)  # [B, Heads, Ch, HW]

        # 5. 恢复形状
        out = out.reshape(b, c, h, w)

        out = self.project_out(out)
        return out


class TransformerBlock(nn.Module):
    def __init__(self, dim, num_heads, ffn_expansion_factor, bias, LayerNorm_type):
        super(TransformerBlock, self).__init__()
        self.norm1 = LayerNorm(dim, LayerNorm_type)
        self.attn = Attention(dim, num_heads, bias)
        self.norm2 = LayerNorm(dim, LayerNorm_type)
        self.ffn = FeedForward(dim, ffn_expansion_factor, bias)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


class OverlapPatchEmbed(nn.Module):
    def __init__(self, in_c=3, embed_dim=48, bias=False):
        super(OverlapPatchEmbed, self).__init__()
        self.proj = nn.Conv2d(in_c, embed_dim, kernel_size=3, stride=1, padding=1, bias=bias)

    def forward(self, x):
        x = self.proj(x)
        return x


class Downsample(nn.Module):
    def __init__(self, n_feat):
        super(Downsample, self).__init__()
        self.body = nn.Sequential(nn.Conv2d(n_feat, n_feat // 2, kernel_size=3, stride=1, padding=1, bias=False),
                                  nn.PixelUnshuffle(2))

    def forward(self, x):
        return self.body(x)


##########################################################################
## Part 2: 噪声提取与级联融合模块
##########################################################################

class SelfCompression(nn.Module):
    def __init__(self, channels):
        super(SelfCompression, self).__init__()
        self.attn_net = nn.Sequential(
            nn.Conv2d(channels, channels // 4, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(channels // 4, 1, kernel_size=1)
        )

    def forward(self, x):
        # x: [B, C, H, W]
        attn_score = self.attn_net(x)
        attn_map = F.softmax(attn_score, dim=2)
        out = (x * attn_map).sum(dim=2, keepdim=True)
        return out


class GuidedVerticalCompression(nn.Module):
    def __init__(self, in_channels, guide_channels):
        super(GuidedVerticalCompression, self).__init__()
        self.attn_embedding = nn.Sequential(
            nn.Conv2d(in_channels + guide_channels, in_channels // 2, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(in_channels // 2, 1, kernel_size=1)
        )
        self.proj = nn.Conv2d(in_channels, in_channels, kernel_size=1)

    def forward(self, x, guide_feat):
        b, c, h, w = x.shape
        # 宽度对齐
        if guide_feat.shape[-1] != w:
            guide_feat = F.interpolate(guide_feat, size=(1, w), mode='bilinear', align_corners=False)

        # 高度广播
        guide_feat_expanded = guide_feat.expand(-1, -1, h, -1)

        combined = torch.cat([x, guide_feat_expanded], dim=1)
        attn_score = self.attn_embedding(combined)
        attn_map = F.softmax(attn_score, dim=2)

        out = (self.proj(x) * attn_map).sum(dim=2, keepdim=True)
        return out


class FusionBlock(nn.Module):
    def __init__(self, current_dim, guide_dim, out_dim):
        super(FusionBlock, self).__init__()
        self.fusion = nn.Sequential(
            nn.Conv2d(current_dim + guide_dim, out_dim, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(out_dim, out_dim, kernel_size=3, padding=1, groups=out_dim),
            nn.Conv2d(out_dim, out_dim, kernel_size=1)
        )

    def forward(self, current_1d, guide_1d):
        target_w = current_1d.shape[-1]
        if guide_1d.shape[-1] != target_w:
            guide_1d = F.interpolate(guide_1d, size=(1, target_w), mode='bilinear', align_corners=False)

        concat = torch.cat([current_1d, guide_1d], dim=1)
        return self.fusion(concat)


class Restormer(nn.Module):
    def __init__(self,
                 inp_channels=3,
                 out_channels=3,
                 dim=48,
                 num_blocks=[4, 6, 6, 8],
                 heads=[1, 2, 4, 8],
                 ffn_expansion_factor=2.66,
                 bias=False,
                 LayerNorm_type='WithBias',
                 num_refinement_blocks=4,
                 dual_pixel_task=False,
                 use_range_constraint=True,
                 **kwargs
                 ):
        super(Restormer, self).__init__()
        self.use_range_constraint = use_range_constraint

        # 1. Restormer Encoder
        self.patch_embed = OverlapPatchEmbed(inp_channels, dim)
        self.encoder_level1 = nn.Sequential(*[
            TransformerBlock(dim=dim, num_heads=heads[0], ffn_expansion_factor=ffn_expansion_factor, bias=bias,
                             LayerNorm_type=LayerNorm_type) for i in range(num_blocks[0])])
        self.down1_2 = Downsample(dim)
        self.encoder_level2 = nn.Sequential(*[
            TransformerBlock(dim=int(dim * 2 ** 1), num_heads=heads[1], ffn_expansion_factor=ffn_expansion_factor,
                             bias=bias, LayerNorm_type=LayerNorm_type) for i in range(num_blocks[1])])
        self.down2_3 = Downsample(int(dim * 2 ** 1))
        self.encoder_level3 = nn.Sequential(*[
            TransformerBlock(dim=int(dim * 2 ** 2), num_heads=heads[2], ffn_expansion_factor=ffn_expansion_factor,
                             bias=bias, LayerNorm_type=LayerNorm_type) for i in range(num_blocks[2])])
        self.down3_4 = Downsample(int(dim * 2 ** 2))
        self.latent = nn.Sequential(*[
            TransformerBlock(dim=int(dim * 2 ** 3), num_heads=heads[3], ffn_expansion_factor=ffn_expansion_factor,
                             bias=bias, LayerNorm_type=LayerNorm_type) for i in range(num_blocks[3])])

        # 2. Noise Extraction
        dims = [dim, int(dim * 2 ** 1), int(dim * 2 ** 2), int(dim * 2 ** 3)]

        self.compress4 = SelfCompression(channels=dims[3])
        self.compress3 = GuidedVerticalCompression(in_channels=dims[2], guide_channels=dims[3])
        self.fuse3 = FusionBlock(current_dim=dims[2], guide_dim=dims[3], out_dim=dims[2])
        self.compress2 = GuidedVerticalCompression(in_channels=dims[1], guide_channels=dims[2])
        self.fuse2 = FusionBlock(current_dim=dims[1], guide_dim=dims[2], out_dim=dims[1])
        self.compress1 = GuidedVerticalCompression(in_channels=dims[0], guide_channels=dims[1])
        self.fuse1 = FusionBlock(current_dim=dims[0], guide_dim=dims[1], out_dim=dims[0])

        self.final_proj = nn.Conv2d(dims[0], out_channels, kernel_size=3, padding=1, bias=bias)

    def forward(self, inp_img):
        # Step 1: Encoder
        #宽度是有pad
        inp_enc_level1 = self.patch_embed(inp_img)#inp_img: [1, 3, 512, 640] inp_enc_level1: [1, 32, 512, 640]
        f1 = self.encoder_level1(inp_enc_level1)#[1, 32, 512, 640]
        inp_enc_level2 = self.down1_2(f1)#[1, 64, 256, 320]
        f2 = self.encoder_level2(inp_enc_level2)#[1, 64, 256, 320]
        inp_enc_level3 = self.down2_3(f2)#[1, 128, 128, 160]
        f3 = self.encoder_level3(inp_enc_level3)#[1, 128, 128, 160]
        inp_enc_level4 = self.down3_4(f3)#[1, 64, 256, 320]
        f4 = self.latent(inp_enc_level4)#[1, 256, 64, 80]

        # Step 2: Cascade Fusion
        n4 = self.compress4(f4) #n4:[1, 256, 1, 80]
        raw_n3 = self.compress3(f3, guide_feat=n4)#[1, 128, 1, 160]
        n3 = self.fuse3(raw_n3, n4)#[1, 128, 1, 160]
        raw_n2 = self.compress2(f2, guide_feat=n3)#[1, 64, 1, 320]
        n2 = self.fuse2(raw_n2, n3)#[1, 64, 1, 320]
        raw_n1 = self.compress1(f1, guide_feat=n2)#[1, 32, 1, 640]
        n1 = self.fuse1(raw_n1, n2)#[1, 32, 1, 640]



        # Step 3: Output
        out = self.final_proj(n1)#[1, 3, 1, 512]


        if self.use_range_constraint:
            # out = 1.0 + 0.1 * torch.tanh(out)
            out = 1.0 + out

        return out

