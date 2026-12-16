import torch
import torch.nn as nn
import numpy as np
import math
from timm.models.vision_transformer import PatchEmbed, Attention, Mlp
from timm.layers import DropPath
from einops import rearrange, reduce, repeat
from lib.models.axial_attention import AxialAttention

import sys, os
#print("CWD =", os.getcwd())
#print("sys.path =", sys.path)


# 调制函数，用于 AdaLN (Adaptive LayerNorm)。
def modulate(x, shift, scale, T):
    # # x 最后两个维度：N = 1024, M = 256
    N, M = x.shape[-2], x.shape[-1]
    # # scale 的维度告诉我们 B = 16，T = 15
    B = scale.shape[0]
    # 原来 x:   (240, 1024, 256)-> (16, 15360, 256)   # 因为 15 * 1024 = 15360
    # 目的：恢复 batch 维度，使每个 batch 的 shift/scale 能分别调制自己的样本。
    x = rearrange(x, '(b t) n m-> b (t n) m', b=B, t=T, n=N, m=M) # 分批次进行调控

    # 进行逐通道调制：
    # scale.unsqueeze(1)变为(16, 1, 256)，shift.unsqueeze(1) 变为 (16, 1, 256)
    # 广播后会扩展为：(16, 15360, 256)，即：对 batch 内所有 15360 个 token 的每个通道执行相同的仿射变换。
    x = x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)

    # 数值形状变化：(16, 15360, 256) → (240, 1024, 256)，变回原来的 token 形式，使后续 attention 继续处理。
    x = rearrange(x, 'b (t n) m-> (b t) n m', b=B, t=T, n=N, m=M)
    return x


#################################################################################
#               Embedding Layers for Timesteps and Class Labels                 #
#################################################################################
# 扩散模型必须有 timestep embedding，这里使用和 GLIDE/DiT 相同的方法。
class TimestepEmbedder(nn.Module):
    """
    Embeds scalar timesteps into vector representations.
    """

    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        """
        Create sinusoidal timestep embeddings.
        :param t: a 1-D Tensor of N indices, one per batch element.
                          These may be fractional.
        :param dim: the dimension of the output.
        :param max_period: controls the minimum frequency of the embeddings.
        :return: an (N, D) Tensor of positional embeddings.
        """
        # https://github.com/openai/glide-text2im/blob/main/glide_text2im/nn.py
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
        ).to(device=t.device)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t):
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        t_emb = self.mlp(t_freq)
        return t_emb


#对每一帧的观测日期做正弦编码，输出 (B, T, C),用于建模时间序列本身的真实时间。
class DateEmbedder(nn.Module):
    """
    Modified from https://github.com/VSainteuf/utae-paps/blob/main/src/backbones/positional_encoding.py
    """
    def __init__(self, d: int, T: int = 10000, repeat: int | None = None, offset: int = 0):
        super().__init__()
        self.d = d
        self.T = T
        self.repeat = repeat
        self.denom = torch.pow(
            T, 2 * torch.div(torch.arange(offset, offset + d).float(), 2, rounding_mode='floor') / d
        )

    def forward(self, dates):

        self.denom = self.denom.to(dates.device)

        # B x T x C, where B is equal to batch_size * H * W
        sinusoid_table = (
            dates[:, :, None] / self.denom[None, None, :]
        )
        sinusoid_table[:, :, 0::2] = torch.sin(sinusoid_table[:, :, 0::2])  # dim 2i
        sinusoid_table[:, :, 1::2] = torch.cos(sinusoid_table[:, :, 1::2])  # dim 2i+1

        if self.repeat is not None:
            sinusoid_table = torch.cat(
                [sinusoid_table for _ in range(self.repeat)], dim=-1
            )

        return sinusoid_table


class LabelEmbedder(nn.Module):
    """
    Embeds class labels into vector representations. Also handles label dropout for classifier-free guidance.
    """

    def __init__(self, num_classes, hidden_size, dropout_prob):
        super().__init__()
        use_cfg_embedding = dropout_prob > 0
        self.embedding_table = nn.Embedding(num_classes + use_cfg_embedding, hidden_size)
        self.num_classes = num_classes
        self.dropout_prob = dropout_prob

    def token_drop(self, labels, force_drop_ids=None):
        """
        Drops labels to enable classifier-free guidance.
        """
        if force_drop_ids is None:
            drop_ids = torch.rand(labels.shape[0], device=labels.device) < self.dropout_prob
        else:
            drop_ids = force_drop_ids == 1
        labels = torch.where(drop_ids, self.num_classes, labels)
        return labels

    def forward(self, labels, train, force_drop_ids=None):
        use_dropout = self.dropout_prob > 0
        if (train and use_dropout) or (force_drop_ids is not None):
            labels = self.token_drop(labels, force_drop_ids)
        embeddings = self.embedding_table(labels)
        return embeddings


def drop_path(x, drop_prob: float = 0., training: bool = False):
    """Drop paths (Stochastic Depth) per sample (when applied in main path of residual blocks).
    This is the same as the DropConnect impl I created for EfficientNet, etc networks, however,
    the original name is misleading as 'Drop Connect' is a different form of dropout in a separate paper...
    See discussion: https://github.com/tensorflow/tpu/issues/494#issuecomment-532968956 ... I've opted for
    changing the layer and argument names to 'drop path' rather than mix DropConnect as a layer name and use
    'survival rate' as the argument.
    """
    if drop_prob == 0. or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)  # work with diff dim tensors, not just 2D ConvNets
    random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
    random_tensor.floor_()  # binarize
    output = x.div(keep_prob) * random_tensor
    return output


#################################################################################
#                   Sine/Cosine Positional Embedding Functions                  #
#################################################################################
# https://github.com/facebookresearch/mae/blob/main/util/pos_embed.py

def get_2d_sincos_pos_embed(embed_dim, grid_size, cls_token=False, extra_tokens=0):
    """
    grid_size: int of the grid height and width
    return:
    pos_embed: [grid_size*grid_size, embed_dim] or [1+grid_size*grid_size, embed_dim] (w/ or w/o cls_token)
    """
    grid_h = np.arange(grid_size, dtype=np.float32)
    grid_w = np.arange(grid_size, dtype=np.float32)
    grid = np.meshgrid(grid_w, grid_h)  # here w goes first
    grid = np.stack(grid, axis=0)

    grid = grid.reshape([2, 1, grid_size, grid_size])
    pos_embed = get_2d_sincos_pos_embed_from_grid(embed_dim, grid)
    if cls_token and extra_tokens > 0:
        pos_embed = np.concatenate([np.zeros([extra_tokens, embed_dim]), pos_embed], axis=0)
    return pos_embed


def get_2d_sincos_pos_embed_from_grid(embed_dim, grid):
    assert embed_dim % 2 == 0

    # use half of dimensions to encode grid_h
    emb_h = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[0])  # (H*W, D/2)
    emb_w = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[1])  # (H*W, D/2)

    emb = np.concatenate([emb_h, emb_w], axis=1)  # (H*W, D)
    return emb


def get_1d_sincos_pos_embed_from_grid(embed_dim, pos):
    """
    embed_dim: output dimension for each position
    pos: a list of positions to be encoded: size (M,)
    out: (M, D)
    """
    assert embed_dim % 2 == 0
    omega = np.arange(embed_dim // 2, dtype=np.float64)
    omega /= embed_dim / 2.
    omega = 1. / 10000 ** omega  # (D/2,)

    pos = pos.reshape(-1)  # (M,)
    out = np.einsum('m,d->md', pos, omega)  # (M, D/2), outer product

    emb_sin = np.sin(out)  # (M, D/2)
    emb_cos = np.cos(out)  # (M, D/2)

    emb = np.concatenate([emb_sin, emb_cos], axis=1)  # (M, D)
    return emb

#################################################################################
#                                 Core Denoising Transformer                    #
#################################################################################
#在 Attention 中，第一维是并行维度，第二维是序列维度，第三维是 embedding 维度。
#注意力计算要求输入恰好为这三维结构，不能多也不能少。

# __init__()参数是“配置”，告诉这一层应该有多少维度、多少头、是否加 bias。
# self.xxx 是“真正的参数”，模型训练过程中不断更新的权重。
class Ori_CrossAttention(nn.Module):
    def __init__( #这一层的超参数：不可训练
            self,
            dim,
            num_heads=8,
            qkv_bias=False,
            attn_drop=0.,
            proj_drop=0.,
    ):
        super().__init__()
        self.num_heads = num_heads #self.xxx 是实际可训练的模型参数（weights），会参与 forward 计算。
        head_dim = dim // num_heads
        #为什么这里 num_heads 和 scale 使用 self.xxx？
        # 如果你不用 self.num_heads，那 forward 就没有办法知道 num_heads 的值。
        # 保存模型时，PyTorch 会保存所有 self.xxx
        # （它会记录模型结构），如果将来你：修改 num_heads，但模型 checkpoint 是旧的，那么 PyTorch 会报错（shape mismatch）
        #因此：self.num_heads 和 self.scale 是模型结构的一部分，必须存下来。
        #总结：把所有“需要跨 forward 保留、在模型中持续存在的”变量写成 self.xxx，
        self.scale = head_dim ** -0.5

        self.wq = nn.Linear(dim, dim, bias=qkv_bias)
        self.wk = nn.Linear(dim, dim, bias=qkv_bias)
        self.wv = nn.Linear(dim, dim, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    '''
    假设：batch size = 16,时序长度 T = 15,token（patch）数量 N = 1024,embedding 维度 C = 256
    在进入 CrossAttentionBlock 前，数据已经 reshape 成：(B*T, N, C)
    batch = 16，T = 15，B_big = B*T = 16*15 = 240
    于是：x = (240, 1024, 256)，SAR = (240, 1024, 256)

    '''
    def forward(self, x, SAR):#NOTE: This module is only called when SAR is provided.
        B, N, C = x.shape
        # BNC -> BNH(C/H) -> BHN(C/H)
        # (240, 1024, 256) -> (240, 1024, 8, 32) -> (240, 8, 1024, 32)
        q = self.wq(x).reshape(B, N, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)
        # BNC -> BNH(C/H) -> BHN(C/H)
        k = self.wk(SAR).reshape(B, N, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)
        # BNC -> BNH(C/H) -> BHN(C/H)
        v = self.wv(SAR).reshape(B, N, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)
        # attn = (240, 8, 1024, 1024)
        attn = (q @ k.transpose(-2, -1)) * self.scale  # BHN(C/H) @ BH(C/H)N -> BHNN
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        #(240, 8, 1024, 32) -> (240, 1024, 8, 32) -> (240, 1024, 256)
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)  # (BHNN @ BHN(C/H)) -> BHN(C/H) -> BNH(C/H) -> BNC
        x = self.proj(x)
        x = self.proj_drop(x)
        return x

class AxialCrossAttention2D(nn.Module):
    """
    在 (B*T, H, W, C) 上做 2D axial cross-attention
    Q 来自 x_q, K/V 来自 x_kv
    """
    def __init__(
            self, dim: int, num_heads: int,
            proj_drop=0.,
            attn_drop=0.,
            drop_path=0.,
            ):
        super().__init__()
        self.attn_h = nn.MultiheadAttention(dim, num_heads, dropout=attn_drop, batch_first=True)
        self.attn_w = nn.MultiheadAttention(dim, num_heads, dropout=attn_drop, batch_first=True)
        # batch_first=True,输入约定为(batch_size, seq_len, embed_dim),告诉 PyTorch：“我把 batch 维放在最前面了”。

    def forward(self, x_q, x_kv):
        """
        x_q, x_kv: (B*T, H, W, C)
        """
        BT, H, W, C = x_q.shape

        # ---------- H 轴 ----------
        # 每一列是一个 sequence，长度 H
        q_h = x_q.permute(0, 2, 1, 3).contiguous().reshape(BT * W, H, C)
        kv_h = x_kv.permute(0, 2, 1, 3).contiguous().reshape(BT * W, H, C)

        out_h, _ = self.attn_h(q_h, kv_h, kv_h)
        out_h = out_h.reshape(BT, W, H, C).permute(0, 2, 1, 3)

        # ---------- W 轴 ----------
        # 每一行是一个 sequence，长度 W
        q_w = x_q.contiguous().reshape(BT * H, W, C)
        kv_w = x_kv.contiguous().reshape(BT * H, W, C)

        out_w, _ = self.attn_w(q_w, kv_w, kv_w)
        out_w = out_w.reshape(BT, H, W, C)

        return (out_h + out_w).contiguous()


# 这里就是restore-DiT论文里面的MCA模块，用于计算光学数据和SAR之间的时间和空间注意力
class AxialCrossAttentionBlock(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_frames: int = 15,
        input_size: int = 128,
        proj_drop=0.,
        attn_drop=0.,
        drop_path=0.,
    ):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_size, elementwise_affine=False)
        self.norm_SAR = nn.LayerNorm(hidden_size, elementwise_affine=False)

        self.axial_cross_attn = AxialCrossAttention2D(
            dim=hidden_size,
            num_heads=num_heads
        )
        self.temporal_attn = Ori_CrossAttention(
            hidden_size,
            num_heads=num_heads,
            qkv_bias=True,
            attn_drop=attn_drop,
            proj_drop=proj_drop,
        )

        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 3 * hidden_size)
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.num_frames = num_frames
        self.grid_size = (input_size,input_size)

    def forward(self, x_opt, x_sar, c):
        """
        x_opt: (B*T, N, C)  optical (query)
        x_sar: (B*T, N, C)  SAR     (key/value)
        c    : (B, C)
        """
        shift, scale, gate = self.adaLN_modulation(c).chunk(3, dim=1)

        T = self.num_frames
        K, N, C = x_opt.shape
        B = K // T
        H, W = self.grid_size
        assert H * W == N

        # LN + AdaLN on optical only
        x_ln = modulate(self.norm(x_opt), shift, scale, T)
        x_sar = self.norm_SAR(x_sar)

        # reshape to 2D
        x_q = x_ln.reshape(K, H, W, C)
        x_kv = x_sar.reshape(K, H, W, C)

        # Axial cross-attention
        out_2d = self.drop_path(self.axial_cross_attn(x_q, x_kv))

        # back to token
        out = out_2d.contiguous().reshape(K, N, C)

        # (B*T, N, C) -> (B*N, T, C)
        out = rearrange(out, '(b t) n c -> (b n) t c', b=B, t=T, n=N)
        sar_t = rearrange(x_sar, '(b t) n c -> (b n) t c', b=B, t=T, n=N)

        # time cross-attention
        out = self.drop_path(self.temporal_attn(out, sar_t))

        # (B*N, T, C) -> (B*T, N, C)
        out = rearrange(out, '(b n) t c -> (b t) n c', b=B, t=T, n=N)

        # gate（保持 diffusion 语义）
        out = rearrange(out, '(b t) n c -> b (t n) c', b=B, t=T)
        out = gate.unsqueeze(1) * out
        out = rearrange(out, 'b (t n) c -> (b t) n c', b=B, t=T)

        return x_opt + out


# TemporalBlock 的作用就是：让同一空间位置的 patch across 时间序列互相看（建模时间序列变化趋势）
# B=16, T=15, N=1024, M=256,输入 x 形状： (B*T, N, C) = (240, 1024, 256)
class TemporalBlock(nn.Module):
    """
    A TemporalBlock with adaptive layer norm zero (adaLN-Zero) conditioning.
    """

    def __init__(self, hidden_size, num_heads, num_frames=16, **block_kwargs):
        super().__init__()
        # self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        # self.attn = Attention(hidden_size, num_heads=num_heads, qkv_bias=True, **block_kwargs)

        self.temporal_norm1 = nn.LayerNorm(hidden_size)
        self.temporal_attn = Attention(hidden_size, num_heads=num_heads, qkv_bias=True)

        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 3 * hidden_size, bias=True)
        )
        self.num_frames = num_frames

    def forward(self, x, c):
        shift_mta, scale_mta, gate_mta = self.adaLN_modulation(c).chunk(3, dim=1)
        T = self.num_frames
        K, N, M = x.shape
        B = K // T

        x_ln = modulate(self.temporal_norm1(x), shift_mta, scale_mta, self.num_frames)

        # temporal attention
        # 输入形状：(B*N, T, C) = (16384, 15, 256)
        x_ln = rearrange(x_ln, '(b t) n m -> (b n) t m', b=B, t=T, n=N, m=M)
        res_temporal = self.temporal_attn(x_ln)

        # (16384, 15, 256) → (16, 15360, 256),重新展开为 “每帧的 patch tokens 序列”
        res_temporal = rearrange(res_temporal, '(b n) t m -> b (t n) m', b=B, t=T, n=N, m=M)
        res_temporal = gate_mta.unsqueeze(1) * res_temporal
        # (16, 15360, 256) → (240, 1024, 256)
        res_temporal = rearrange(res_temporal, 'b (t n) m -> (b t) n m', b=B, t=T, n=N, m=M)
        # x = rearrange(x, '(b n) t m -> (b t) n m', b=B, t=T, n=N, m=M)
        x = x + res_temporal

        return x

class AxialSpatialBlock(nn.Module):
    """
    SpatialBlock 的 AxialAttention 版本：
    - 输入/输出：x (B*T, N, C)
    - 内部：把 N reshape 成 (H, W)，做 2D AxialAttention
    - 保留原 SpatialBlock 的 AdaLN-Zero 与 gate 逻辑
    """
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_frames: int = 15,
        input_size: int = 128, # (128, 128),  # (H, W) 对应 patch_size=1 的像素网格
        **block_kwargs

    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False)

        self.axial_attn = AxialAttention(
            dim=hidden_size,
            dim_index=-1,  # channel last
            heads=num_heads,
            num_dimensions=2,  # H, W 两个轴
            sum_axial_out=True
        )

        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 3 * hidden_size)
        )

        self.num_frames = num_frames
        self.grid_size = (input_size,input_size)  # (H, W)

    def forward(self, x, c):
        """
        x: (B*T, N, C)
        c: (B, C)
        """
        shift, scale, gate = self.adaLN_modulation(c).chunk(3, dim=1)

        T = self.num_frames
        K, N, C = x.shape
        B = K // T
        H, W = self.grid_size
        assert H * W == N

        # LN + AdaLN
        x_ln = modulate(self.norm1(x), shift, scale, self.num_frames)

        # (B*T, N, C) -> (B*T, H, W, C)
        x_2d = x_ln.reshape(K, H, W, C)

        # Axial Attention
        x_2d = self.axial_attn(x_2d)

        # back to token form
        x_attn = x_2d.reshape(K, N, C)

        # gate（保持 RESTORE-DiT 语义）
        x_attn = rearrange(x_attn, '(b t) n c -> b (t n) c', b=B, t=T)
        x_attn = gate.unsqueeze(1) * x_attn
        x_attn = rearrange(x_attn, 'b (t n) c -> (b t) n c', b=B, t=T)

        return x + x_attn

class ConditionTS_Block(nn.Module):
    """
    Conditioned Time-Space Transformer Block

    包含四个阶段（顺序非常重要）：
    1. AxialCrossAttentionBlock  : 条件（SAR）驱动的空间+时间 cross-attention
    2. TemporalBlock             : 时间维 self-attention（同一空间位置 across T）
    3. AxialSpatialBlock         : 空间维 self-attention（H/W 轴向）
    4. MLP + AdaLN-Zero          : token-wise 非线性建模

    输入输出统一为：
        x   : (B*T, N, C)
        c   : (B, C)   —— diffusion timestep embedding
        SAR : (B*T, N, C) —— 条件模态（key / value）
    """
    def __init__(
            self,
            hidden_size: int,
            num_heads: int,
            mlp_ratio: float = 4.0,
            num_frames: int = 15,
            if_cross_attention: bool = True,
            **block_kwargs,
    ):
        super().__init__()

        # ---- 1. Cross Axial + Temporal Attention (SAR conditioned) ----
        self.if_cross_attention = if_cross_attention
        if self.if_cross_attention:
            self.cross_block = AxialCrossAttentionBlock(
                hidden_size=hidden_size,
                num_heads=num_heads,
                num_frames=num_frames,
                **block_kwargs,
            )

        # ---- 2. Temporal Self-Attention ----
        self.temporal_block = TemporalBlock(
            hidden_size=hidden_size,
            num_heads=num_heads,
            num_frames=num_frames,
            **block_kwargs,
        )

        # ---- 3. Spatial Axial Self-Attention ----
        self.spatial_block = AxialSpatialBlock(
            hidden_size=hidden_size,
            num_heads=num_heads,
            num_frames=num_frames,
            **block_kwargs,
        )

        # ---- 4. Feed Forward Network (DiT style) ----
        self.norm = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)

        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        self.mlp = Mlp(
            in_features=hidden_size,
            hidden_features=mlp_hidden_dim,
            act_layer=lambda: nn.GELU(approximate="tanh"),
            drop=0.0,
        )

        # AdaLN-Zero modulation for MLP
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 3 * hidden_size, bias=True),
        )

        self.num_frames = num_frames

    def forward(self, x, c, SAR=None):
        """
        Args:
        x   : (B*T, N, C)  main tokens
        c   : (B, C)       conditioning (timestep embedding)
        SAR : (B*T, N, C) or None
              If None, cross-attention is skipped.

        Returns:
            x   : (B*T, N, C)
        """
        T = self.num_frames
        K, N, C = x.shape
        B = K // T

        # ------------------------------------------------------------
        # 1. Cross Axial + Temporal Attention (conditioned on SAR)
        # ------------------------------------------------------------
        if self.if_cross_attention and SAR is not None:
            # ⚠️ 注意：参数顺序必须是 (x_opt, x_sar, c)
            x = self.cross_block(x, SAR, c)

        # ------------------------------------------------------------
        # 2. Temporal Self-Attention
        # ------------------------------------------------------------
        x = self.temporal_block(x, c)

        # ------------------------------------------------------------
        # 3. Spatial Axial Self-Attention
        # ------------------------------------------------------------
        x = self.spatial_block(x, c)

        # ------------------------------------------------------------
        # 4. Feed Forward + AdaLN-Zero
        # ------------------------------------------------------------
        shift, scale, gate = self.adaLN_modulation(c).chunk(3, dim=1)

        # AdaLN on tokens
        x_mlp = modulate(self.norm(x), shift, scale, T)
        x_mlp = self.mlp(x_mlp)

        # gate（DiT / RESTORE-DiT 语义）
        x_mlp = rearrange(x_mlp, '(b t) n c -> b (t n) c', b=B, t=T)
        x_mlp = gate.unsqueeze(1) * x_mlp
        x_mlp = rearrange(x_mlp, 'b (t n) c -> (b t) n c', b=B, t=T)

        return x + x_mlp

# FinalLayer 的功能:
# 把 transformer token embedding（C 维）转回图像 patch（p×p×C_out），并通过 timestep embedding c 再做一次调节，使输出符合当前扩散步骤的期望。
class FinalLayer(nn.Module):
    def __init__(self, hidden_size, patch_size, out_channels, num_frames):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden_size, patch_size * patch_size * out_channels, bias=True)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 2 * hidden_size, bias=True)
        )
        self.num_frames = num_frames

    def forward(self, x, c):
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=1) # 从 c 生成 shift 和 scale
        #print("shift, scale",shift.size(), scale.size())
        # shift, scale torch.Size([2, 256]) torch.Size([2, 256])
        x = modulate(self.norm_final(x), shift, scale, self.num_frames)
        #print('x',x.shape) # torch.Size([8, 64, 256])
        x = self.linear(x) #线性层把 embedding 转为 patch 内容（p×p×out_channels）
        #print('x', x.shape) # torch.Size([8, 64, 160])
        # patch_size=4, out_channels=3 → 输出 2×2×3 = 12
        return x


class SDT(nn.Module):
    """
    Sequential Denoising Transformer.
    """

    def __init__(
            self,
            input_size=32,
            patch_size=2,
            in_channels=4,
            hidden_size=1152,
            depth=3,
            num_heads=16,
            mlp_ratio=4.0,
            class_dropout_prob=0.1,
            learn_sigma=False,
            num_frames=16,
            cond_in_channels=3,
            cross_attention=True,
    ):
        super().__init__()
        self.learn_sigma = learn_sigma
        self.in_channels = in_channels
        self.out_channels = in_channels * 2 if learn_sigma else in_channels
        self.patch_size = patch_size
        self.num_heads = num_heads
        self.cond_in_channels = cond_in_channels

        self.x_embedder = PatchEmbed(input_size, patch_size, in_channels, hidden_size, bias=True)
        self.cond_embedder = PatchEmbed(input_size, patch_size, cond_in_channels, hidden_size, bias=True)

        self.t_embedder = TimestepEmbedder(hidden_size)
        self.date_embedder = DateEmbedder(hidden_size, T=10000)

        num_patches = self.x_embedder.num_patches
        # Will use fixed sin-cos embedding:
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, hidden_size), requires_grad=False)

        self.num_frames = num_frames
        self.time_embed = nn.Parameter(torch.zeros(1, num_frames, hidden_size), requires_grad=False)
        self.time_drop = nn.Dropout(p=0)
        self.cross_attention = cross_attention

        # ---- token grid size: (H/patch_size, W/patch_size) ----
        token_grid_size = input_size // patch_size
        assert input_size % patch_size == 0, f"input_size={input_size} must be divisible by patch_size={patch_size}"

        self.blocks = nn.ModuleList(
            ConditionTS_Block(hidden_size, num_heads, mlp_ratio=mlp_ratio,
                              num_frames=self.num_frames,
                              if_cross_attention=self.cross_attention,
                              input_size=token_grid_size,
                              # ✅ 注意：如果patch_size=1，那就是原图尺寸；如果patch_size>1，那就是patchy后的尺寸
                              )
            for _ in range(depth)
        )

        self.final_layer = FinalLayer(hidden_size, patch_size, self.out_channels, self.num_frames)
        self.initialize_weights()

    def initialize_weights(self):
        # Initialize transformer layers:
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

        self.apply(_basic_init)

        # Initialize (and freeze) pos_embed by sin-cos embedding:
        pos_embed = get_2d_sincos_pos_embed(self.pos_embed.shape[-1], int(self.x_embedder.num_patches ** 0.5))
        self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))

        grid_num_frames = np.arange(self.num_frames, dtype=np.float32)
        time_embed = get_1d_sincos_pos_embed_from_grid(self.pos_embed.shape[-1], grid_num_frames)
        self.time_embed.data.copy_(torch.from_numpy(time_embed).float().unsqueeze(0))

        # Initialize patch_embed like nn.Linear (instead of nn.Conv2d):
        w = self.x_embedder.proj.weight.data
        nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
        nn.init.constant_(self.x_embedder.proj.bias, 0)

        # Initialize cond patch_embed like nn.Linear
        w = self.cond_embedder.proj.weight.data
        nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
        nn.init.constant_(self.cond_embedder.proj.bias, 0)

        # Initialize timestep embedding MLP:
        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)

        # cross_block, temporal_block, spatial_block

        # Zero-out adaLN modulation layers in SDT blocks:
        for TSblock in self.blocks:
            if self.cross_attention:
                nn.init.constant_(TSblock.cross_block.adaLN_modulation[-1].weight, 0)
                nn.init.constant_(TSblock.cross_block.adaLN_modulation[-1].bias, 0)

            nn.init.constant_(TSblock.temporal_block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(TSblock.temporal_block.adaLN_modulation[-1].bias, 0)

            nn.init.constant_(TSblock.spatial_block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(TSblock.spatial_block.adaLN_modulation[-1].bias, 0)

            nn.init.constant_(TSblock.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(TSblock.adaLN_modulation[-1].bias, 0)

        # Zero-out output layers:
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.final_layer.linear.weight, 0)
        nn.init.constant_(self.final_layer.linear.bias, 0)

    def unpatchify(self, x):
        """
        x: (B*T, num_patches, patch_size^2*out_channels)
        imgs: (N, H, W, C)
        """
        c = self.out_channels
        p = self.x_embedder.patch_size[0]
        h = w = int(x.shape[1] ** 0.5)
        assert h * w == x.shape[1]
        #print('x.shape',x.shape)
        # optical   : torch.Size([2, 15, 10, 32, 32])
        # x.shape torch.Size([30, 1024, 10])
        x = x.reshape(shape=(x.shape[0], h, w, p, p, c))
        x = torch.einsum('nhwpqc->nchpwq', x)
        imgs = x.reshape(shape=(x.shape[0], c, h * p, h * p)) # imgs.shape torch.Size([30, 10, 32, 32])
        #print('imgs.shape', imgs.shape)
        return imgs

    def forward(self, x, t, date=None, cond=None, semantics=None):
        """
        Forward pass of SDT.
        x: (B, T, C, H, W) tensor of spatial inputs (images or latent representations of images)
        t: (B,) tensor of diffusion timesteps
        date: (B, T) tensor of dates
        cond: same with x, conditional inputs such as SAR images
        """

        B, T, C, H, W = x.shape
        # 强制检查：如果输入进来就不是 15，说明问题在 Trainer 或 Dataset
        if T != self.num_frames:
            print(f"!!! CRITICAL ERROR: Input T is {T}, but expected {self.num_frames},,,")
            print(f"x.shape ERROR: {B, T, C, H, W}")

        # Ensure runtime H/W matches model input_size
        assert H == W == self.x_embedder.img_size[0], \
            f"Runtime H,W={H},{W} but model input_size={self.x_embedder.img_size[0]}"
        assert H % self.patch_size == 0 and W % self.patch_size == 0, \
            f"H,W must be divisible by patch_size={self.patch_size}"

        B, T, C, H, W = x.shape  # RESTORE-DiT 要求输入必须是五维的 (B, T, C, H, W)
        # N = int(H * W / self.patch_size ** 2)
        x = x.contiguous().view(-1, C, H, W) # .contiguous() 是确保 “维度重塑不破坏数据顺序” 的关键一步～
        # 因为 patch embed 只能接受 4D 张量。
        # (B, T, C, H, W) → (B*T, C, H, W),例如：(16, 15, 4, 32, 32) → (240, 4, 32, 32)

        x = self.x_embedder(x) + self.pos_embed  # ((B T), N, M), where N = H * W / patch_size ** 2

        # timestep embedding
        t = t.to(x.device)  # ?
        t = self.t_embedder(t)  # (B, M)
        c = t  #噪声强度控制器

        # date embedding:
        if date is not None: # 如果给了真实日期序列
            date = self.date_embedder(date) # (B,T,M)
            date = rearrange(date, 'b t m -> (b t) 1 m', b=B, t=T) # (B*T,1,M)
            x = x + date
        else:
            # if dates are not provided
            x = rearrange(x, '(b t) n m -> (b n) t m', b=B, t=T)
            x = x + self.time_embed

            x = self.time_drop(x)
            x = rearrange(x, '(b n) t m -> (b t) n m', b=B, t=T)


        # 在这里添加SAR embedding
        if cond is not None:
            cond = cond.contiguous().view(-1, self.cond_in_channels, H, W)
            cond = self.cond_embedder(cond) + self.pos_embed  # ((B T), N, M), where N = H * W / patch_size ** 2

            if date is not None:
                cond = cond + date
            else:
                cond = rearrange(cond, '(b t) n m -> (b n) t m', b=B, t=T)
                cond = cond + self.time_embed
                cond = self.time_drop(cond)
                cond = rearrange(cond, '(b n) t m -> (b t) n m', b=B, t=T)

        if not hasattr(self, "_hbk_x0_printed"):  # HBK修改
            print("输入去噪网络前的数据形状—— 光学:", tuple(x.shape), "|| SAR:",
                  (tuple(cond.shape) if cond is not None else None))  # HBK修改
            self._hbk_x0_printed = True  # HBK修改

        # 多层 ConditionTS_Block 处理（核心）
        # 如果 depth=3，则执行：Block1 → Block2 → Block3
        for block in self.blocks:
            x = block(x, c, cond)

        # FinalLayer：token → patch，输出：(B*T, N, patch_size² * out_channels)
        x = self.final_layer(x, c)  # (N, T, patch_size ** 2 * out_channels)

        # unpatchify：拼成完整图像
        x = self.unpatchify(x)  # (N, out_channels, H, W)
        x = x.view(B, T, x.shape[-3], x.shape[-2], x.shape[-1])
        return x

    
#'''
if __name__ == "__main__":
    torch.manual_seed(0)

    # -----------------------------
    # Dummy sizes (与你前面一致)
    # -----------------------------
    B = 2
    T = 15
    C_opt = 10
    C_sar = 2
    H = W = 32

    # -----------------------------
    # Dummy inputs
    # -----------------------------
    x = torch.randn(B, T, C_opt, H, W)          # optical
    cond = torch.randn(B, T, C_sar, H, W)       # SAR
    t = torch.randint(0, 1000, (B,))            # diffusion timestep
    date = torch.randint(1, 365, (B, T))        # date per frame

    print("optical   :", x.shape)
    print("SAR       :", cond.shape)
    print("t         :", t.shape)
    print("date      :", date.shape)

    # -----------------------------
    # Build model
    # -----------------------------
    model = SDT(
        input_size=32,
        patch_size=1,
        in_channels=C_opt,
        hidden_size=64,
        depth=1,
        num_heads=4,
        num_frames=T,
        cond_in_channels=C_sar,
        cross_attention=True,
    )

    model.eval()
    with torch.no_grad():
        out = model(
            x=x,
            t=t,
            date=date,
            cond=cond
        )

    print("\n===== Forward PASS SUCCESSFUL =====")
    print("Output shape:", out.shape)  # 期望 (B, T, C_opt, H, W) or (B,T,out_channels,H,W)
#'''


'''
if __name__ == "__main__":
    torch.manual_seed(0)

    # -------------------------------
    # 假设条件
    # -------------------------------
    B = 2  # batch
    T = 15  # 时间帧数
    C = 64  # embedding 维度
    N = 28 * 28 # 空间分辨率（patch_size = 1）

    # -------------------------------
    # 构造假数据
    # -------------------------------
    x = torch.randn(B * T, N, C)  # (B*T, N, C)
    c = torch.randn(B, C)  # (B, C)
    SAR = x.clone()


    print("Input x shape:", x.shape)
    print("Condition c shape:", c.shape)

    # -------------------------------
    # 实例化 AxialSpatialBlock
    # -------------------------------
    block = ConditionTS_Block(
        hidden_size=C,
        num_heads=4,
        num_frames=T,
        input_size=28,
    )

    # -------------------------------
    # forward
    # -------------------------------
    y = block(x, c, SAR)  # with SAR
    #y = block(x, c, None)  # without SAR

    print("Output y shape:", y.shape)

    # 简单一致性检查
    assert y.shape == x.shape
    print("✔ AxialSpatialBlock forward pass OK")
'''
