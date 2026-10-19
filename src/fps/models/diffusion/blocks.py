"""U-Net denoiser conditioned on a character class and a part-set style vector.

Based on: https://arxiv.org/pdf/2408.07259
"""

import math
from collections.abc import Sequence
from typing import Optional, cast

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


def unsqueeze_to(tensor: torch.Tensor, target_ndim: int) -> torch.Tensor:
    """Append trailing singleton dimensions until a tensor has a given rank.

    Args:
        tensor: Tensor of rank at most ``target_ndim``.
        target_ndim: Rank of the result.

    Returns:
        A view of ``tensor`` with ``target_ndim`` dimensions.
    """
    assert tensor.ndim <= target_ndim
    while tensor.ndim < target_ndim:
        tensor = tensor.unsqueeze(-1)
    return tensor


def unsqueeze_as(tensor: torch.Tensor, target_tensor: torch.Tensor) -> torch.Tensor:
    """Append trailing singleton dimensions to match another tensor's rank.

    Args:
        tensor: Tensor of rank at most that of ``target_tensor``.
        target_tensor: Tensor whose rank to match.

    Returns:
        A view of ``tensor`` broadcastable against ``target_tensor``.
    """
    return unsqueeze_to(tensor, target_tensor.ndim)


class PositionalEmbedding(nn.Module):
    """Fixed sinusoidal embedding of discrete timesteps."""

    embedding: torch.Tensor

    def __init__(self, dim: int, max_length: int = 10000) -> None:
        """
        Args:
            dim: Embedding width.
            max_length: Number of timesteps the table covers.
        """
        super().__init__()
        self.register_buffer("embedding", self.make_embedding(dim, max_length))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B,) integer timesteps.

        Returns:
            (B, dim) embeddings.
        """
        return self.embedding[x]

    @staticmethod
    def make_embedding(dim: int, max_length: int = 10000) -> torch.Tensor:
        """Build the sinusoidal table.

        Args:
            dim: Embedding width.
            max_length: Number of rows.

        Returns:
            (max_length, dim) table.
        """
        embedding = torch.zeros(max_length, dim)
        position = torch.arange(0, max_length).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, dim, 2) * (-math.log(max_length / 2 / math.pi) / dim)
        )
        embedding[:, 0::2] = torch.sin(position * div_term)
        embedding[:, 1::2] = torch.cos(position * div_term)
        return embedding


class BasicBlock(nn.Module):
    """Two 3x3 convs with a residual connection, shifted by a time embedding.

        BasicBlock(x) = ReLU( x + Conv3x3( ReLU( Conv3x3(x) + MLP(t) ) ) )

    [He et al. CVPR 2016]
    """

    def __init__(self, in_c: int, out_c: int, time_c: int) -> None:
        """
        Args:
            in_c: Input channels.
            out_c: Output channels.
            time_c: Width of the time embedding.
        """
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_c, out_c, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(out_c)
        self.conv2 = nn.Conv2d(
            out_c, out_c, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_c)
        self.mlp_time = nn.Sequential(
            nn.Linear(time_c, time_c),
            nn.ReLU(),
            nn.Linear(time_c, out_c),
        )
        self.shortcut: nn.Module
        if in_c == out_c:
            self.shortcut = nn.Identity()
        else:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_c, out_c, kernel_size=1, stride=1, bias=False),
                nn.BatchNorm2d(out_c),
            )

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, in_c, H, W) feature map.
            t: (B, time_c) time embedding.

        Returns:
            (B, out_c, H, W) feature map.
        """
        out = self.conv1(x)
        out = self.bn1(out)
        out = F.relu(out + unsqueeze_as(self.mlp_time(t), x))
        out = self.conv2(out)
        out = self.bn2(out)
        return F.relu(out + self.shortcut(x))


class SelfAttention2d(nn.Module):
    """Multi-head self-attention over the spatial positions of a feature map.

    Only the attention component of a transformer block, without the FFN.
    """

    def __init__(self, dim: int, num_heads: int = 8, dropout_prob: float = 0.1) -> None:
        """
        Args:
            dim: Channels of the feature map; must be divisible by ``num_heads``.
            num_heads: Number of attention heads.
            dropout_prob: Dropout applied to the attention weights.
        """
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.q_conv = nn.Conv2d(dim, dim, 1, bias=True)
        self.k_conv = nn.Conv2d(dim, dim, 1, bias=True)
        self.v_conv = nn.Conv2d(dim, dim, 1, bias=True)
        self.o_conv = nn.Conv2d(dim, dim, 1, bias=True)
        self.dropout = nn.Dropout(dropout_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, dim, H, W) feature map.

        Returns:
            (B, dim, H, W) feature map with the attention output added.
        """
        q = self.q_conv(x)
        k = self.k_conv(x)
        v = self.v_conv(x)
        q = rearrange(q, "b (g c) h w -> (b g) c (h w)", g=self.num_heads)
        k = rearrange(k, "b (g c) h w -> (b g) c (h w)", g=self.num_heads)
        v = rearrange(v, "b (g c) h w -> (b g) c (h w)", g=self.num_heads)
        a = torch.einsum("b c s, b c t -> b s t", q, k) / (
            (self.dim // self.num_heads) ** 0.5
        )
        a = self.dropout(torch.softmax(a, dim=-1))
        o = torch.einsum("b s t, b c t -> b c s", a, v)
        o = rearrange(
            o, "(b g) c (h w) -> b (g c) h w", g=self.num_heads, w=x.shape[-1]
        )
        return cast(torch.Tensor, x + self.o_conv(o))


class ScaledDotProductAttention(nn.Module):
    """Scaled dot-product attention with dropout on the weights."""

    def __init__(self, dropout_p: float = 0.0) -> None:
        """
        Args:
            dropout_p: Dropout applied to the attention weights.
        """
        super().__init__()
        self.dropout = nn.Dropout(dropout_p)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        is_causal: bool = False,
    ) -> torch.Tensor:
        """
        Args:
            q: (N, ..., L, E) queries.
            k: (N, ..., S, E) keys.
            v: (N, ..., S, Ev) values.
            attn_mask: (N, ..., L, S) boolean keep-mask or additive float mask.
            is_causal: Apply a lower-triangular mask instead of ``attn_mask``.

        Returns:
            (N, ..., L, Ev) attention output.
        """
        assert q.size(-1) == k.size(-1), "q and k must share the embedding dimension"
        assert k.size(-2) == v.size(-2), "k and v must share the sequence length"

        L = q.size(-2)
        S = k.size(-2)
        if is_causal:
            attn_mask = torch.ones(L, S, dtype=torch.bool).tril(diagonal=0)
        scores = q @ k.transpose(-2, -1) / math.sqrt(q.size(-1))
        if attn_mask is not None:
            if attn_mask.dtype == torch.bool:
                attn_mask = attn_mask.masked_fill(~attn_mask, -float("inf"))
            scores = scores + attn_mask
        attn_weight = self.dropout(torch.softmax(scores, dim=-1))
        return cast(torch.Tensor, attn_weight @ v)


class CrossAttention2dCond(nn.Module):
    """Cross attention from 2D image features (query) to a conditioning sequence.

    query: x    (B, C_img, H, W)
    key/value: cond (B, L, D_cond)
    """

    def __init__(
        self,
        dim_image: int,
        dim_text: int,
        dim: int,
        num_heads: int = 8,
        dropout_prob: float = 0.1,
    ) -> None:
        """
        Args:
            dim_image: Input channel size of the image feature map.
            dim_text: Feature dimension of the conditioning sequence.
            dim: Inner projection dimension (must be divisible by num_heads).
            num_heads: Number of attention heads.
            dropout_prob: Dropout probability applied to attention weights.
        """
        super().__init__()
        self.dim_image = dim_image
        self.dim_text = dim_text
        self.dim = dim
        self.num_heads = num_heads
        self.q_proj = nn.Conv2d(dim_image, dim, 1, bias=True)
        self.k_proj = nn.Linear(dim_text, dim, bias=True)
        self.v_proj = nn.Linear(dim_text, dim, bias=True)
        self.o_conv = nn.Conv2d(dim, dim, 1, bias=True)
        self.scaled_dot_product_attention = ScaledDotProductAttention(dropout_prob)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C_img, H, W)
            cond: (B, L, D_cond)

        Returns:
            (B, C_img, H, W)
        """
        q = self.q_proj(x)
        k = self.k_proj(cond)
        v = self.v_proj(cond)
        q = rearrange(q, "b (g c) h w -> (b g) (h w) c", g=self.num_heads)
        k = rearrange(k, "b l (g c) -> (b g) l c", g=self.num_heads)
        v = rearrange(v, "b l (g c) -> (b g) l c", g=self.num_heads)
        o = self.scaled_dot_product_attention(q, k, v, attn_mask=None)
        o = rearrange(
            o, "(b g) (h w) c -> b (g c) h w", g=self.num_heads, w=x.shape[-1]
        )
        return cast(torch.Tensor, x + self.o_conv(o))


class CrossAttentionCharacter(CrossAttention2dCond):
    """CrossAttention2dCond conditioned on character embeddings."""


class CrossAttentionPart(CrossAttention2dCond):
    """CrossAttention2dCond conditioned on part (style) embeddings."""


class UNet(nn.Module):
    """U-Net denoiser closely following the one by Phil Wang (lucidrains).

    Every resolution level attends to the part-set style vector and to the
    character embedding through separate cross-attention layers.
    """

    def __init__(
        self,
        in_dim: int,
        embed_dim: int,
        dim_scales: list[int],
        num_characters: int,
        characters_embed_dim: int,
        part_dim: int,
        dropout_prob: float = 0.0,
    ) -> None:
        """
        Args:
            in_dim: Image channels.
            embed_dim: Channels after the stem, and width of the time embedding.
            dim_scales: Channel multiplier of each resolution level.
            num_characters: Number of character classes.
            characters_embed_dim: Width of the character embedding.
            part_dim: Width of the style vector from the part encoder.
            dropout_prob: Dropout on the attention weights.
        """
        super().__init__()

        self.init_embed = nn.Conv2d(in_dim, embed_dim, 1)
        self.time_embed = PositionalEmbedding(embed_dim)
        self.character_embed = nn.Embedding(num_characters, characters_embed_dim)

        self.down_blocks = nn.ModuleList()
        self.up_blocks = nn.ModuleList()

        # Example:
        #   in_dim=1, embed_dim=32, dim_scales=(1, 2, 4, 8)
        #   => all_dims=(32, 32, 64, 128, 256)
        all_dims = (embed_dim, *[embed_dim * s for s in dim_scales])

        # Down blocks
        for idx, (in_c, out_c) in enumerate(zip(all_dims[:-1], all_dims[1:])):
            is_last = idx == len(all_dims) - 2
            self.down_blocks.extend(
                nn.ModuleList(
                    [
                        BasicBlock(in_c, in_c, embed_dim),
                        CrossAttentionPart(
                            dim_image=in_c,
                            dim_text=part_dim,
                            dim=in_c,
                            dropout_prob=dropout_prob,
                        ),
                        BasicBlock(in_c, in_c, embed_dim),
                        CrossAttentionCharacter(
                            dim_image=in_c,
                            dim_text=characters_embed_dim,
                            dim=in_c,
                            dropout_prob=dropout_prob,
                        ),
                        nn.Conv2d(in_c, out_c, 3, 2, 1)
                        if not is_last
                        else nn.Conv2d(in_c, out_c, 1),
                    ]
                )
            )

        # Mid blocks
        self.mid_blocks = nn.ModuleList(
            [
                BasicBlock(all_dims[-1], all_dims[-1], embed_dim),
                CrossAttentionPart(
                    dim_image=all_dims[-1],
                    dim_text=part_dim,
                    dim=all_dims[-1],
                    dropout_prob=dropout_prob,
                ),
                SelfAttention2d(all_dims[-1], dropout_prob=dropout_prob),
                CrossAttentionCharacter(
                    dim_image=all_dims[-1],
                    dim_text=characters_embed_dim,
                    dim=all_dims[-1],
                    dropout_prob=dropout_prob,
                ),
                BasicBlock(all_dims[-1], all_dims[-1], embed_dim),
            ]
        )

        # Up blocks
        for idx, (in_c, out_c, skip_c) in enumerate(
            zip(all_dims[::-1][:-1], all_dims[::-1][1:], all_dims[:-1][::-1])
        ):
            is_last = idx == len(all_dims) - 2
            self.up_blocks.extend(
                nn.ModuleList(
                    [
                        BasicBlock(in_c + skip_c, in_c, embed_dim),
                        CrossAttentionPart(
                            dim_image=in_c,
                            dim_text=part_dim,
                            dim=in_c,
                            dropout_prob=dropout_prob,
                        ),
                        BasicBlock(in_c + skip_c, in_c, embed_dim),
                        CrossAttentionCharacter(
                            dim_image=in_c,
                            dim_text=characters_embed_dim,
                            dim=in_c,
                            dropout_prob=dropout_prob,
                        ),
                        nn.ConvTranspose2d(in_c, out_c, 2, 2)
                        if not is_last
                        else nn.Conv2d(in_c, out_c, 1),
                    ]
                )
            )

        self.out_blocks = nn.ModuleList(
            [
                BasicBlock(embed_dim, embed_dim, embed_dim),
                nn.Conv2d(embed_dim, in_dim, 1, bias=True),
            ]
        )

    def _run_block(
        self,
        block: nn.Module,
        x: torch.Tensor,
        t: torch.Tensor,
        c: torch.Tensor,
        p: torch.Tensor,
    ) -> torch.Tensor:
        """Call one block with the conditioning input its type expects.

        Args:
            block: Any block of the network.
            x: Current feature map.
            t: Time embedding.
            c: Character embedding sequence.
            p: Style vector sequence.

        Returns:
            The block's output.
        """
        if isinstance(block, BasicBlock):
            return cast(torch.Tensor, block(x, t))
        if isinstance(block, CrossAttentionCharacter):
            return cast(torch.Tensor, block(x, c))
        if isinstance(block, CrossAttentionPart):
            return cast(torch.Tensor, block(x, p))
        return cast(torch.Tensor, block(x))

    def forward(
        self, x: torch.Tensor, t: torch.Tensor, label: Sequence[torch.Tensor]
    ) -> torch.Tensor:
        """Predict the denoising target.

        Args:
            x: (B, in_dim, H, W) noisy image.
            t: (B,) integer timesteps.
            label: ``(character, part)`` where ``character`` is (B,) class indices
                and ``part`` is the (B, part_dim) style vector.

        Returns:
            (B, in_dim, H, W) prediction.
        """
        character, part = label
        x = self.init_embed(x)
        t = self.time_embed(t)

        c = self.character_embed(character)[:, None]  # (B, 1, dim)
        p = part[:, None]  # (B, 1, dim)

        skip_conns = []
        residual = x.clone()

        for block in self.down_blocks:
            x = self._run_block(block, x, t, c, p)
            if isinstance(block, BasicBlock):
                skip_conns.append(x)

        for block in self.mid_blocks:
            x = self._run_block(block, x, t, c, p)

        for block in self.up_blocks:
            if isinstance(block, BasicBlock):
                x = torch.cat((x, skip_conns.pop()), dim=1)
            x = self._run_block(block, x, t, c, p)

        x = x + residual
        for block in self.out_blocks:
            x = self._run_block(block, x, t, c, p)
        return x
