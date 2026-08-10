"""DeepSets-based font style encoder for few-part-shot font generation.

Implements the permutation-invariant set encoder from:
    Zaheer et al., "Deep Sets", NeurIPS 2017 (https://arxiv.org/abs/1703.06114)

Architecture:
    Phi (element-wise encoder) : CNN backbone + AdaptiveAvgPool + MLP head
    Rho (aggregator)           : sum pooling + L2 normalization
    Encoder                    : Phi -> optional masking -> Rho
"""

from typing import List, Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


def make_layers(cfg: List[Union[str, int]], in_channels: int) -> nn.Sequential:
    """Build a sequential conv stack from a VGG-style config list.

    Config symbols: integer = out_channels (3x3 Conv+ReLU), "M" = MaxPool2d,
    "C" = 1x1 Conv+ReLU, "L" = LocalResponseNorm.

    Args:
        cfg (List[Union[str, int]]): Layer config list.
        in_channels (int): Number of input channels.
    Returns:
        nn.Sequential: Stacked layers.
    """
    layers = []

    for v in cfg:
        if v == "M":
            layers += [nn.MaxPool2d(kernel_size=2, stride=2)]
        elif v == "C":
            conv2d = nn.Conv2d(in_channels, in_channels, kernel_size=1)
            layers += [conv2d, nn.ReLU()]
        elif v == "L":
            layers += [nn.LocalResponseNorm(5, k=2)]
        else:
            conv2d = nn.Conv2d(in_channels, v, kernel_size=3, padding=1)
            layers += [conv2d, nn.ReLU()]
            in_channels = v

    return nn.Sequential(*layers)


class Phi(nn.Module):
    """Element-wise encoder (φ) in DeepSets.

    Encodes each patch independently via CNN -> AdaptiveAvgPool -> MLP.
    The same weights are shared across all patches in a set.
    """

    def __init__(
        self,
        in_channels: int,
        layers_list: List[Union[str, int]],
        hidden_dim: int = 512,
        out_dim: int = 256,
        ada_pool_size: int = 7,
        dropout: float = 0.0,
        init_weights: bool = True,
        **_
    ) -> None:
        """
        Args:
            in_channels (int): Number of input channels per patch.
            layers_list (List[Union[str, int]]): VGG-style conv config.
            hidden_dim (int): Hidden dimension of the MLP head.
            out_dim (int): Output embedding dimension.
            ada_pool_size (int): Spatial size after adaptive average pooling.
            dropout (float): Dropout rate in the MLP head.
            init_weights (bool): Whether to apply weight initialization.
        """
        super().__init__()

        self.in_channels = in_channels
        self.layers_list = layers_list
        self.hidden_dim = hidden_dim
        self.out_dim = out_dim
        self.ada_pool_size = ada_pool_size
        self.dropout = dropout

        self.conv = make_layers(self.layers_list, self.in_channels)

        for i in self.layers_list[::-1]:
            if isinstance(i, int):
                last_channel_conv = i
                break

        self.pool = nn.AdaptiveAvgPool2d((self.ada_pool_size, self.ada_pool_size))

        self.head = nn.Sequential(
            nn.Linear(last_channel_conv * (self.ada_pool_size**2), self.hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(self.hidden_dim, self.out_dim),
        )

        if init_weights:
            self._init_weight()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x (torch.Tensor): [B, N, C, W, H]
        Returns:
            torch.Tensor: [B, N, D]
        """
        B, N, C, W, H = x.shape
        # reshape, not view: callers routinely pass a slice such as parts[:, :n] when
        # varying the part-set size, and such a tensor is not contiguous.
        x = x.reshape(B * N, C, W, H)  # -> [B*N, C, W, H]
        x = self.conv(x)               # -> [B*N, C', h, w]
        x = self.pool(x)               # -> [B*N, C', ada, ada]
        x = torch.flatten(x, 1)        # -> [B*N, C'*ada^2]
        x = self.head(x)               # -> [B*N, D]
        x = x.view(B, N, -1)           # -> [B, N, D]
        return x

    def _init_weight(self) -> None:
        """Initialize weights: Kaiming normal for Conv2d, normal for Linear."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)


class Rho(nn.Module):
    """Permutation-invariant aggregator (ρ) in DeepSets.

    Reduces a set of per-patch embeddings to a single style vector
    via sum pooling followed by L2 normalization.
    """

    def __init__(self, **kwargs) -> None:
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x (torch.Tensor): [B, N, D]
        Returns:
            torch.Tensor: [B, D]
        """
        x = x.sum(dim=1)                 # -> [B, D]
        x = F.normalize(x, p=2, dim=-1)  # -> [B, D]
        return x


class Encoder(nn.Module):
    """DeepSets encoder that maps a set of font patches to a style vector.

    Supports variable-size patch sets at inference via the mask argument.
    """

    def __init__(
        self,
        in_channels: int,
        layers_list: List[Union[str, int]],
        out_dim: int = 256,
        phi_hidden_dim: int = 512,
        phi_ada_pool_size: int = 7,
        dropout: float = 0.0,
        **_
    ) -> None:
        """
        Args:
            in_channels (int): Number of input channels per patch.
            layers_list (List[Union[str, int]]): VGG-style conv config for Phi.
            out_dim (int): Output style embedding dimension.
            phi_hidden_dim (int): Hidden dimension of Phi's MLP head.
            phi_ada_pool_size (int): Adaptive pool size in Phi.
            dropout (float): Dropout rate in Phi's MLP head.
        """
        super().__init__()

        self.in_channels = in_channels
        self.layers_list = layers_list
        self.out_dim = out_dim
        self.phi_hidden_dim = phi_hidden_dim
        self.phi_ada_pool_size = phi_ada_pool_size
        self.dropout = dropout

        self.phi = Phi(
            in_channels=self.in_channels,
            layers_list=self.layers_list,
            hidden_dim=self.phi_hidden_dim,
            out_dim=self.out_dim,
            ada_pool_size=self.phi_ada_pool_size,
            dropout=self.dropout,
        )
        self.rho = Rho()

    def forward(
        self, x: torch.Tensor, mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Args:
            x (torch.Tensor): [B, N, C, W, H]
            mask (Optional[torch.Tensor]): [B, N] boolean mask; True = invalid patch.
        Returns:
            torch.Tensor: [B, D]
        """
        x = self.phi(x)  # -> [B, N, D]

        if mask is not None:
            # detach prevents gradients from flowing through masked (zero-padded) positions
            x[mask] = x[mask].detach() * 0

        x = self.rho(x)  # -> [B, D]

        return x


def get_random_mask(x: torch.Tensor, min_patches: int = 1) -> torch.Tensor:
    """Generate a random mask for each sample in the batch.

    Args:
        x (torch.Tensor): [B, N, D]
        min_patches (int): Minimum number of valid (unmasked) patches per sample.
    Returns:
        torch.Tensor: [B, N] boolean mask; True = invalid patch.
    """
    B, N = x.shape[0], x.shape[1]
    mask = torch.zeros((B, N), dtype=torch.bool)
    for i in range(B):
        n = torch.randint(min_patches, N + 1, (1,))
        mask[i, n.item() :] = True
    return mask


def get_mask(x: torch.Tensor, n: int) -> torch.Tensor:
    """Generate a fixed mask that marks patches from index n onward as invalid.

    Args:
        x (torch.Tensor): [B, N, D]
        n (int): Number of valid (unmasked) patches.
    Returns:
        torch.Tensor: [B, N] boolean mask; True = invalid patch.
    """
    B, N = x.shape[0], x.shape[1]
    mask = torch.zeros((B, N), dtype=torch.bool)
    mask[:, n:] = True
    return mask
