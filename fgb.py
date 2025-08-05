import torch
import torch.nn as nn
from functools import partial
from timm.models.layers import Mlp

class FourierFilterGate(nn.Module):
    """
    Fourier Filter Gate (FFG) module.
    Operates in the frequency domain to selectively enhance or suppress 
    specific frequency components of the input tensor.
    """
    def __init__(self, dim: int, height: int, width: int):
        """
        Args:
            dim (int): Number of channels in the input.
            height (int): Input spatial height.
            width (int): Input spatial width.
        """
        super().__init__()
        freq_w = width // 2 + 1  # rfft2 halves the frequency dimension
        self.freq_gate_param = nn.Parameter(
            torch.randn(1, dim, height, freq_w)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of the Fourier Filter Gate.

        Args:
            x (torch.Tensor): Input tensor of shape [B, H, W, C].

        Returns:
            torch.Tensor: Output tensor of shape [B, H, W, C].
        """
        B, H, W, C = x.shape

        # Move channels to front: [B, C, H, W]
        x_ch_first = x.permute(0, 3, 1, 2)

        # 2D Fourier Transform
        x_fft = torch.fft.rfft2(x_ch_first, norm="ortho")

        # Apply frequency gating with Sigmoid activation
        gate = torch.sigmoid(self.freq_gate_param)
        gated_fft = x_fft * gate

        # Inverse Fourier Transform back to spatial domain
        x_filtered = torch.fft.irfft2(gated_fft, s=(H, W), norm="ortho")

        # Move channels back to the end: [B, H, W, C]
        output = x_filtered.permute(0, 2, 3, 1)

        return output


class FourierGateBlock(nn.Module):
    """
    Fourier Gate Block.
    Combines a Fourier Filter Gate with normalization and MLP layers 
    in a residual-style architecture.
    """
    def __init__(
        self,
        dim: int,
        height: int,
        width: int,
        mlp_ratio: float = 4.0,
        drop: float = 0.0,
        act_layer=nn.GELU,
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
    ):
        """
        Args:
            dim (int): Number of channels in the input.
            height (int): Input spatial height.
            width (int): Input spatial width.
            mlp_ratio (float): Expansion ratio for hidden MLP dimension.
            drop (float): Dropout rate.
            act_layer: Activation function (default: GELU).
            norm_layer: Normalization layer (default: LayerNorm).
        """
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.fourier_gate = FourierFilterGate(dim, height, width)
        self.norm2 = norm_layer(dim)
        self.mlp = Mlp(
            in_features=dim,
            hidden_features=int(dim * mlp_ratio),
            act_layer=act_layer,
            drop=drop,
        )
        self.drop_path = nn.Identity()  # Replace with DropPath if desired

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of the Fourier Gate Block.

        Args:
            x (torch.Tensor): Input tensor of shape [B, H, W, C].

        Returns:
            torch.Tensor: Output tensor of shape [B, H, W, C].
        """
        # First residual connection with Fourier Filter Gate
        gated_x = self.fourier_gate(self.norm1(x))
        x = x + self.drop_path(gated_x)

        # Second residual connection with MLP
        x = x + self.drop_path(self.mlp(self.norm2(x)))

        return x
