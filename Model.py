import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List

# =============== Lightweight SSM Block (Efficient Global Context) ===============
class SSBlock(nn.Module):
    def __init__(self, dim: int, d_state: int = 8, d_conv: int = 3, expand: int = 1):
        super().__init__()
        self.dim = dim
        self.d_inner = dim * expand
        
        # Lightweight projection
        self.in_proj = nn.Conv2d(dim, self.d_inner * 2, 1, bias=False)
        self.conv = nn.Conv2d(
            self.d_inner, self.d_inner, d_conv, padding=d_conv//2, 
            groups=self.d_inner, bias=False
        )
        self.act = nn.SiLU()
        
        # SSM-like path (depthwise conv + gating)
        self.ssm = nn.Conv2d(self.d_inner, self.d_inner, 3, padding=1, groups=self.d_inner, bias=False)
        self.out_proj = nn.Conv2d(self.d_inner, dim, 1, bias=False)
        self.norm = nn.BatchNorm2d(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        xz = self.in_proj(x)
        x, z = xz.chunk(2, dim=1)
        x = self.act(self.conv(x))
        x = self.ssm(x)
        x = x * F.silu(z)
        x = self.out_proj(x)
        return self.norm(x + residual)


# =============== Context Fusion Refinement Block (CFAB) ===============
class MobileViTAttention(nn.Module):
    def __init__(self, dim: int, kernel_size: int = 3):
        super().__init__()
        self.dim = dim
        self.kernel_size = kernel_size
        self.pad = kernel_size // 2
        
        self.conv1 = nn.Conv2d(dim, dim, 1)
        self.transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=dim,
                nhead=min(8, dim // 16),  # Adaptive heads
                dim_feedforward=dim,
                dropout=0.0,
                activation='gelu',
                batch_first=True,
                norm_first=True
            ),
            num_layers=1
        )
        self.conv2 = nn.Conv2d(dim, dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        x = self.conv1(x)
        
        # Patchify: (B, C, H, W) → (B, N, C)
        x_patches = x.view(B, C, H * W).transpose(1, 2)  # (B, N, C)
        
        # Local-global attention
        x_att = self.transformer(x_patches)
        
        # Reshape back
        x_att = x_att.transpose(1, 2).view(B, C, H, W)
        return self.conv2(x_att) + x  # residual


# =============== Lightweight Multi-Scale Context Block ===============
class LiteContextBlock(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        # Multi-branch: 1x1 + 3x3 depthwise
        self.branch1 = nn.Conv2d(c, c, 1, bias=False)
        self.branch2 = nn.Conv2d(c, c, 3, padding=1, groups=c, bias=False)
        self.branch3 = nn.Conv2d(c, c, 5, padding=2, groups=c, bias=False)
        
        # Channel attention (SE)
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c, max(8, c // 8), 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(max(8, c // 8), c, 1, bias=False),
            nn.Sigmoid()
        )
        self.norm = nn.BatchNorm2d(c)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.branch1(x)
        x2 = self.branch2(x)
        x3 = self.branch3(x)
        x = x1 + x2 + x3
        return self.norm(x * self.se(x))


# =============== Skip Connection Refinement ===============
class SkipRefine(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        # Channel attention (SE)
        self.ca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c, max(8, c // 8), 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(max(8, c // 8), c, 1, bias=False),
            nn.Sigmoid()
        )
        # Spatial attention
        self.sa = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=3, padding=1, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ca = self.ca(x)
        avg = torch.mean(x, dim=1, keepdim=True)
        mx, _ = torch.max(x, dim=1, keepdim=True)
        sa = self.sa(torch.cat([avg, mx], dim=1))
        return x * ca * sa


# =============== Encoder ===============
class LGSegNetEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        # Stem: 4 → 64, H/2
        self.stem = nn.Sequential(
            nn.Conv2d(4, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU6(inplace=True)
        )
        
        # Stage 1: 64 → 128, H/4
        self.stage1 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU6(inplace=True),
            SSBlock(128)
        )
        
        # Stage 2: 128 → 256, H/8
        self.stage2 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU6(inplace=True),
            SSBlock(256)
        )
        
        # Stage 3: 256 → 512, H/16
        self.stage3 = nn.Sequential(
            nn.Conv2d(256, 512, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(512),
            nn.ReLU6(inplace=True),
            SSBlock(512)
        )

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        x0 = self.stem(x)      # (64, H/2)
        x1 = self.stage1(x0)   # (128, H/4)
        x2 = self.stage2(x1)   # (256, H/8)
        x3 = self.stage3(x2)   # (512, H/16)
        return [x0, x1, x2, x3]


# =============== Decoder ===============
class LGSegNetDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        # Skip refiners (for x2, x1, x0)
        self.refine = nn.ModuleList([
            SkipRefine(256),  # for x2
            SkipRefine(128),  # for x1
            SkipRefine(64)    # for x0
        ])
        
        # Channel reducers (no upsampling - use interpolate)
        self.reduce1 = nn.Sequential(
            nn.Conv2d(512, 256, kernel_size=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU6(inplace=True)
        )
        self.reduce2 = nn.Sequential(
            nn.Conv2d(256, 128, kernel_size=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU6(inplace=True)
        )
        self.reduce3 = nn.Sequential(
            nn.Conv2d(128, 64, kernel_size=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU6(inplace=True)
        )
        self.reduce4 = nn.Sequential(
            nn.Conv2d(64, 32, kernel_size=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True)
        )
        
        # Feature fusers after concat
        self.fuse1 = nn.Sequential(
            nn.Conv2d(512, 256, kernel_size=3, padding=1, bias=False),  # 256 + 256
            nn.BatchNorm2d(256),
            nn.ReLU6(inplace=True)
        )
        self.fuse2 = nn.Sequential(
            nn.Conv2d(256, 128, kernel_size=3, padding=1, bias=False),  # 128 + 128
            nn.BatchNorm2d(128),
            nn.ReLU6(inplace=True)
        )
        self.fuse3 = nn.Sequential(
            nn.Conv2d(128, 64, kernel_size=3, padding=1, bias=False),   # 64 + 64
            nn.BatchNorm2d(64),
            nn.ReLU6(inplace=True)
        )
        
        self.final = nn.Conv2d(32, 3, kernel_size=1, bias=True)

    def forward(self, skips: List[torch.Tensor], bottleneck: torch.Tensor) -> torch.Tensor:
        x0, x1, x2, _ = skips  # x3 already in bottleneck
        x = bottleneck  # (512, H/16)
        
        # Level: H/16 → H/8
        x = self.reduce1(x)  # 512 → 256
        x = F.interpolate(x, size=x2.shape[2:], mode='bilinear', align_corners=False)
        x2 = self.refine[0](x2)
        x = torch.cat([x, x2], dim=1)  # 256 + 256 = 512
        x = self.fuse1(x)              # 512 → 256
        
        # Level: H/8 → H/4
        x = self.reduce2(x)  # 256 → 128
        x = F.interpolate(x, size=x1.shape[2:], mode='bilinear', align_corners=False)
        x1 = self.refine[1](x1)
        x = torch.cat([x, x1], dim=1)  # 128 + 128 = 256
        x = self.fuse2(x)              # 256 → 128
        
        # Level: H/4 → H/2
        x = self.reduce3(x)  # 128 → 64
        x = F.interpolate(x, size=x0.shape[2:], mode='bilinear', align_corners=False)
        x0 = self.refine[2](x0)
        x = torch.cat([x, x0], dim=1)  # 64 + 64 = 128
        x = self.fuse3(x)              # 128 → 64
        
        # Final: H/2 → H
        x = self.reduce4(x)  # 64 → 32
        x = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)
        
        return self.final(x)


# =============== Full Model ===============
class LGSegNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = LGSegNetEncoder()
        # Bottleneck: context + attention
        self.context = nn.Sequential(
            LiteContextBlock(512),
            MobileViTAttention(512)
        )
        self.decoder = LGSegNetDecoder()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = self.encoder(x)
        bottleneck = self.context(skips[-1])
        out = self.decoder(skips, bottleneck)
        return out

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# =============== Test Script ===============
if __name__ == "__main__":
    model = LGSegNet()
    x = torch.randn(1, 4, 256, 256)
    y = model(x)
    print(f"Input: {x.shape} → Output: {y.shape}")
    print(f"Total parameters: {model.count_params() / 1e6:.2f}M")
