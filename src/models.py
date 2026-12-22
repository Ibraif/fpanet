"""Models for pneumothorax segmentation.

baseline   : plain 2D U-Net trained from scratch (Ronneberger et al., 2015)
proposed   : FPA-Net = EfficientNet-B4 encoder + feature pyramid decoder whose every level passes
             through a spatial-channel attention (SCA) block
ablations  : effb4_unet (no pyramid), effb4_fpn (pyramid, no attention),
             effb4_fpn_ca (channel attention only), effb4_fpn_sa (spatial attention only)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm


# --------------------------------------------------------------------------- building blocks
def conv_bn_relu(cin, cout, k=3):
    return nn.Sequential(nn.Conv2d(cin, cout, k, padding=k // 2, bias=False),
                         nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


def conv_gn_relu(cin, cout, k=3, groups=32):
    return nn.Sequential(nn.Conv2d(cin, cout, k, padding=k // 2, bias=False),
                         nn.GroupNorm(min(groups, cout), cout), nn.ReLU(inplace=True))


class ChannelAttention(nn.Module):
    """M_c(F) = sigmoid( MLP(AvgPool(F)) + MLP(MaxPool(F)) ), eq. (2). Reweights the C channels."""

    def __init__(self, ch, reduction=16):
        super().__init__()
        hidden = max(ch // reduction, 8)
        self.mlp = nn.Sequential(nn.Conv2d(ch, hidden, 1), nn.ReLU(inplace=True), nn.Conv2d(hidden, ch, 1))

    def forward(self, x):
        att = torch.sigmoid(self.mlp(F.adaptive_avg_pool2d(x, 1)) + self.mlp(F.adaptive_max_pool2d(x, 1)))
        return x * att


class SpatialAttention(nn.Module):
    """M_s(F) = sigmoid( conv7x7([mean_c(F); max_c(F)]) ), eq. (3). Reweights each pixel location."""

    def __init__(self, kernel=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel, padding=kernel // 2, bias=False)

    def forward(self, x):
        pooled = torch.cat([x.mean(1, keepdim=True), x.amax(1, keepdim=True)], dim=1)
        return x * torch.sigmoid(self.conv(pooled))


class SCABlock(nn.Module):
    """Spatial-channel attention: channel attention, then spatial attention (eq. 4)."""

    def __init__(self, ch, use_ca=True, use_sa=True, reduction=16):
        super().__init__()
        self.ca = ChannelAttention(ch, reduction) if use_ca else nn.Identity()
        self.sa = SpatialAttention() if use_sa else nn.Identity()

    def forward(self, x):
        return self.sa(self.ca(x))


# --------------------------------------------------------------------------- baseline: plain U-Net
class UNet(nn.Module):
    def __init__(self, in_ch=3, n_classes=1, base=32):
        super().__init__()
        chs = [base * 2 ** i for i in range(5)]                      # 32, 64, 128, 256, 512
        self.downs = nn.ModuleList()
        c = in_ch
        for ch in chs:
            self.downs.append(nn.Sequential(conv_bn_relu(c, ch), conv_bn_relu(ch, ch)))
            c = ch
        self.ups = nn.ModuleList()
        self.dec = nn.ModuleList()
        for ch in reversed(chs[:-1]):
            self.ups.append(nn.ConvTranspose2d(c, ch, 2, stride=2))
            self.dec.append(nn.Sequential(conv_bn_relu(ch * 2, ch), conv_bn_relu(ch, ch)))
            c = ch
        self.head = nn.Conv2d(c, n_classes, 1)

    def forward(self, x):
        skips = []
        for i, d in enumerate(self.downs):
            x = d(x if i == 0 else F.max_pool2d(x, 2))
            skips.append(x)
        x = skips.pop()
        for up, dec in zip(self.ups, self.dec):
            x = up(x)
            x = dec(torch.cat([x, skips.pop()], 1))
        return self.head(x)


# --------------------------------------------------------------------------- EfficientNet-B4 encoder
class EffB4Encoder(nn.Module):
    """timm EfficientNet-B4, ImageNet weights. Outputs strides 2,4,8,16,32 with 24,32,56,160,448 channels."""

    def __init__(self, pretrained=True, name="efficientnet_b4"):
        super().__init__()
        self.body = timm.create_model(name, pretrained=pretrained, features_only=True, out_indices=(0, 1, 2, 3, 4))
        self.channels = self.body.feature_info.channels()

    def forward(self, x):
        return self.body(x)


class EffB4UNet(nn.Module):
    """Ablation: EfficientNet-B4 encoder with a U-Net decoder (skip connections, no pyramid, no attention)."""

    def __init__(self, pretrained=True, dec_chs=(256, 128, 64, 32, 16)):
        super().__init__()
        self.encoder = EffB4Encoder(pretrained)
        enc = self.encoder.channels                                  # [24, 32, 56, 160, 448]
        skips = list(reversed(enc[:-1])) + [0]                       # 160, 56, 32, 24, none
        c = enc[-1]
        self.blocks = nn.ModuleList()
        for skip, d in zip(skips, dec_chs):
            self.blocks.append(nn.Sequential(conv_bn_relu(c + skip, d), conv_bn_relu(d, d)))
            c = d
        self.head = nn.Conv2d(c, 1, 3, padding=1)

    def forward(self, x):
        feats = self.encoder(x)
        y = feats[-1]
        skips = list(reversed(feats[:-1])) + [None]
        for blk, s in zip(self.blocks, skips):
            y = F.interpolate(y, scale_factor=2, mode="nearest")
            y = blk(y if s is None else torch.cat([y, s], 1))
        return self.head(y)


# --------------------------------------------------------------------------- proposed: FPA-Net
class SegBranch(nn.Module):
    """Brings one pyramid level to stride 4 with n_up (conv3x3-GN-ReLU, x2 upsample) steps."""

    def __init__(self, cin, cout, n_up):
        super().__init__()
        layers = [conv_gn_relu(cin, cout)]
        for i in range(n_up):
            if i > 0:
                layers.append(conv_gn_relu(cout, cout))
            layers.append(nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False))
        self.body = nn.Sequential(*layers)

    def forward(self, x):
        return self.body(x)


class FPADecoder(nn.Module):
    """Feature pyramid (top-down, eq. 1) with an SCA block on every level P2..P5."""

    def __init__(self, enc_chs, pyr_ch=128, seg_ch=64, use_ca=True, use_sa=True):
        super().__init__()
        self.lateral = nn.ModuleList([nn.Conv2d(c, pyr_ch, 1) for c in enc_chs])
        self.smooth = nn.ModuleList([conv_gn_relu(pyr_ch, pyr_ch) for _ in enc_chs])
        self.att = nn.ModuleList([SCABlock(pyr_ch, use_ca, use_sa) if (use_ca or use_sa) else nn.Identity()
                                  for _ in enc_chs])
        self.branches = nn.ModuleList([SegBranch(pyr_ch, seg_ch, n_up) for n_up in range(len(enc_chs))])

    def forward(self, feats):                                        # feats: strides 4, 8, 16, 32
        lat = [l(f) for l, f in zip(self.lateral, feats)]
        p = [None] * len(lat)
        p[-1] = lat[-1]
        for i in range(len(lat) - 2, -1, -1):
            p[i] = lat[i] + F.interpolate(p[i + 1], size=lat[i].shape[-2:], mode="nearest")
        p = [a(s(x)) for a, s, x in zip(self.att, self.smooth, p)]
        return sum(b(x) for b, x in zip(self.branches, p))           # all at stride 4


class FPANet(nn.Module):
    def __init__(self, pretrained=True, use_ca=True, use_sa=True, pyr_ch=128, seg_ch=64):
        super().__init__()
        self.encoder = EffB4Encoder(pretrained)
        self.decoder = FPADecoder(self.encoder.channels[1:], pyr_ch, seg_ch, use_ca, use_sa)
        self.head = nn.Sequential(nn.Dropout2d(0.1), nn.Conv2d(seg_ch, 1, 1))

    def forward(self, x):
        feats = self.encoder(x)[1:]                                  # drop stride 2
        y = self.head(self.decoder(feats))
        return F.interpolate(y, size=x.shape[-2:], mode="bilinear", align_corners=False)


# --------------------------------------------------------------------------- registry
MODELS = {
    "unet":         dict(desc="Baseline: 2D U-Net from scratch",                    fn=lambda p: UNet()),
    "effb4_unet":   dict(desc="EfficientNet-B4 + U-Net decoder (no pyramid)",       fn=lambda p: EffB4UNet(p)),
    "effb4_fpn":    dict(desc="EfficientNet-B4 + feature pyramid, no attention",    fn=lambda p: FPANet(p, False, False)),
    "effb4_fpn_ca": dict(desc="EfficientNet-B4 + pyramid + channel attention",      fn=lambda p: FPANet(p, True, False)),
    "effb4_fpn_sa": dict(desc="EfficientNet-B4 + pyramid + spatial attention",      fn=lambda p: FPANet(p, False, True)),
    "fpanet":       dict(desc="Proposed FPA-Net: B4 + pyramid + spatial-channel attention", fn=lambda p: FPANet(p, True, True)),
}


def build_model(name, pretrained=True):
    return MODELS[name]["fn"](pretrained)


def count_params(model):
    return sum(p.numel() for p in model.parameters()) / 1e6


def encoder_params(model):
    m = model.module if hasattr(model, "module") else model
    return list(m.encoder.parameters()) if hasattr(m, "encoder") else []
