"""Explainability: Seg-Grad-CAM, spatial attention maps from the SCA blocks, and error overlays."""
import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .models import SpatialAttention


class SegGradCAM:
    """Grad-CAM for segmentation (Vinogradova et al., 2020).

    The target is the mean logit inside the predicted mask, so the map shows which feature
    locations pushed the model to mark that region. With an empty prediction the target is the
    mean logit over the whole image.
    """

    def __init__(self, model, layer):
        self.model, self.act, self.grad = model, None, None
        self.handle = layer.register_forward_hook(self._hook)

    def _hook(self, module, inputs, output):
        self.act = output
        output.register_hook(lambda g: setattr(self, "grad", g))

    def __call__(self, x, thr=0.5):
        self.model.eval()
        self.model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            logits = self.model(x)
            region = (torch.sigmoid(logits) > thr).float()
            if region.sum() == 0:
                region = torch.ones_like(region)
            target = (logits * region).sum() / region.sum()
            target.backward()
        w = self.grad.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((w * self.act).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        cam = (cam - cam.min()) / (cam.max() - cam.min()).clamp(min=1e-8)
        return cam.detach().cpu().numpy(), torch.sigmoid(logits)[0, 0].detach().cpu().numpy()

    def remove(self):
        self.handle.remove()


def cam_layer(model, name):
    """Last feature map before the 1 x 1 output conv."""
    return model.dec[-1] if name == "unet" else (model.blocks[-1] if name == "effb4_unet" else model.decoder)


@torch.no_grad()
def spatial_attention_maps(model, x):
    """Sigmoid spatial attention M_s (eq. 3) at each pyramid level, upsampled to the input size."""
    maps, hooks = {}, []
    for i, blk in enumerate(model.decoder.att):
        sa = getattr(blk, "sa", None)
        if isinstance(sa, SpatialAttention):
            def hook(m, inputs, output, i=i):
                f = inputs[0]
                pooled = torch.cat([f.mean(1, keepdim=True), f.amax(1, keepdim=True)], 1)
                maps[f"P{i + 2}"] = torch.sigmoid(m.conv(pooled))
            hooks.append(sa.register_forward_hook(hook))
    model.eval()
    model(x)
    for h in hooks:
        h.remove()
    return {k: F.interpolate(v.float(), size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
            for k, v in maps.items()}


def to_rgb(gray):
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB) if gray.ndim == 2 else gray.copy()


def error_overlay(gray, gt, pred, alpha=0.55):
    """True positive green, false positive red, false negative blue."""
    rgb = to_rgb(gray).astype(np.float32)
    colours = {(1, 1): (0, 200, 0), (0, 1): (230, 40, 40), (1, 0): (40, 110, 255)}
    for (g, p), c in colours.items():
        m = (gt.astype(bool) == bool(g)) & (pred.astype(bool) == bool(p))
        rgb[m] = (1 - alpha) * rgb[m] + alpha * np.array(c, np.float32)
    return rgb.clip(0, 255).astype(np.uint8)


def outline(gray, mask, colour=(0, 200, 0), width=2):
    rgb = to_rgb(gray)
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(rgb, cnts, -1, colour, width)
    return rgb


def heat_overlay(gray, heat, alpha=0.45, cmap=cv2.COLORMAP_JET):
    h = cv2.applyColorMap((np.clip(heat, 0, 1) * 255).astype(np.uint8), cmap)
    h = cv2.cvtColor(h, cv2.COLOR_BGR2RGB)
    return cv2.addWeighted(h, alpha, to_rgb(gray), 1 - alpha, 0)
