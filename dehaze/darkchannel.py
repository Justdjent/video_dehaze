"""Spatially varying dehaze (dark channel prior, He et al. 2009), for scenes where the
subject is near and dark and the haze sits on the background behind it.

The surf method (veil.py) assumes one veil for the whole frame, anchored on the darkest
content. That breaks when a dark subject (a cormorant, a wetsuit at close range) is in
front of a hazy background: the veil is read off the subject as ~0 and nothing is removed.
Here the veil is estimated per pixel instead:

    I = J * t + A * (1 - t)          linear light, per channel
    t = 1 - omega * min_patch( min_c( I / A ) )
    J = (I - A) / t + A

A, the haze colour, is fixed per clip (median over key frames), so it cannot flicker.
t is computed at 960x540 on the GPU, refined by a guided filter on luma so it follows the
subject's outline without a halo, smoothed over time with a short exponential average,
and upsampled to full resolution. The veil is smooth by construction, so detail in J is
only the detail already in I, rescaled.
"""
import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .colour import LUMA

PROXY_HW = (540, 960)


def airlight(lin, patch=15):
    """Haze colour of one proxy frame (h, w, 3 linear): mean of the 0.1% of pixels with
    the brightest dark channel."""
    dc = cv2.erode(lin.min(2).astype(np.float32), np.ones((patch, patch), np.uint8))
    return lin[dc >= np.percentile(dc, 99.9)].mean(0)


def to_linear_t(v):
    """torch version of colour.to_linear (inverse Rec.709, extended)."""
    return torch.where(v < 0.081, v / 4.5, ((v.clamp(min=0.081) + 0.099) / 1.099) ** (1 / 0.45))


def from_linear_t(l):
    return torch.where(l < 0.018, l * 4.5, 1.099 * l.clamp(min=0.018) ** 0.45 - 0.099)


def _box(x, r):
    return F.avg_pool2d(x, 2 * r + 1, stride=1, padding=r, count_include_pad=False)


def guided_filter(guide, src, r, eps):
    mi, mp = _box(guide, r), _box(src, r)
    a = (_box(guide * src, r) - mi * mp) / (_box(guide * guide, r) - mi * mi + eps)
    b = mp - a * mi
    return _box(a, r) * guide + _box(b, r)


class DarkChannel:
    """Per-frame GPU dehaze. Call with gamma-encoded RGB (1,3,H,W); returns the same."""

    def __init__(self, A, dev, omega=0.85, patch=15, radius=32, eps=1e-3, t_min=0.2,
                 temporal=0.3, knee=0.8):
        self.A = torch.tensor(np.asarray(A, np.float32), device=dev).view(1, 3, 1, 1)
        self.lum = torch.tensor(LUMA.astype(np.float32), device=dev).view(1, 3, 1, 1)
        self.omega, self.patch, self.radius, self.eps = omega, patch, radius, eps
        self.t_min, self.temporal, self.knee = t_min, temporal, knee
        self.t_prev = None

    def transmission(self, lin):
        p = F.interpolate(lin, size=PROXY_HW, mode="area")
        dark = (p / self.A).amin(1, keepdim=True)
        k = self.patch
        dark = -F.max_pool2d(-dark, k, stride=1, padding=k // 2)      # erosion
        t = 1.0 - self.omega * dark
        t = guided_filter((p * self.lum).sum(1, keepdim=True), t, self.radius, self.eps)
        if self.t_prev is not None and self.temporal < 1:
            t = self.t_prev + (t - self.t_prev) * self.temporal
        self.t_prev = t
        return t.clamp(self.t_min, 1.0)

    @torch.no_grad()
    def __call__(self, rgb):
        H, W = rgb.shape[-2:]
        lin = to_linear_t(rgb)
        t = F.interpolate(self.transmission(lin), size=(H, W), mode="bilinear", align_corners=False)
        j = ((lin - self.A) / t + self.A).clamp(min=0)
        # soft shoulder: recovered reflections above the knee roll off to 1 instead of clipping
        k, span = self.knee, 1.0 - self.knee
        j = torch.where(j > k, k + span * (1 - torch.exp(-(j - k) / span)), j)
        return from_linear_t(j)
