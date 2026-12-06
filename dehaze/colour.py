"""Colour maths: Y'CbCr <-> RGB (BT.709, limited range), the dehaze + tone curve, and
10-bit 4:2:2 output.

Float conventions
  luma   : (code - 16) / 219      -> 0 = black, 1 = nominal white, up to ~1.09 for super-whites
  chroma : (code - 128) / 224     -> -0.5 .. 0.5
Super-white values are kept everywhere; nothing is clipped on the way in.

Because the veil and the white level are constants per channel, the whole chain
"linearise -> subtract veil -> gain -> toe/shoulder -> re-encode" is a one-dimensional
curve per channel. It is evaluated once in float64 into a 65536-entry table and applied
on the GPU as a lookup.
"""
import numpy as np
import torch
import torch.nn.functional as F

KR, KB = 0.2126, 0.0722
KG = 1.0 - KR - KB
LUMA = np.array([KR, KG, KB])
CEIL_GAMMA = (255 - 16) / 219.0  # highest value an 8-bit limited-range file can hold

LUT_LO, LUT_HI, LUT_N = -0.25, 1.35, 65536


def to_linear(v):
    """Inverse Rec.709 OETF, extended to negatives and super-whites.
    S-Cinetone has no published formula; this is the closest standard curve and the
    same curve is used on the way back, so untouched tones round-trip exactly."""
    v = np.asarray(v, np.float64)
    return np.where(v < 0.081, v / 4.5, ((np.maximum(v, 0.081) + 0.099) / 1.099) ** (1 / 0.45))


def from_linear(l):
    l = np.asarray(l, np.float64)
    return np.where(l < 0.018, l * 4.5, 1.099 * np.maximum(l, 0.018) ** 0.45 - 0.099)


def tone_curve(v, veil, white, exposure=0.9, toe=0.02, knee=0.7):
    """Gamma-encoded input value -> gamma-encoded dehazed value, for one channel:
        x = (linear(v) - veil) / (white - veil) * exposure
    then a soft toe (no hard black clip) and a soft shoulder (glints roll off to 1.0)."""
    x = (to_linear(v) - veil) * (exposure / (white - veil))
    x = 0.5 * (x + np.sqrt(x * x + toe * toe))
    span = 1.0 - knee
    x = np.where(x > knee, knee + span * (1.0 - np.exp(-np.maximum(x - knee, 0) / span)), x)
    return from_linear(x)


def build_lut(veil, white, exposure, toe, knee, dev):
    """(3*LUT_N,) float32 table on the GPU; channel c occupies [c*LUT_N, (c+1)*LUT_N)."""
    v = np.linspace(LUT_LO, LUT_HI, LUT_N)
    lut = np.concatenate([tone_curve(v, veil[c], white[c], exposure, toe, knee) for c in range(3)])
    return torch.from_numpy(lut.astype(np.float32)).to(dev)


def apply_lut(rgb, lut, lut_near=None, ramp=None):
    """rgb (1,3,H,W) gamma-encoded -> same shape, through the per-channel curve.
    If lut_near is given, the bottom rows covered by ramp (1,1,rows,1; 0 -> 1 going down)
    are blended towards it."""
    idx = ((rgb - LUT_LO) * ((LUT_N - 1) / (LUT_HI - LUT_LO)) + 0.5).clamp(0, LUT_N - 1).to(torch.int32)
    idx[:, 1] += LUT_N
    idx[:, 2] += 2 * LUT_N
    out = lut[idx]
    if lut_near is not None:
        rows = ramp.shape[2]
        tail = out[:, :, -rows:]
        out[:, :, -rows:] = tail + (lut_near[idx[:, :, -rows:]] - tail) * ramp
    return out


def upsample_chroma(uv, height, width):
    """4:2:0 chroma (1,2,h,w) -> 4:4:4 (1,2,H,W), honouring MPEG 'left' siting: chroma sits
    on even luma columns and half-way between luma rows."""
    c = F.interpolate(uv, size=(height, uv.shape[-1]), mode="bicubic", align_corners=False)
    p = F.pad(c, (1, 2, 0, 0), mode="replicate")
    mid = (9.0 / 16) * (p[..., 1:-2] + p[..., 2:-1]) - (1.0 / 16) * (p[..., :-3] + p[..., 3:])
    return torch.stack((c, mid), dim=-1).reshape(1, 2, height, width)


def ycc_to_rgb(y, uv):
    """(1,1,H,W) luma + (1,2,H,W) chroma -> (1,3,H,W) gamma-encoded RGB."""
    cb, cr = uv[:, 0:1], uv[:, 1:2]
    r = y + cr * (2 * (1 - KR))
    b = y + cb * (2 * (1 - KB))
    g = y - cb * (2 * (1 - KB) * KB / KG) - cr * (2 * (1 - KR) * KR / KG)
    return torch.cat((r, g, b), dim=1)


def to_yuv422p10(rgb, dither=True):
    """(1,3,H,W) gamma RGB -> flat int16 tensor holding planar yuv422p10le (limited range).
    Chroma is filtered [1,2,1]/4 onto even columns. Triangular dither of +-1 LSB is added
    before rounding so smooth gradients cannot band."""
    r, g, b = rgb[:, 0:1], rgb[:, 1:2], rgb[:, 2:3]
    y = KR * r + KG * g + KB * b
    c = torch.cat(((b - y) * (1 / (2 * (1 - KB))), (r - y) * (1 / (2 * (1 - KR)))), dim=1)
    p = F.pad(c, (1, 1, 0, 0), mode="replicate")
    c = 0.25 * (p[..., 0:-2:2] + p[..., 2::2]) + 0.5 * p[..., 1:-1:2]
    y = y * 876.0 + 64.5
    c = c * 896.0 + 512.5
    if dither:
        y = y + (torch.rand_like(y) - torch.rand_like(y))
        c = c + (torch.rand_like(c) - torch.rand_like(c))
    y = y.clamp(4, 1019.99).to(torch.int16)
    c = c.clamp(4, 1019.99).to(torch.int16)
    return torch.cat((y.flatten(), c[:, 0].flatten(), c[:, 1].flatten()))
