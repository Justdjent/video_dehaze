"""Analysis pass: estimate the haze veil and the white level for a clip.

Model, in linear light and per channel:   I = J * t + veil,   veil = airlight * (1 - t)

The subject is far away and the field of view is a few degrees, so the veil is treated as
uniform across the frame. It is anchored on the darkest scene content (shadowed wave faces,
wetsuits) and the white level on bright foam.

The veil changes during a shot: panning towards the sun or out to more distant water can
nearly double it. So the veil follows the clip, as a smooth curve through the per-key-frame
measurements (Gaussian, a second or two wide). It cannot flicker; the cost is that when
dark content enters or leaves the shot, the picture's black level drifts over a second or
two. The white level stays fixed per clip: airlight and sunlit foam are about equally
bright, so haze moves the blacks and leaves the whites where they are.

Two veils are measured. From a high vantage point the bottom of the frame is the nearest
ground (beach, spectators) and sits in front of most of the haze. Using its dark content
for the whole frame would leave the surf hazy; using the surf's veil on it would crush it.
So the "far" veil comes from the upper part of the frame, the "near" veil from the bottom
strip, and the render blends from one to the other down that strip.

Only the I-frames are decoded (about two per second), at proxy size, so this takes a second
or two per clip.
"""
import cv2
import numpy as np

from .colour import CEIL_GAMMA, KB, KG, KR, LUMA, to_linear
from .darkchannel import airlight
from .video import Reader

PROXY = (960, 540)
MAX_VEIL = 0.8   # the veil may not exceed this fraction of the white level (caps the gain at 5x)


def measure_frame(y, u, v, black_pct=0.5, near_zone=0.25):
    """Return (far dark RGB, near dark RGB, white RGB, luma code range, dark-channel airlight)
    of one proxy frame,
    in linear light. near_zone is the bottom fraction of the frame treated as foreground."""
    h, w = y.shape
    yf = (y.astype(np.float32) - 16) / 219
    cb = cv2.resize((u.astype(np.float32) - 128) / 224, (w, h), interpolation=cv2.INTER_LINEAR)
    cr = cv2.resize((v.astype(np.float32) - 128) / 224, (w, h), interpolation=cv2.INTER_LINEAR)
    rgb = np.stack((yf + cr * (2 * (1 - KR)),
                    yf - cb * (2 * (1 - KB) * KB / KG) - cr * (2 * (1 - KR) * KR / KG),
                    yf + cb * (2 * (1 - KB))), -1)
    lin = to_linear(rgb).reshape(-1, 3)
    lum = lin @ LUMA
    p90, p99, p_hi = np.percentile(lum, [90.0, 99.0, 99.5])

    def darkest(px, px_lum):
        return px[px_lum <= np.percentile(px_lum, black_pct)].mean(0)

    split = int(h * (1.0 - near_zone)) * w
    far = darkest(lin[:split], lum[:split])
    near = darkest(lin[split:], lum[split:]) if 0 < split < len(lin) else far
    if near @ LUMA > far @ LUMA:   # nothing nearer and darker down there: one veil
        near = far
    # White: brightness from the 99.5th percentile, colour from bright pixels that are
    # safely below the file ceiling (a clipped channel would skew the colour).
    ceil = float(to_linear(np.array(CEIL_GAMMA)))
    band = (lum >= p90) & (lum <= p99) & (lin.max(1) < 0.9 * ceil)
    if band.sum() < 500:
        band = (lum >= p90) & (lum <= p99)
    tint = lin[band].mean(0)
    white = tint / float(tint @ LUMA) * p_hi
    return far, near, white, np.percentile(y, [0.5, 99.5]), airlight(lin.reshape(h, w, 3))


def _band_mean(values, key, lo, hi):
    """Mean of rows of `values` whose `key` lies between its lo-th and hi-th percentile."""
    a, b = np.percentile(key, [lo, hi])
    return values[(key >= a) & (key <= b)].mean(0)


def _smooth_curve(idx, values, n, sigma_frames):
    """Gaussian kernel regression of key-frame samples onto every frame 0..n-1."""
    if len(idx) >= 3:  # median of three first: one odd key frame must not bend the curve
        pad = np.vstack((values[:1], values, values[-1:]))
        values = np.median(np.stack((pad[:-2], pad[1:-1], pad[2:])), 0)
    t = np.arange(n)[:, None]
    k = np.exp(-0.5 * ((t - idx[None, :]) / sigma_frames) ** 2)
    return (k @ values) / k.sum(1, keepdims=True)


def analyse(path, info, black_pct=0.5, window_s=2.0, near_zone=0.25):
    """Returns per-frame far veil, near veil and white (N x 3, linear RGB) plus the luma code
    range used to normalise frames for optical flow. window_s is the width of the smoothing
    (0 = one veil for the whole clip)."""
    idx, far, near, white, yr, air = [], [], [], [], [], []
    for i, y, u, v in Reader(path, info, scale=PROXY, keyframes_only=True):
        f, nr, w, r, a = measure_frame(y, u, v, black_pct, near_zone)
        idx.append(i); far.append(f); near.append(nr); white.append(w); yr.append(r); air.append(a)
    idx, far, near, white, yr = np.array(idx), np.array(far), np.array(near), np.array(white), np.array(yr)
    n = info["frames"]
    wht = np.repeat(_band_mean(white, white @ LUMA, 40, 60)[None], n, 0)
    if window_s <= 0:
        veil = np.repeat(_band_mean(far, far @ LUMA, 25, 40)[None], n, 0)
        vnear = np.repeat(_band_mean(near, near @ LUMA, 25, 40)[None], n, 0)
    else:
        sigma = max(window_s / 2 * float(info["fps"]), 15.0)
        veil, vnear = _smooth_curve(idx, far, n, sigma), _smooth_curve(idx, near, n, sigma)
    # never let the veil approach the white level: the gain would explode
    cap = np.minimum(MAX_VEIL * (wht @ LUMA) / np.maximum(veil @ LUMA, 1e-6), 1.0)[:, None]
    veil, vnear = veil * cap, vnear * cap
    return dict(veil=veil, veil_near=vnear, white=wht, samples=len(idx), airlight=np.median(air, 0),
                y_lo=float(np.percentile(yr[:, 0], 5)), y_hi=float(np.percentile(yr[:, 1], 95)))
