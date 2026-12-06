"""Motion-compensated temporal fusion, done before any contrast gain.

Dehazing multiplies the signal by 2-3.5x, which exposes sensor grain and the 16x16 chroma
macroblocks of the H.264 file. Those errors are tied to the pixel grid while the scene moves
across it (the camera pans ~10 px/frame), so averaging motion-aligned neighbours cancels the
errors and keeps the scene.

Every neighbour pixel is weighted by how well it matches the reference frame. Where the
alignment fails (chaotic foam, occlusions) the weight drops to zero and the output falls
back to the single source frame: noisier there, never smeared or ghosted.

Work is split to keep both processors busy:
  CPU threads  optical flow between adjacent frames (two per frame), chained to reach
               farther neighbours; chroma fusion over a long window at half resolution
               (that is where the macroblocks are).
  GPU          luma fusion at full resolution over a short window with a strict match
               test, to protect fine texture.
"""
import threading
from dataclasses import dataclass

import cv2
import numpy as np
import torch
import torch.nn.functional as F

_tl = threading.local()
_grids = {}
_lock = threading.Lock()


@dataclass
class FusionConfig:
    luma_radius: int = 2
    chroma_radius: int = 6
    tau_y: float = 2.0      # luma match tolerance, in 8-bit code values
    tau_c: float = 3.0      # chroma match tolerance, in 8-bit code values
    tau_g: float = 10.0     # alignment tolerance on the normalised flow image (0-255)
    flow_scale: int = 4     # optical flow runs at 1/flow_scale of full resolution
    y_lo: float = 16.0      # luma code range mapped to 0-255 for flow
    y_hi: float = 235.0

    @property
    def radius(self):
        return max(self.luma_radius, self.chroma_radius)


@dataclass
class Frame:
    y: torch.Tensor     # GPU (1,1,H,W) float32, (code-16)/219
    uv: np.ndarray      # CPU (H/2,W/2,2) float32, (code-128)/224
    g8: np.ndarray      # CPU uint8 at flow size: contrast-normalised luma for optical flow


def make_frame(y8, u8, v8, cfg, dev):
    h, w = y8.shape
    small = cv2.resize(y8, (w // cfg.flow_scale, h // cfg.flow_scale), interpolation=cv2.INTER_AREA)
    g8 = np.clip((small.astype(np.float32) - cfg.y_lo) * (255.0 / (cfg.y_hi - cfg.y_lo)), 0, 255).astype(np.uint8)
    uv = (np.dstack((u8, v8)).astype(np.float32) - 128.0) * np.float32(1 / 224.0)
    y = (torch.from_numpy(y8).to(dev).float()[None, None] - 16.0) * (1 / 219.0)
    return Frame(y, uv, g8)


# ----------------------------------------------------------------------------- CPU side

def flow_cpu(a8, b8):
    """Dense optical flow a -> b (h,w,2); one estimator per worker thread."""
    if not hasattr(_tl, "dis"):
        _tl.dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    return _tl.dis.calc(a8, b8, None)


def _grid_np(h, w):
    with _lock:
        if (h, w) not in _grids:
            _grids[(h, w)] = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return _grids[(h, w)]


def chain_flows(i, side, radius, flow_of):
    """Flows from frame i to i+side*m for m=1..radius, built by chaining adjacent-frame
    flows: F_m(x) = F_{m-1}(x) + f(x + F_{m-1}(x)). Stops at the clip ends."""
    out, acc = [], None
    for m in range(1, radius + 1):
        f = flow_of(i + side * (m - 1), side)
        if f is None:
            break
        if acc is None:
            acc = f
        else:
            gx, gy = _grid_np(*f.shape[:2])
            acc = acc + cv2.remap(f, gx + acc[..., 0], gy + acc[..., 1], cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_REPLICATE)
        out.append(acc)
    return out


def fuse_chroma(i, frames, flow_of, cfg):
    """CPU worker. Returns (fused uv, {offset: flow at flow size}) for frame i.
    The flows for the luma neighbours are handed on to the GPU stage."""
    ref = frames[i]
    h, w = ref.uv.shape[:2]
    gh, gw_ = ref.g8.shape
    gx, gy = _grid_np(gh, gw_)
    cx, cy = _grid_np(h, w)
    acc = ref.uv.copy()
    wsum = np.ones((h, w), np.float32)
    luma_flows = {}
    for side in (1, -1):
        for m, fl in enumerate(chain_flows(i, side, cfg.radius, flow_of), 1):
            d = side * m
            if m <= cfg.luma_radius:
                luma_flows[d] = fl
            if m > cfg.chroma_radius:
                continue
            nb = frames[i + d]
            # alignment confidence from the normalised luma, at flow size
            warped = cv2.remap(nb.g8, gx + fl[..., 0], gy + fl[..., 1], cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REPLICATE)
            e = cv2.blur(cv2.absdiff(warped, ref.g8).astype(np.float32), (3, 3))
            # chroma, at its native size
            big = cv2.resize(fl, (w, h), interpolation=cv2.INTER_LINEAR)
            big *= np.float32(w / gw_)
            uvw = cv2.remap(nb.uv, cx + big[..., 0], cy + big[..., 1], cv2.INTER_CUBIC,
                            borderMode=cv2.BORDER_REPLICATE)
            diff = cv2.absdiff(uvw, ref.uv)
            dc = cv2.blur(cv2.resize(diff[..., 0] + diff[..., 1], (gw_, gh), interpolation=cv2.INTER_AREA), (3, 3))
            # weight = exp(-(e/tau_g)^2 - (dc/tau_c)^2), computed at flow size, applied smoothly
            e *= np.float32(1.0 / cfg.tau_g); dc *= np.float32(224.0 / cfg.tau_c)
            wk = cv2.exp(-(e * e + dc * dc))
            wk = cv2.resize(wk, (w, h), interpolation=cv2.INTER_LINEAR)
            uvw *= wk[..., None]
            acc += uvw
            wsum += wk
    acc /= wsum[..., None]
    return acc, luma_flows


# ----------------------------------------------------------------------------- GPU side

def _base(h, w, dev):
    """Normalised sampling grid (1,h,w,2) for grid_sample, align_corners=False."""
    if ("t", h, w) not in _grids:
        ys = (torch.arange(h, device=dev, dtype=torch.float32) + 0.5) * (2.0 / h) - 1.0
        xs = (torch.arange(w, device=dev, dtype=torch.float32) + 0.5) * (2.0 / w) - 1.0
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        _grids[("t", h, w)] = torch.stack((gx, gy), -1)[None]
    return _grids[("t", h, w)]


def fuse_luma(ref_y, neighbours, cfg):
    """GPU. ref_y: (1,1,H,W). neighbours: list of (y tensor, flow ndarray at flow size).
    Returns fused luma (1,1,H,W)."""
    if not neighbours:
        return ref_y
    dev = ref_y.device
    H, W = ref_y.shape[-2:]
    fl = torch.from_numpy(np.stack([f for _, f in neighbours])).to(dev)        # (K,gh,gw,2) pixels
    s = W / fl.shape[2]
    fl = F.interpolate(fl.permute(0, 3, 1, 2), size=(H, W), mode="bilinear", align_corners=False)
    scale = torch.tensor([2.0 * s / W, 2.0 * s / H], device=dev).view(1, 1, 1, 2)
    grid = _base(H, W, dev) + fl.permute(0, 2, 3, 1) * scale
    yw = F.grid_sample(torch.cat([y for y, _ in neighbours]), grid, mode="bicubic",
                       padding_mode="border", align_corners=False)
    d = F.avg_pool2d((yw - ref_y).abs(), 5, 1, 2, count_include_pad=False) * (219.0 / cfg.tau_y)
    wy = torch.exp(-d * d)
    return (ref_y + (yw * wy).sum(0, keepdim=True)) / (1.0 + wy.sum(0, keepdim=True))
