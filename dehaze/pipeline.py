"""Render pipeline: analyse the clip, then fuse + dehaze + encode frame by frame.

Stages run concurrently so the CPU cores, the GPU and the hardware encoder are all busy:
  decoder thread   ffmpeg -> raw 4:2:0 frames, luma uploaded to the GPU
  flow pool        CPU optical flow between adjacent frames
  chroma pool      CPU chroma fusion
  main thread      GPU luma fusion, colour curve, 10-bit conversion
  writer thread    10-bit frames -> hardware encoder
"""
import json
import os
import queue
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np
import torch

from . import colour, darkchannel, fusion, veil
from .video import Reader, Writer, probe

DEV = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
LOOKAHEAD = 10   # frames the CPU stages may run ahead of the GPU stage


@dataclass
class Settings:
    strength: float = 1.0      # fraction of the estimated veil removed
    exposure: float = 0.9      # where the white level lands before the shoulder
    warmth: float = 0.0        # 0 = neutral whites, 1 = keep the original warm cast
    black_pct: float = 0.5     # darkest % of pixels that anchor the veil
    veil_window: float = 2.0   # seconds of smoothing; 0 = one veil for the whole clip
    near_zone: float = 0.25    # bottom fraction of the frame treated as foreground (own veil)
    black_level: float = 0.04  # linear level the darkest content is mapped to (0 = pure black)
    toe: float = 0.02
    knee: float = 0.7
    method: str = "veil"       # veil = one haze level per frame (surf); dark-channel = per pixel
    omega: float = 0.85        # dark-channel: fraction of the haze removed
    dcp_radius: int = 32       # dark-channel: guided-filter radius at 960x540 (larger = smoother veil)
    dcp_eps: float = 1e-3      # dark-channel: guided-filter eps (larger = veil ignores more texture)
    dehaze: bool = True
    dither: bool = True
    fusion: fusion.FusionConfig = field(default_factory=fusion.FusionConfig)


def grade_params(analysis, idx, st):
    """(far veil, near veil, white) actually applied to frame idx, in linear RGB.

    The measured dark anchor is not pure black in the scene (shadowed water still reflects
    a few percent), so it is mapped to black_level rather than 0: solve
    (anchor - veil) / (white - veil) = black_level for the veil."""
    w = analysis["white"][idx].copy()
    if st.warmth:  # keep part of the original cast instead of neutralising it
        neutral = np.full(3, float(w @ colour.LUMA))
        w = neutral * st.warmth + w * (1 - st.warmth)
    b = st.black_level
    veils = [np.maximum((analysis[k][idx] - b * w) / (1 - b), 0) * st.strength for k in ("veil", "veil_near")]
    return veils[0], veils[1], w


class Grader:
    """GPU stage for one frame. Caches the colour tables while the veil is unchanged."""

    def __init__(self, analysis, st):
        self.analysis, self.st, self.key = analysis, st, None
        self.lut = self.lut_near = self.ramp = None
        self.dcp = None
        if st.method == "dark-channel":
            self.dcp = darkchannel.DarkChannel(analysis["airlight"], DEV, st.omega, radius=st.dcp_radius,
                                               eps=st.dcp_eps)

    def _luts(self, i, height):
        st = self.st
        v, vn, w = grade_params(self.analysis, i, st)
        key = (tuple(v), tuple(vn), tuple(w))
        if key != self.key:
            self.key = key
            self.lut = colour.build_lut(v, w, st.exposure, st.toe, st.knee, DEV)
            two = st.near_zone > 0 and float((v - vn) @ colour.LUMA) > 0.01 * float(w @ colour.LUMA)
            self.lut_near = colour.build_lut(vn, w, st.exposure, st.toe, st.knee, DEV) if two else None
        if self.ramp is None and st.near_zone > 0:
            rows = max(1, int(height * st.near_zone))
            t = (torch.arange(rows, device=DEV, dtype=torch.float32) + 1) / rows
            self.ramp = (t * t * (3 - 2 * t)).view(1, 1, rows, 1)      # smoothstep, 0 -> 1 going down
        return self.lut, self.lut_near, self.ramp

    @torch.no_grad()
    def __call__(self, i, ref_y, luma_neighbours, uv, want_rgb=False):
        st = self.st
        y = fusion.fuse_luma(ref_y, luma_neighbours, st.fusion)
        H, W = y.shape[-2:]
        uv = torch.from_numpy(uv).to(DEV).permute(2, 0, 1)[None]
        rgb = colour.ycc_to_rgb(y, colour.upsample_chroma(uv, H, W))
        if st.dehaze and self.dcp is not None:
            rgb = self.dcp(rgb)
        elif st.dehaze:
            rgb = colour.apply_lut(rgb, *self._luts(i, H))
        if want_rgb:
            return rgb[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy()
        return colour.to_yuv422p10(rgb, st.dither).cpu().numpy()


def run(src, info, analysis, st, start, end, sink, want_rgb=False):
    """Process frames [start, end) in order, calling sink(index, result) for each."""
    fc = st.fusion
    fc.y_lo, fc.y_hi = analysis["y_lo"], analysis["y_hi"]
    R, n = fc.radius, info["frames"]
    r0, r1 = max(0, start - R), min(n, end + R)
    grade = Grader(analysis, st)

    decoded = queue.Queue(maxsize=4)

    def decode():
        try:
            for idx, y8, u8, v8 in Reader(src, info, r0, r1 - r0):
                decoded.put((idx, fusion.make_frame(y8, u8, v8, fc, DEV)))
        finally:
            decoded.put(None)

    threading.Thread(target=decode, daemon=True).start()

    frames, flows, jobs = {}, {}, {}
    nxt_job, nxt_out, last, eof = start, start, r0 - 1, False

    def flow_of(k, side):
        f = flows.get((k, side))
        return None if f is None else f.result()

    with ThreadPoolExecutor(4) as flow_pool, ThreadPoolExecutor(6) as chroma_pool:
        while nxt_out < end:
            # feed: decode ahead and hand work to the CPU pools
            while not eof and nxt_job - nxt_out < LOOKAHEAD and nxt_job < end:
                item = decoded.get()
                if item is None:
                    eof = True
                    break
                last, fr = item
                frames[last] = fr
                if R and last - 1 in frames:
                    flows[(last - 1, 1)] = flow_pool.submit(fusion.flow_cpu, frames[last - 1].g8, fr.g8)
                    flows[(last, -1)] = flow_pool.submit(fusion.flow_cpu, fr.g8, frames[last - 1].g8)
                while nxt_job < end and (nxt_job + R <= last or last == r1 - 1):
                    if R:
                        jobs[nxt_job] = chroma_pool.submit(fusion.fuse_chroma, nxt_job, dict(frames), flow_of, fc)
                    nxt_job += 1
            # GPU stage for the next frame in order
            i = nxt_out
            uv, lf = jobs.pop(i).result() if R else (frames[i].uv, {})
            nb = [(frames[i + d].y, f) for d, f in lf.items()]
            sink(i, grade(i, frames[i].y, nb, uv, want_rgb))
            nxt_out += 1
            for k in [k for k in frames if k < min(nxt_out - fc.luma_radius, nxt_job - R)]:
                del frames[k]
            for k in [k for k in flows if k[0] < nxt_job - R - 1]:
                del flows[k]


def render(src, dst, st, codec="hevc", quality=75, start=0, count=None, log=print):
    t_all = time.time()
    info = probe(src)
    end = info["frames"] if count is None else min(info["frames"], start + count)
    log(f"{os.path.basename(src)}: {info['width']}x{info['height']} @ {float(info['fps']):.2f} fps, "
        f"{info['frames']} frames, device {DEV.type}")
    analysis = veil.analyse(src, info, st.black_pct, st.veil_window, st.near_zone)
    if st.dehaze and st.method == "dark-channel":
        log(f"  dark channel: airlight {np.round(analysis['airlight'], 3).tolist()}  omega {st.omega}  "
            f"[{analysis['samples']} key frames]")
    elif st.dehaze:
        g = [grade_params(analysis, k, st) for k in (start, end - 1)]
        vl = np.array([grade_params(analysis, k, st)[0] @ colour.LUMA for k in range(start, end, 15)])
        wl = float(g[0][2] @ colour.LUMA)
        log(f"  veil {g[0][0] @ colour.LUMA:.3f} -> {g[1][0] @ colour.LUMA:.3f} (range {vl.min():.3f}-{vl.max():.3f})  "
            f"white {wl:.3f}  contrast gain x{st.exposure / (wl - vl.min()):.2f}-{st.exposure / (wl - vl.max()):.2f}  "
            f"[{analysis['samples']} key frames]")
    with open(os.path.splitext(dst)[0] + ".json", "w") as f:
        json.dump(dict(source=os.path.abspath(src), strength=st.strength, exposure=st.exposure,
                       warmth=st.warmth, veil_window=st.veil_window, black_pct=st.black_pct,
                       near_zone=st.near_zone, black_level=st.black_level, method=st.method, omega=st.omega,
                       dcp_radius=st.dcp_radius, dcp_eps=st.dcp_eps,
                       airlight=list(map(float, analysis["airlight"])),
                       luma_radius=st.fusion.luma_radius, chroma_radius=st.fusion.chroma_radius,
                       white=list(map(float, analysis["white"][start])),
                       veil_every_30_frames=[list(map(float, v)) for v in analysis["veil"][start:end:30]]),
                  f, indent=1)

    out = Writer(dst, info, src, codec, start, None if (start == 0 and end == info["frames"]) else end - start,
                 quality)
    wq = queue.Queue(maxsize=4)

    def write():
        while (buf := wq.get()) is not None:
            out.write(buf)

    wt = threading.Thread(target=write)
    wt.start()
    t0, total = time.time(), end - start

    def sink(i, arr):
        wq.put(arr.data)
        done = i - start + 1
        if done % 30 == 0 or done == total:
            sys.stdout.write(f"\r  frame {done}/{total}  {done / (time.time() - t0):.1f} fps ")
            sys.stdout.flush()

    try:
        run(src, info, analysis, st, start, end, sink)
    finally:
        wq.put(None)
        wt.join()
        out.close()
    log(f"\n  wrote {dst}  ({os.path.getsize(dst) / 1e6:.0f} MB) in {time.time() - t_all:.0f}s")
