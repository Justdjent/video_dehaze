"""Dehaze hazy surf clips.

  python -m dehaze render CLIP.MP4 [CLIP2.MP4 ...]     -> output/<name>_dehazed.mov
  python -m dehaze still  CLIP.MP4 FRAME OUT.png       -> one frame as 16-bit PNG
"""
import argparse
import os

import numpy as np

from . import pipeline
from .video import probe


def settings_from(a):
    st = pipeline.Settings(strength=a.strength, exposure=a.exposure, warmth=a.warmth,
                           black_pct=a.black_pct, veil_window=a.veil_window, near_zone=a.near_zone, black_level=a.black_level,
                           method=a.method, omega=a.omega, dcp_radius=a.dcp_radius, dcp_eps=a.dcp_eps,
                           dehaze=not a.no_dehaze, dither=not a.no_dither)
    st.fusion.luma_radius = 0 if a.no_fusion else a.luma_radius
    st.fusion.chroma_radius = 0 if a.no_fusion else a.chroma_radius
    st.fusion.tau_y, st.fusion.tau_c, st.fusion.flow_scale = a.tau_y, a.tau_c, a.flow_scale
    return st


def add_common(p):
    p.add_argument("--method", choices=["veil", "dark-channel"], default="veil",
                   help="veil = one haze level per frame, for distant subjects (default); dark-channel = "
                        "per-pixel haze, for a near or dark subject in front of a hazy background")
    p.add_argument("--omega", type=float, default=0.85, help="dark-channel: fraction of the haze removed (default 0.85)")
    p.add_argument("--dcp-radius", type=int, default=32, help="dark-channel: veil smoothing radius at 960x540")
    p.add_argument("--dcp-eps", type=float, default=1e-3, help="dark-channel: guided-filter eps")
    p.add_argument("--strength", type=float, default=1.0, help="fraction of the haze veil removed (default 1.0)")
    p.add_argument("--exposure", type=float, default=0.9, help="brightness of foam whites, 0-1 (default 0.9)")
    p.add_argument("--warmth", type=float, default=0.0, help="0 = neutral whites, 1 = keep the warm backlit cast")
    p.add_argument("--black-pct", type=float, default=0.5, help="darkest %% of pixels that anchor the veil")
    p.add_argument("--veil-window", type=float, default=2.0,
                   help="seconds over which the haze level follows the clip (default 2; 0 = fixed per clip)")
    p.add_argument("--near-zone", type=float, default=0.25,
                   help="bottom fraction of the frame treated as foreground with its own haze level "
                        "(default 0.25; 0 = one haze level for the whole frame)")
    p.add_argument("--black-level", type=float, default=0.04,
                   help="how dark the darkest content is made, linear 0-1 (default 0.04; 0 = pure black)")
    p.add_argument("--luma-radius", type=int, default=2, help="frames each side fused into luma")
    p.add_argument("--chroma-radius", type=int, default=6, help="frames each side fused into chroma")
    p.add_argument("--tau-y", type=float, default=2.0, help="luma match tolerance (8-bit codes)")
    p.add_argument("--tau-c", type=float, default=3.0, help="chroma match tolerance (8-bit codes)")
    p.add_argument("--flow-scale", type=int, default=4, choices=[2, 4],
                   help="optical flow at 1/N resolution (default 4; 2 is slower, no measured gain)")
    p.add_argument("--no-fusion", action="store_true", help="skip temporal fusion")
    p.add_argument("--no-dehaze", action="store_true", help="skip dehazing (round-trip test)")
    p.add_argument("--no-dither", action="store_true")


def main():
    ap = argparse.ArgumentParser(prog="dehaze", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("render", help="dehaze clips to 10-bit 4:2:2 masters")
    r.add_argument("inputs", nargs="+")
    r.add_argument("-o", "--output", help="output file (single input) or directory; default output/")
    r.add_argument("--codec", choices=["hevc", "prores"], default="hevc",
                   help="hevc = 10-bit 4:2:2 HEVC (default); prores = ProRes 422 HQ, several times larger")
    r.add_argument("--quality", type=int, default=75, help="HEVC quality 1-100 (default 75, about 390 Mbps)")
    r.add_argument("--start", type=int, default=0, help="first frame")
    r.add_argument("--frames", type=int, help="number of frames (default: to the end)")
    add_common(r)

    s = sub.add_parser("still", help="render one frame to a 16-bit PNG for inspection")
    s.add_argument("input"); s.add_argument("frame", type=int); s.add_argument("output")
    s.add_argument("--crop", help="x,y,w,h in source pixels")
    add_common(s)

    a = ap.parse_args()
    st = settings_from(a)
    if a.cmd == "render":
        for src in a.inputs:
            name = os.path.splitext(os.path.basename(src))[0] + "_dehazed.mov"
            if a.output and len(a.inputs) == 1 and not os.path.isdir(a.output):
                dst = a.output
            else:
                dst = os.path.join(a.output or "output", name)
            os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
            pipeline.render(src, dst, st, a.codec, a.quality, a.start, a.frames)
    else:
        import cv2
        info = probe(a.input)
        from . import veil
        an = veil.analyse(a.input, info, st.black_pct, st.veil_window, st.near_zone)

        def sink(i, rgb):
            img = (rgb[..., ::-1] * 65535 + 0.5).astype(np.uint16)
            if a.crop:
                x, y, w, h = map(int, a.crop.split(","))
                img = img[y:y + h, x:x + w]
            cv2.imwrite(a.output, img)
            print("wrote", a.output)

        pipeline.run(a.input, info, an, st, a.frame, a.frame + 1, sink, want_rgb=True)


if __name__ == "__main__":
    main()
