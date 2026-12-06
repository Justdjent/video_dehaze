"""ffmpeg plumbing: probe, raw 8-bit 4:2:0 reader, hardware 10-bit 4:2:2 writer."""
import json
import subprocess
from fractions import Fraction

import numpy as np


def probe(path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height,r_frame_rate,pix_fmt:packet=pts,flags", "-of", "json", path],
        check=True, capture_output=True, text=True).stdout
    j = json.loads(out)
    s = j["streams"][0]
    if s["pix_fmt"] != "yuv420p":
        raise SystemExit(f"{path}: expected 8-bit 4:2:0 (yuv420p), got {s['pix_fmt']}")
    pk = sorted(j["packets"], key=lambda p: int(p["pts"]))
    return dict(width=s["width"], height=s["height"], fps=Fraction(s["r_frame_rate"]), frames=len(pk),
                keyframes=[i for i, p in enumerate(pk) if "K" in p["flags"]])


class Reader:
    """Yields (index, Y, U, V) uint8 planes straight from the decoder, no colour conversion.
    keyframes_only decodes just the I-frames (about two per second), which is ~30x faster."""

    def __init__(self, path, info, start=0, count=None, scale=None, keyframes_only=False):
        self.w, self.h = scale or (info["width"], info["height"])
        if keyframes_only:
            self.indices = list(info["keyframes"])
        else:
            count = info["frames"] - start if count is None else count
            self.indices = list(range(start, start + count))
        cmd = ["ffmpeg", "-v", "fatal" if keyframes_only else "error"]
        if keyframes_only:
            cmd += ["-skip_frame", "nokey"]
        elif start:
            cmd += ["-ss", f"{float((start - Fraction(1, 2)) / info['fps']):.6f}"]
        cmd += ["-i", path, "-map", "0:v:0", "-frames:v", str(len(self.indices))]
        if scale:
            cmd += ["-vf", f"scale={self.w}:{self.h}:flags=area"]
        # passthrough: never let ffmpeg duplicate or drop a frame to "fix" timestamps
        cmd += ["-fps_mode", "passthrough", "-pix_fmt", "yuv420p", "-f", "rawvideo", "-"]
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=0)

    def __iter__(self):
        w, h = self.w, self.h
        n_y, n_c = w * h, (w // 2) * (h // 2)
        size = n_y + 2 * n_c
        for idx in self.indices:
            buf = bytearray(size)
            view, got = memoryview(buf), 0
            while got < size:
                k = self.proc.stdout.readinto(view[got:])
                if not k:
                    break
                got += k
            if got < size:
                break
            a = np.frombuffer(buf, np.uint8)
            yield (idx, a[:n_y].reshape(h, w),
                   a[n_y:n_y + n_c].reshape(h // 2, w // 2), a[n_y + n_c:].reshape(h // 2, w // 2))
        self.proc.stdout.close()
        self.proc.wait()


class Writer:
    """Takes planar yuv422p10le frames and encodes a 10-bit 4:2:2 master on the hardware
    encoder, copying the source audio and metadata."""

    def __init__(self, path, info, source, codec="hevc", start=0, count=None, quality=75):
        w, h, fps = info["width"], info["height"], info["fps"]
        tags = ["-color_range", "tv", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709"]
        cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "yuv422p10le",
               "-s", f"{w}x{h}", "-r", f"{fps.numerator}/{fps.denominator}", *tags, "-i", "-"]
        if start:
            cmd += ["-ss", f"{float(start / fps):.6f}"]
        if count is not None:  # partial render: take the matching stretch of audio
            cmd += ["-t", f"{float(count / fps):.6f}"]
        cmd += ["-i", source, "-map", "0:v", "-map", "1:a?", "-map_metadata", "1"]
        if codec == "prores":
            cmd += ["-c:v", "prores_videotoolbox", "-profile:v", "hq", "-pix_fmt", "p210le"]
        elif codec == "hevc":
            cmd += ["-c:v", "hevc_videotoolbox", "-profile:v", "main42210", "-pix_fmt", "p210le",
                    "-q:v", str(quality), "-tag:v", "hvc1"]
        else:
            raise ValueError(codec)
        cmd += [*tags, "-c:a", "copy", path]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    def write(self, frame_bytes):
        self.proc.stdin.write(frame_bytes)

    def close(self):
        self.proc.stdin.close()
        if self.proc.wait() != 0:
            raise RuntimeError("ffmpeg encoder failed")
