# Surf clip dehazer

Removes atmospheric haze from hazy telephoto surf clips without inventing detail. Physics-based, runs on the Mac's GPU, about 10 frames per second at 4K.

## Run it

```bash
./.venv/bin/python -m dehaze render clip1.MP4 clip2.MP4
```

Each clip is written to `output/<name>_dehazed.mov`: 10-bit 4:2:2 HEVC at roughly 400 to 480 Mbps, original audio copied through. Use `-o` to choose another folder or file name. A small `.json` beside each output records the settings used.

To set up the environment on another machine:

```bash
python3 -m venv .venv && ./.venv/bin/pip install -r requirements.txt
```

It needs `ffmpeg` on the path and an Apple Silicon Mac (hardware HEVC encoder, Metal GPU). Input must be 8-bit 4:2:0 H.264.

## Adjusting the look

| Option | Default | What it does |
|---|---|---|
| `--method dark-channel` | `veil` | Per-pixel haze (dark channel prior, guided filter, GPU) instead of one level per frame. Use it when a near, dark subject sits in front of a hazy background (e.g. a cormorant on a lake): the default would read the haze off the dark subject as zero and remove nothing. Tuned with `--omega` (default 0.85, fraction removed), `--dcp-radius` and `--dcp-eps` (veil smoothness). |
| `--strength` | 1.0 | Fraction of the haze removed. 0.9 leaves a little atmosphere. |
| `--black-level` | 0.04 | How dark the darkest content is made. 0 gives pure black and more punch; 0.08 is gentler. |
| `--warmth` | 0.0 | 0 gives neutral white foam; 1 keeps the original warm backlit cast. |
| `--exposure` | 0.9 | Brightness of foam whites. |
| `--veil-window` | 2 | Seconds over which the haze level follows the clip. 0 fixes one level per clip. |
| `--near-zone` | 0.25 | Bottom fraction of the frame treated as foreground with its own haze level. 0 turns it off. |
| `--quality` | 75 | HEVC quality, 1 to 100. 65 halves the file size; 85 doubles it. |
| `--codec prores` | off | ProRes 422 HQ instead of HEVC. Several times larger. |
| `--start N --frames M` | whole clip | Render part of a clip. |

To preview one frame as a 16-bit PNG without rendering the clip:

```bash
./.venv/bin/python -m dehaze still clip1.MP4 405 preview.png
```

## How it works

1. **Decode** the native 8-bit 4:2:0 planes with nothing clipped, so highlights above nominal white survive.
2. **Analyse** the clip's key frames. The haze veil comes from the darkest scene content and the white level from bright foam. The veil follows the clip as a smooth curve, because panning changes how much haze is in front of the lens. The bottom strip of the frame (beach, people) gets its own lower veil, since it sits in front of most of the haze.
3. **Fuse** each frame with its motion-aligned neighbours before any contrast gain: 13 frames for chroma, 5 for luma. This cancels the compression blocks and grain that dehazing would otherwise amplify. Pixels that fail to align fall back to the single source frame.
4. **Dehaze** in linear light, per channel: subtract the veil, rescale to the white level, then a soft toe and shoulder.
5. **Encode** to 10-bit with dither, so the stretched tones do not band.

## Files

| File | Role |
|---|---|
| [dehaze/veil.py](dehaze/veil.py) | Haze veil and white level estimation |
| [dehaze/fusion.py](dehaze/fusion.py) | Optical flow, chroma fusion (CPU), luma fusion (GPU) |
| [dehaze/colour.py](dehaze/colour.py) | Colour conversion, dehaze curve, 10-bit output |
| [dehaze/pipeline.py](dehaze/pipeline.py) | Threaded render loop |
| [dehaze/video.py](dehaze/video.py) | ffmpeg reader and writer |
| [DEHAZE_PLAN.md](DEHAZE_PLAN.md) | Data audit, experiments and method survey behind the design |

## Known limits

- Within the upper part of the frame the veil is uniform. Water far behind the wave stays hazier than the subject; that is real depth, and recovering it would need gains the 8-bit source cannot support.
- The veil is measured from the darkest content in shot. When something dark enters or leaves, the black level drifts over a second or two.
- Chaotic whitewater cannot be aligned between frames, so it gets less noise reduction than smooth water. It is never smeared.
- S-Cinetone has no published formula; the Rec.709 curve is used to linearise. Tones that are not changed round-trip exactly.
- The first and last six frames of a clip have fewer neighbours and are slightly noisier.
