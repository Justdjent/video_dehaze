# Dehazing plan for hazy telephoto surf clips

Status: phases 0 to 4 are built and all three clips are rendered; see [README.md](README.md) for how to run it. Phase 5 (benchmark against learned models and Resolve) has not been done.

What changed from this plan during the build:

- **Veil follows the clip instead of a smooth surface.** The per-tile surface in the plan could not be estimated reliably. The first build used one veil per clip, which left the ends of clips hazy: across a batch of 39 clips the haze level changes by up to 95% within a shot as the camera pans. The veil is now a smooth curve over time, with a separate, lower value for the nearest strip of the frame (beach, spectators).
- **HEVC master instead of ProRes.** Disk space was limited and ProRes HQ would need about 8 GB. The default is 10-bit 4:2:2 HEVC at roughly 400 to 480 Mbps; `--codec prores` is available.
- **GPU pipeline.** The first CPU version ran at 1 frame per second. The final one runs luma fusion and colour on the GPU, chroma fusion on CPU threads and encoding on the hardware encoder, at about 11 frames per second.
- **Flow chaining.** Optical flow is computed between adjacent frames at quarter resolution and chained, which measured the same noise and detail as direct full-accuracy flow.

The rest of this document is the original plan.

## Recommendation

Build a physics-based pipeline in linear light, in three parts:

1. Decode the camera files without the clipping that a default conversion applies.
2. Fuse neighbouring frames with motion compensation to clean chroma blocking and grain before any contrast gain.
3. Subtract a smooth, slowly varying haze veil and re-expand contrast in float, then encode a 10-bit master.

Learned dehazers are used only as benchmarks, not as the production path. None of the ones with public weights is built for 4K real marine haze, and the generative ones invent texture.

"Without quality loss" has a hard limit worth stating up front. The source is 8-bit 4:2:0 and the haze squeezes the picture into a fraction of that range, so removing the haze multiplies whatever noise and compression error is in the file. The plan keeps every real detail, adds nothing invented, and uses the 60 fps redundancy to win back precision. It cannot recreate tonal precision the camera never recorded.

## What the data says

All three clips: Sony A7C II, FE 200-600mm, f/8, 1/1024 s, ISO 125, S-Cinetone, Rec.709, 3840x2160 at 59.94p, H.264 High 8-bit 4:2:0 at 150 Mbps.

| | C9687 | C9701 | C9720 |
|---|---|---|---|
| Length | 12.5 s, 750 frames | 13.5 s, 810 frames | 17.5 s, 1050 frames |
| Luma codes in use (of 220 nominal) | 162 | 92 to 130 | 145 |
| Black level (1st percentile luma, 0-1) | 0.37 to 0.55 | 0.68 to 0.78 | 0.51 to 0.61 |
| Haze veil floor (linear light, 0-1) | 0.16 to 0.41 | 0.48 to 0.61 | 0.28 to 0.46 |
| Camera pan, median px/frame at 4K | 10.3 (max 62) | 11.7 (max 40) | 4.6 (max 18) |
| Total pan across clip | 7740 px | 8218 px | 615 px |
| Pixels above nominal white (Y > 235) | 0.01% | 1.5% to 10.9% | 0.06% |
| Pixels truly clipped (Y ≥ 254) | 0.002% | 0.2% to 0.5% | 0.01% |

Findings that shape the design:

- **The haze is mostly a uniform additive veil.** The veil floor varies only 1.3x to 2.6x across a frame, and part of that spread is whitewater with no dark pixels to measure from. A smooth low-order veil model fits; a detailed per-pixel transmission map is not needed.
- **The veil is warm, not grey.** Airlight is R > G > B in every clip (for example 0.91 / 0.86 / 0.81), which is backlit sun scatter. Per-channel removal is required.
- **The veil changes during a clip.** In C9687 the black level rises from 0.37 to 0.55 as the camera pans, so one fixed airlight per clip is not enough. It must follow time or pan position, smoothly.
- **C9701's highlights are mostly recoverable.** Up to 10.9% of pixels sit above nominal white, but only 0.5% are truly clipped. A default 8-bit RGB conversion throws that range away: my first naive conversion reported 21% clipped on the same frame.
- **Chroma is very coarse.** U and V each span only about 20 code values. This is the source of the blotches below.
- **Frames are sharp.** 1/1024 s shutter means no motion blur, so neighbouring frames can be aligned and fused.

## What the experiments showed

Comparison images are in [analysis/](analysis/).

| Test | Result |
|---|---|
| Global per-channel veil subtraction in linear light | Large, natural-looking improvement on all three clips; blue-grey water colour returns. See [C9701_baselines.jpg](analysis/C9701_baselines.jpg). |
| Dark channel prior with guided filter | Fails. Whitewater breaks the prior and the airlight is taken from near-clipped foam, so the output stays warm and hazy. |
| CLAHE | Not pursued; local tiles amplify noise and shimmer under motion. |
| Artifact check at 1:1 after veil subtraction | High-frequency noise rises 2.7x in luma and 3.0x to 3.5x in chroma. 16x16 chroma macroblocks become clearly visible. |
| Motion-compensated fusion of 13 frames before the gain | Chroma noise falls 42% to 54% and the macroblocks disappear. See [C9701_artifacts_vs_temporal_fusion.png](analysis/C9701_artifacts_vs_temporal_fusion.png). |

Two problems remain open after these tests:

- **Fusion softness.** Laplacian variance fell 69% with 13-frame fusion. Most of that is noise, but I have not separated noise from real foam texture, so luma needs a shorter window than chroma.
- **Crushed shadows.** The global baseline makes the wave face in C9701 too dark. The tone curve needs a toe.

## Approaches surveyed

The survey was done by a research agent from papers and repositories. Nothing in this table was run here.

| Approach | Verdict for this footage |
|---|---|
| Physics-based veil model in linear float | **Production path.** No invented detail, no flicker by construction, full 4K on the M1 Max. |
| Kim et al. 2013, optimized contrast enhancement | Borrow its transmission cost: it trades contrast against clipping instead of using the dark channel, so foam is safe. |
| Chen et al. 2016, gradient residual minimization | Borrow the principle: only amplify gradients already present, so blocking is not boosted. Too slow to use directly. |
| CoA (CVPR 2025), CORUN+ (NeurIPS 2024) | Benchmark. Non-generative single-image models. Run at 1080p or below and use only as a haze estimator. |
| MAP-Net (CVPR 2023) | Benchmark on a cloud GPU. The only video model with open weights and no custom CUDA ops; reported to soften texture. |
| DaVinci Resolve Studio Dehaze | Commercial reference, if you have a licence. |
| LiBrA-Net (NeurIPS 2026) | Best architectural fit for 4K, but no weights released. Watch only. |
| RIDCP, IPC-Dehaze, diffusion dehazers, SeedVR2 | Excluded. Generative, resolution-capped, and they re-synthesise texture. |
| Neural deflicker post-passes | Excluded. They downscale or need per-video training; flicker is prevented at the source instead. |

## Pipeline design

1. **Decode.** Read native YUV 4:2:0 into float32, keeping values above nominal white. Upsample chroma with correct siting, apply the BT.709 matrix, and linearise.
2. **Motion estimation.** Global pan from phase correlation plus dense optical flow, computed on contrast-normalised frames because the hazy originals are too flat for reliable flow.
3. **Temporal fusion.** Robustly weighted, motion-compensated averaging. Chroma gets a long window (about ±6 frames), luma a short one (about ±2), and pixels that fail alignment fall back to the single frame.
4. **Veil estimation.** At 1/8 resolution, per channel:
   - mask out whitewater (bright, unsaturated, textured);
   - fit a smooth surface to the dark percentiles of what remains;
   - choose strength with a contrast-versus-clipping cost;
   - smooth over time in pan-compensated coordinates.
5. **Recovery.** `J = (I − veil) / t` in linear float, with a floor on `t` so gain never exceeds what the cleaned signal supports. Keep 5% to 10% of the haze for natural depth.
6. **Tone and colour.** Soft shoulder for the recovered highlights, a toe for the wave faces, and a white balance target (see open decisions). No sharpening.
7. **Encode.** Dither from float to 10-bit. ProRes 422 HQ master, 10-bit HEVC delivery copy, original PCM audio and timecode copied through.

## Phases

| Phase | Work | Done when |
|---|---|---|
| 0 | Data audit, baselines, survey | Complete |
| 1 | Decode, linearise, encode; no processing | Round trip is visually identical and super-whites survive |
| 2 | Veil estimator with temporal smoothing, on 1080p proxies | All three clips dehaze with no visible flicker or pumping during pans |
| 3 | Temporal fusion module | Post-gain noise is at or below the source's level and foam texture is intact at 1:1 |
| 4 | Full 4K pipeline and speed work | All 2610 frames render on the M1 Max |
| 5 | Benchmark against CoA or CORUN+, MAP-Net and Resolve; final renders | You pick the winner from side-by-side crops |

## How quality will be judged

No metric is trustworthy alone for dehazing, so side-by-side 1:1 crops of foam, surfer and flat water are the final judge. Supporting numbers:

- **Haze removed:** FADE fog density and black-level statistics.
- **Detail kept:** gradient energy of the output against the source in masked texture regions.
- **Artifacts:** gradient energy on the 16-pixel macroblock grid, chroma high-pass noise, and CAMBI for banding.
- **Temporal stability:** per-frame luma percentiles over time for flicker, and flow-warped frame difference reported relative to the source clip's own value.

## Risks

- **S-Cinetone has no published formula.** I will compare Rec.709 inverse, a 2.4 gamma and a measured curve, and pick the one that leaves the least colour cast after veil subtraction.
- **Optical flow on chaotic whitewater is unreliable.** The robust weights limit damage, but fusion will help flat water and wave faces more than foam.
- **Spray plumes are real scene content, not haze.** The smooth veil model leaves them alone; a learned model may try to remove them.
- **Render time is unknown.** Nothing has been timed at 4K yet.

## Decisions for you

- **Colour intent.** Neutral, with blue-grey water as in baseline A, or keep some of the warm backlit mood. Default: neutral with a strength control.
- **Deliverable.** Default: ProRes 422 HQ master plus a 10-bit HEVC copy.
- **Cloud GPU.** Needed only for the MAP-Net benchmark in phase 5. Default: skip unless the physics pipeline disappoints.
- **Resolve Studio.** Tell me if you have it and I will include it as a reference.
