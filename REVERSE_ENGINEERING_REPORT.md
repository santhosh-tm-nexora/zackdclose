# Reverse Engineering Report: Tornado Reference vs Recreated Outputs

**Scope:** Offline, read-only forensic comparison of the original tornado reference video against three recreated MP4 outputs in `D:\3d\`, plus existing baselines in `D:\zackdclose\runs\tornado-frame-verification\comparison.json` and `D:\zackdclose\runs\tornado-verification-1218\`.  
**Artifacts produced:** [runs/tornado-reverse-eng/](file:///D:/zackdclose/runs/tornado-reverse-eng/) (`metadata.json`, `metrics.json`, `segment_boundaries.json`, `analyze.py`, and 5 annotated visual sheets).  
**Safety / Isolation:** Zero API calls, zero uploads, zero media generation, zero modifications to pipeline source files.

> **Epistemic Boundary:** Exported MP4 files **cannot** reveal exact original API payloads, request JSONs, clip-by-clip call boundaries, seeds, or prompts. Every claim below is explicitly separated into **(1) Confirmed Creator Facts**, **(2) Measurable CV Findings**, **(3) Hypotheses & Inferred Methodology**, and **(4) Unconfirmed Details**.

---

## 1. Confirmed Creator Facts (Approach A)

Confirmed directly from the creator:
- **Model:** Gemini Omni 1.2 Flash was used.
- **Image-only extraction:** Frames were extracted from the original reference video.
- **Multimodal analysis & prompting:** Gemini Omni performed multimodal visual analysis on extracted frames and generated detailed motion/animation prompts.
- **Generation conditioning:** Extracted reference images were supplied as image references for video generation.
- **Explicitly NOT used:**
  - **NO** motion reference video clips were supplied.
  - **NO** direct video-to-video editing was performed.

---

## 2. Measurable CV & Forensic Findings

All measurements were executed locally using `ffprobe`, `ffmpeg`, OpenCV (`cv2`), NumPy, and Pillow across full decoded timelines (nearest-timestamp alignment covering all 865 frames of `tornado_clone_3d.mp4` at 24 fps against 1,086 frames of the 29.97 fps original). Optical-flow values represent **2D screen-motion estimates** (normalized to `px/s` at `1080px` frame width), not exact 3D camera coordinates.

### 2.1 Container, Codec, Frame Count & Stream-Identity Metadata

Source: [metadata.json](file:///D:/zackdclose/runs/tornado-reverse-eng/metadata.json)

| File | Size (bytes) | Duration (s) | Resolution | FPS (r / avg) | `nb_frames` / Decoded | Video Codec / Bitrate | Video Stream MD5 | Audio Codec / Rate / Bitrate | Audio Stream MD5 | Container Start |
|---|---:|---:|---|---|---:|---|---|---|---|---:|
| `What Makes Tornadoes So Dangerous 😱_1080p.mp4` | 19,928,515 | 36.2928 | 1080×1920 | `30000/1001` / `30000/1001` | 1086 / **1086** | H.264 High L4.0, bt709, 4.26 Mbps | `0d5f016a9c9ccfa5bdae9e21d56edf97` | AAC LC 44.1 kHz stereo, 128 kbps | `e166e969b99060f601f788ea0cd7292d` | 0.000s |
| `tornado_clone_3d.mp4` | 61,514,137 | 36.0417 | 1080×1920 | `24/1` / `24/1` | 865 / **865** | H.264 High L4.0 (`Lavc63.1.102 libx264`), 13.45 Mbps | **`28d5de62b734c72064df6e343e9b40a0`** | AAC LC 48 kHz stereo, 197 kbps (tag: `name="AI Clone"`) | `339c18e44a83d19132a785c24289db31` | 0.000s |
| `tornado_clone_3d_edit.mp4` | 62,063,519 | 36.0480 | 1080×1920 | `24/1` / `865/36` (24.0278) | 865 / **864** | H.264 High L4.0, 13.47 Mbps | **`28d5de62b734c72064df6e343e9b40a0`** | MP3 48 kHz stereo, 320 kbps | `dac9d62fe6ac7d1d5a14c99668581c54` | 0.083s (`pts=1992`) |
| `tornado_final_mixed.mp4` | 61,170,875 | 36.0417 | 1080×1920 | `24/1` / `24/1` | 865 / **865** | H.264 High L4.0 (`Lavc63.1.102 libx264`), 13.45 Mbps | **`28d5de62b734c72064df6e343e9b40a0`** | AAC LC 48 kHz stereo, 121 kbps | `f3ea29091a8d0e109dfed86fc3df6cc9` | 0.000s |

**Key forensic finding (bit-identical video stream):**
- All three recreated files share the **exact same demuxed H.264 video bitstream MD5** (`28d5de62b734c72064df6e343e9b40a0`).
- Frame-by-frame pixel comparison confirms `tornado_clone_3d_edit.mp4` frames `0..863` match `tornado_clone_3d.mp4` frames `0..863` with **`offset_mae_vs_clone = 0.000000`** at offset `0` (and `0.0417–0.0760` at nonzero shifts). It is missing 1 decoded frame (`864` vs `865`) and carries a `0.083s` container start offset (`Lavf58.76.100`).
- Because the video bitstream is identical across all three recreations, full visual/motion analysis below uses `tornado_clone_3d.mp4` as the canonical recreated video stream. This also explains why baseline [comparison.json](file:///D:/zackdclose/runs/tornado-frame-verification/comparison.json) reported identical MAE (`0.18282`) for `tornado_clone_3d.mp4` and `tornado_final_mixed.mp4`, and a nearly identical value (`0.18302`) for `tornado_clone_3d_edit.mp4`.

### 2.2 Audio Envelope Comparison (100 ms RMS bins, 8 kHz mono)

Source: [metrics.json](file:///D:/zackdclose/runs/tornado-reverse-eng/metrics.json) (`audio_analysis`)

| File | Duration (s) | Peak (dBFS) | Mean RMS (dBFS) | P90 RMS (dBFS) | Silence `< -45 dBFS` (%) |
|---|---:|---:|---:|---:|---:|
| `original` | 36.2929 | +2.29 | -15.89 | -10.23 | 0.28% |
| `clone_3d` | 36.0400 | -0.15 | -41.23 | -11.74 | 23.61% |
| `clone_3d_edit` | 36.0480 | -4.14 | -42.49 | -28.01 | 19.17% |
| `final_mixed` | 36.0400 | +0.44 | -26.75 | -11.68 | 8.89% |

**RMS envelope Pearson correlations:**
- `clone_3d` vs `final_mixed`: **`0.9949`** (same primary dynamic envelope; `final_mixed` raises mean RMS by `+14.48 dB` and fills silent gaps from `23.61%` down to `8.89%`).
- `original` vs `clone_3d`: **`0.1607`**; `original` vs `clone_3d_edit`: **`0.0784`**; `original` vs `final_mixed`: **`0.1653`**.
- `clone_3d` vs `clone_3d_edit`: **`0.1530`**; `clone_3d_edit` vs `final_mixed`: **`0.2282`**.

### 2.3 Frame-Level Visual Similarity (865 Aligned Frames @ 180×320)

Source: [metrics.json](file:///D:/zackdclose/runs/tornado-reverse-eng/metrics.json) (`visual_similarity`)  
Baseline cross-check: 144 uniform samples give MAE **`0.18647`**, closely matching [comparison.json](file:///D:/zackdclose/runs/tornado-frame-verification/comparison.json) **`0.18282`** (small `0.00365` delta from resampling/interpolation differences).

| Metric | Mean | Median | Std | Min | P10 | P90 | Max |
|---|---:|---:|---:|---:|---:|---:|---:|
| MAE (`0..1` RGB) | **0.18656** | 0.18790 | 0.06183 | 0.06037 | 0.10727 | 0.26216 | 0.37626 |
| MAE (`0..255` RGB) | 47.57 | 47.92 | 15.77 | 15.40 | 27.35 | 66.85 | 95.95 |
| RMSE (`0..1` RGB) | 0.24602 | 0.24648 | 0.07016 | 0.10617 | 0.15538 | 0.33864 | 0.44228 |
| PSNR (dB) | **12.56** | 12.16 | 2.66 | 7.09 | 9.41 | 16.17 | 19.48 |
| SSIM (11×11 Gaussian gray) | **0.3591** | 0.3485 | 0.1357 | 0.1370 | 0.2049 | 0.5073 | 0.7725 |
| Global pixel Pearson `r` | 0.2170 | 0.1828 | 0.2260 | -0.3537 | -0.0604 | 0.5359 | 0.7087 |
| HSV 2D (H-S) hist corr | **0.3356** | 0.2962 | 0.2007 | -0.0468 | 0.0931 | 0.6247 | 0.8551 |
| H-only hist corr | 0.5782 | 0.6029 | 0.2671 | -0.1314 | 0.1726 | 0.9457 | 0.9899 |
| S-only hist corr | 0.4031 | 0.4009 | 0.3578 | -0.3852 | -0.0663 | 0.8703 | 0.9827 |
| V-only hist corr | 0.5662 | 0.6471 | 0.2809 | -0.2890 | 0.1356 | 0.8565 | 0.9729 |

**Luminance, contrast, saturation & RGB color shifts (`clone − orig`, 0..255 scale):**
- **Luminance:** Original mean `79.94` (std `22.91`) vs Clone `92.45` (std `26.23`) → mean shift **`+12.50`** (median `+9.91`, range `-69.62` to `+89.81`). The recreation is systematically brighter.
- **Contrast (frame luma std):** Original mean `39.48` vs Clone `48.73` (`+9.25` higher global contrast on average).
- **Saturation:** Original mean `71.77` vs Clone `75.31` → mean shift **`+3.46`** (median `+0.26`, high variance std `23.61`).
- **RGB channel shift (`clone − orig`):** R **`+9.98`**, G **`+12.95`**, B **`+16.76`** → noticeably cooler/bluer tint overall relative to the warmer overcast original.

**Where recreation aligns closest vs diverges (3-second bins):**
- **Closest visual alignment:** `03–06s` (SSIM `0.4993`, MAE `0.1177`) and `06–09s` (SSIM `0.4814`, MAE `0.1126`, falling-man overhead grass shot — peaks at SSIM `0.7227` around `t=6.5s`).
- **Strongest visual divergence:** `21–24s` (MAE `0.2456`, SSIM `0.2647`, indoor/street transition), `30–33s` (MAE `0.2305`, SSIM `0.2700`, bright sky shift `dL=+34.8`), and **`33–36s`** (MAE `0.2208`, **SSIM `0.2033`**, lowest SSIM in the entire video).

### 2.4 Dense Farneback Optical Flow & Camera Motion Comparison

All consecutive frame pairs decoded at `180×320` (1,085 pairs original, 864 pairs clone); flow scaled to `px/s @ 1080px width`.

| Metric | Original Mean (Median / P90) | Clone Mean (Median / P90) | Ratio (Clone / Orig) |
|---|---:|---:|---:|
| Flow speed (`px/s`) | **678.2** (662.1 / 1148.2) | **372.7** (273.2 / 804.8) | **0.55×** (orig ~1.82× faster) |
| Foreground/peak P90 speed | 1551.9 (1535.4 / 2416.7) | 852.1 (642.7 / 1754.1) | 0.55× |
| Mean `dx` (pan proxy) | -34.4 (+10.2 / +285.5) | -3.7 (+16.9 / +198.1) | — |
| Mean `dy` (tilt proxy) | -70.7 (-44.7 / +260.3) | -8.7 (-1.0 / +172.2) | — |
| Radial divergence (zoom proxy) | +85.7 (+55.7 / +452.0) | +66.0 (+54.2 / +255.6) | 0.77× |

**Temporal correlation & lag search (`[-2.0s, +2.0s]`, positive lag = clone trails original):**

| Signal | Raw `lag=0` `r` | Smoothed 0.5s `lag=0` `r` | Smoothed Best Lag (s) | Smoothed Best `r` |
|---|---:|---:|---:|---:|
| Flow speed (energy) | 0.3016 | **0.4321** | -0.083s | **0.4420** |
| Radial divergence (zoom) | 0.1895 | **0.3101** | -0.125s | **0.3244** |
| Acceleration | -0.0210 | **0.2853** | -0.042s | **0.3001** |
| Vertical flow `dy` (tilt) | 0.1538 | 0.2125 | -0.250s | 0.2454 |
| Horizontal flow `dx` (pan) | 0.0636 | **0.0743** | +0.833s | 0.3538 |

- **2D camera direction cosine similarity** (when both frames move `> 20 px/s`, `n = 778` frames): mean **`0.0834`**, median **`0.1118`**, positive-direction agreement **`53.6%`** (near chance for exact vector angle).
- **Late-video motion collapse:** During `33–36s`, clone optical flow drops to **`80 px/s`** mean vs original **`500 px/s`** (**0.16×**).

### 2.5 Sharpness (Laplacian Variance) & ORB Feature Matching (2 Hz @ 540×960)

Across `73` sampled timestamps (`0.0s` to `36.0s`, step `0.5s`):
- **Laplacian variance (sharpness proxy):** Original mean **`754.1`** (median `598.2`, p10 `274.2`, p90 `1375.5`, max `2688.8`) vs Clone mean **`340.4`** (median `345.2`, p10 `179.1`, p90 `503.8`, max `832.4`). Ratio `clone/orig` mean **`0.601`** (median **`0.466`**). Temporal correlation across the timeline: **`r = 0.4356`** (blurrier/smoother textures and debris in the clone, but tracks relative scene complexity).
- **ORB feature matching (`nfeatures=1000`, Lowe ratio `0.75`, RANSAC `5.0px`):**
  - Good matches: mean **`19.2`**, median **`15.0`**, p90 `34.6`, max `64.0`.
  - RANSAC inliers: mean **`12.9`**, median **`9.0`**, p90 `28.8`, max `52.0`.
  - Frames with `>= 10` RANSAC inliers: **`36 / 73` (49.3%)**, indicating recognizable broad layout/composition preservation on roughly half of sampled moments despite full 3D re-synthesis. *(Caveat: ORB matches are sparse/noisy where geometry or camera viewpoint changes.)*

### 2.6 Scene Transitions, Discontinuities & The 0.5s / 1.0s Grid Finding

Source: [segment_boundaries.json](file:///D:/zackdclose/runs/tornado-reverse-eng/segment_boundaries.json)

- **Detected discontinuities (debounced `0.25s` min gap):**
  - **Original:** `10` total (`8` hard cuts, `2` jumps): `3.07s, 3.97s, 7.57s, 12.61s, 21.89s, 28.66s, 29.00s, 30.56s, 32.97s, 35.24s`.
  - **Clone 3D:** `25` total (`21` hard cuts, `4` jumps) — **2.5× more abrupt cuts/jumps than the original**.
- **Matched within `±0.6s` (`7` pairs):**
  - `3.07s ↔ 2.96s` (`Δ = -0.11s`)
  - `3.97s ↔ 3.50s` (`Δ = -0.47s`)
  - `12.61s ↔ 12.50s` (`Δ = -0.11s`, original uses a cross-dissolve while clone hard-cuts!)
  - `21.89s ↔ 22.00s` (`Δ = +0.11s`)
  - `28.66s ↔ 28.75s` (`Δ = +0.09s`)
  - `30.56s ↔ 30.21s` (`Δ = -0.36s`)
  - `32.97s ↔ 32.71s` (`Δ = -0.26s`)
- **Unmatched Original cuts (`3`):** `7.57s`, `29.00s`, `35.24s`.
- **Unmatched Clone-only jumps (`18`):** Notably `2.00s` (`z=43.0`), `5.00s` (`z=43.0`), `8.38s`, `8.71s`, `11.21s` (`z=72.5`, abrupt white-house → overhead grass cut!), `15.00s` (`z=32.0`), `16.50s` (`z=39.5`), `17.50s` (`z=34.1`), `19.00s` (`z=16.2`), `22.42s`, `23.00s` (`z=19.0`), `24.21s` (`z=45.5`), `24.63s` (`z=90.9`), `26.00s` (`z=41.2`), `27.00s` (`z=51.6`), `27.71s`, `28.00s` (`z=32.6`), `31.00s` (`z=27.7`).
- **Statistically extreme quantization of Clone cuts on exact 0.5s / 1.0s multiples (at 24 fps):**
  - **Exact `1.000s` (`frame % 24 == 0`):** **`10 / 25` (40.0%)** — `2.0, 5.0, 15.0, 19.0, 22.0, 23.0, 26.0, 27.0, 28.0, 31.0` — binomial **`p = 2.893 × 10⁻⁸`** vs random `1/24`!
  - **Exact `0.500s` (`frame % 12 == 0`):** **`14 / 25` (56.0%)** — adds `3.5, 12.5, 16.5, 17.5` — binomial **`p = 1.427 × 10⁻⁹`** vs random `1/12`!
  - By contrast, the original (29.97 fps) only lands within `±0.042s` of an integer second on `3 / 10` cuts (consistent with chance).
  - Visually verified in [contact_sheet_grid_jumps.png](file:///D:/zackdclose/runs/tornado-reverse-eng/contact_sheet_grid_jumps.png): every inspected mark (`5.0, 15.0, 16.5, 17.5, 19.0, 23.0, 26.0, 28.0, 31.0s`) is a **single-frame impulse hard cut** to a new camera angle/scene while the original continues smoothly!
- **Codec keyframe positions (`ffprobe -skip_frame nokey`):**
  - **Clone 3D:** `[0.0, 2.0, 7.5417, 11.2083, 15.0, 16.7083, 22.0417, 24.5, 27.0, 28.75, 31.0, 32.7083]`
  - **Original:** `[0.0, 3.2032, 7.5742, 8.9089, 11.7451, 18.7521, 21.7884, 25.9259, 28.9956, 31.3647, 35.2352]`
  - Notice strong alignment between `clone` I-frames and hard cuts at `2.0s`, `11.208s`, `15.0s`, `22.04s`, `27.0s`, `28.75s`, `31.0s`, and `32.708s`.
- **Relative style/exposure/sharpness seam peaks** (0.5s before/after step change in `clone − orig` luma/sat/RGB/sharpness): strongest jumps occur at `2.125s` (`dL=+42.6`), `8.375s` (`dL=+49.1, dS=-51.2`), `15.000s` (`dL=+30.1, d_lap_log=+0.999`), `22.500s` (`dL=-49.6`), `24.625s` (`dL=-42.5, dS=+36.2`), `27.833s` (`dL=+58.8, dS=-113.0`), and `30.333s` (`dL=+60.4`).
- **Comparison against existing baseline plan ([runs/tornado-verification-1218/](file:///D:/zackdclose/runs/tornado-verification-1218/)):**
  - Baseline `source_edit.json` placed cuts at `[0.0, 3.97, 12.88, 21.79, 22.92, 36.24]` and `generation_plan.json` used 3 takes (`[0–12.875s]`, `[12.875–21.792s]`, `[21.792–36.236s]`). Our analysis confirms those baseline 3-take groupings miss numerous real internal shot beats (e.g., `7.57s`, `28.66s`, `30.56s`, `32.97s`) and shows the actual clone has far finer shot-cut pacing (`25` discontinuities vs baseline `5` edit shots).

### 2.7 Visual Observations from Annotated Contact Sheets

- [contact_sheet_overview_part1.png](file:///D:/zackdclose/runs/tornado-reverse-eng/contact_sheet_overview_part1.png) (`0.5s–15.5s`)
- [contact_sheet_overview_part2.png](file:///D:/zackdclose/runs/tornado-reverse-eng/contact_sheet_overview_part2.png) (`18.5s–33.5s`)
- [contact_sheet_transitions.png](file:///D:/zackdclose/runs/tornado-reverse-eng/contact_sheet_transitions.png) (matched, clone-only, and orig-only cuts)
- [contact_sheet_grid_jumps.png](file:///D:/zackdclose/runs/tornado-reverse-eng/contact_sheet_grid_jumps.png) (exact 0.5s / 1.0s grid cuts)
- [contact_sheet_timeline_plots.png](file:///D:/zackdclose/runs/tornado-reverse-eng/contact_sheet_timeline_plots.png) (5-panel quantitative timeline)

Observed directly on frames:
- Both videos feature **burned-in white sans-serif narration captions**, but in `tornado_clone_3d.mp4` the text is **smaller** and frequently **leads or lags** the original caption words (e.g. `t=3.5s` orig `"bring you"` vs clone `"thousands of feet"`; `t=6.5s` orig `"and then drop you"` vs clone `"to your death"`; `t=12.5s` orig `"dangerous"` vs clone `"well this actually"`; `t=24.5s` orig `"much stronger"` vs clone `"making"`; `t=27.5s` orig `"your walls"` vs clone `"or piercing a fork"`; `t=33.5s` orig `"you're more likely"` vs clone `"to get stabbed"`).
- Environment geometry, houses, trees, tornado funnels, props (red glass bottle, red car, fork on red tablecloth, blue-room interior), and character clothing (blue striped shirt, jeans, sneakers) match the **semantic concept** closely while differing in exact 3D placement, camera angle, lighting/exposure, and fine debris density.

---

## 3. Hypotheses & Inferred Methodology *(NOT Confirmed Facts)*

Each point below is an **inference/hypothesis** grounded in the measurable evidence above — **not** a confirmed creator statement:

1. **Consistency with Approach A (image-only + text motion prompts):**  
   *Hypothesis:* Moderate temporal correlation on *energy/timing* (`speed r=0.4321`, `div r=0.3101`) paired with near-chance exact *pan/tilt angle* agreement (`dx r=0.0743`, direction cosine `53.6%`) and `0.55×` lower motion speed is strongly consistent with image-conditioned synthesis guided by text motion prompts rather than frame-locked video-to-video motion transfer.
2. **Quantized 0.5s / 1.0s beat/shot instructions or editing:**  
   *Hypothesis:* The statistically extreme clustering of `14/25` clone cuts on exact `0.500s` marks (`p = 1.43 × 10⁻⁹`) and `10/25` on exact `1.000s` marks (`p = 2.89 × 10⁻⁸`) suggests the generation prompts, storyboard beat timings, or assembly edits specified transitions in quantized half-second / integer-second increments (e.g., `"at 2.0s cut to..."` or integer-second segment lengths).
3. **Probable multi-segment independent generation (unverified boundaries):**  
   *Hypothesis:* Abrupt clone-only jumps combined with strong `clone − orig` exposure/saturation/sharpness shifts (e.g., near `2.0s`, `11.2s`, `15.0s`, `22.0–22.5s`, `24.6s`, `27.0–27.8s`, `30.3–31.0s`) and x264 keyframes could reflect independent generation segments (plausibly in the 3–15s range) or sharp prompt-directed internal shot cuts. The MP4 alone cannot distinguish a new API call from an intra-clip prompt cut.
4. **Iterative audio-only post-production pipeline:**  
   *Hypothesis:* Sharing one identical H.264 video bitstream (`MD5=28d5de62b734c72064df6e343e9b40a0`) across `clone_3d.mp4` (`AAC 197k, "AI Clone"`), `clone_3d_edit.mp4` (`MP3 320k, +0.083s start_pts`), and `final_mixed.mp4` (`AAC 121k, 0.9949 RMS corr with clone_3d`) indicates the video render was locked once and then remuxed with alternate/mixed audio layers.
5. **Motion/texture smoothing & end-of-clip drift:**  
   *Hypothesis:* Lower sharpness (`0.47×` median Laplacian variance) and `33–36s` motion collapse (`80` vs `500 px/s`, SSIM `0.2033`) suggest generative damping of high-frequency flying debris and late-clip pacing deceleration common in unconstrained final segments.
6. **Caption generation / desync:**  
   *Hypothesis:* Smaller, slightly shifted burned-in captions in `clone_3d` suggest captions were either hallucinated/rendered directly during video generation or burned in via a separate timed-text pass misaligned with the original cuts.

---

## 4. Unconfirmed Details

The following remain **unknown and unverified** from the exported MP4s and confirmed facts alone:
- Exact frame extraction interval (e.g. uniform FPS vs adaptive/scene-based).
- Exact number of frames/images supplied per multimodal analysis call or per video generation call.
- Exact segmentation strategy and API call boundaries (exact clip durations, overlap, trims, retries).
- Whether first/last frame interpolation (`boundary` mode) was used for any segment transition.
- Exact Gemini Omni prompts, system instructions, temperature/parameters, seeds, or whether a 360p/720p draft → 1080p upscale pass was used.
- Exact origin of the audio tracks (`AI Clone` native Omni audio vs external TTS/SFX/BGM) and exact tool used to burn captions.

---

## 5. Actionable Engineering Implications for `zackdclose` (Image-Only Pipeline)

Grounded purely in the confirmed facts and measured gaps above:
1. **Rich motion/speed/acceleration cues in prompts:** Because Approach A has no motion reference video, prompts should explicitly specify **0.5s–1.0s quantized relative beat timestamps**, camera trajectory (`start → move → end`), speed/acceleration feel, and action energy so generated motion tracks original pacing better than `0.55×` speed / `r=0.43`.
2. **Clean, caption-free reference plates + post-production captions/audio:** Avoiding burned-in captions on generated video (and rendering captions + mixed narration/SFX cleanly in FFmpeg post-production) eliminates the caption size/timing drift seen in `tornado_clone_3d.mp4`.
3. **Explicit lighting, contrast & debris locks:** Passing explicit exposure/color-temperature/weather-palette locks and sharpness/debris density descriptors reduces the `+12.5` luma drift, `+6.8` blue shift, and `0.47×` sharpness drop across segments.
4. **End-of-video pacing discipline:** Adding explicit outgoing motion cues in the final take helps prevent late-clip stagnation (`33–36s` drop to `80 px/s`).
5. **QA checks should measure stream MD5, frame counts & container `start_time`:** Catches accidental remux/edit-list shifts like `tornado_clone_3d_edit.mp4` (`864` decoded vs `865` reported, `start_time=0.083s`).
