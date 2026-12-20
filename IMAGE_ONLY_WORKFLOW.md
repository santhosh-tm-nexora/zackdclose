# Image-Only Reference Workflow (`--image-only`)

*Last updated: 2026-12-20*

This guide documents ZackDClose's primary **Image-Reference-Based Generation Workflow** (Approach A) built exclusively on **`gemini-omni-1.2-flash`** with zero motion-reference `.mp4` clips and zero direct video-to-video editing.

---

## 1. Why Image-Only Reference Generation?

Based on confirmed creator workflow facts and offline reverse-engineering of the tornado recreation (see [REVERSE_ENGINEERING_REPORT.md](file:///D:/zackdclose/REVERSE_ENGINEERING_REPORT.md)):

- **Confirmed creator facts (Approach A):** The tornado recreation used `gemini-omni-1.2-flash`; frames were extracted from the original video; Omni performed multimodal visual analysis and generated detailed motion/animation prompts; extracted reference images were supplied for generation; **no motion reference video clips** and **no direct video-to-video editing** were used.
- **Unconfirmed details (not provable from exported MP4s):** exact frame extraction interval, exact images per analysis or generation request, exact segmentation boundaries, whether first/last frame interpolation was used, exact API prompts/parameters, and exact narration/post-production pipeline.
- **Engineering advantage in ZackDClose:** Image-only mode (`--image-only`) sends clean PNG reference plates (up to 6 per request) instead of multi-megabyte `.mp4` clips (~17,472 estimated input tokens per 3s clip vs ~1,120 per PNG), enforces zero-video validation in both `pipeline.py` and `omni.py`, keeps text/HUD/reticles/arrows out of AI prompts, and renders deterministic graphic overlays locally with Pillow and FFmpeg.

---

## 2. End-to-End Pipeline

```mermaid
flowchart TD
    S["Source Reference Video"] --> V["Local CV Analysis (zackdclose/vision.py)"]
    V --> F1["analysis/ (Adaptive Chronological PNGs)"]
    V --> F2["refs/ (Cleanest Low-Overlay PNGs)"]
    V --> F3["qa/ (Boundary Start/Mid/End PNGs)"]
    F1 --> A["Prepared Omni Multimodal Analysis Request (offline unless approved)"]
    V --> M["Local 2D Optical-Flow Metrics (measured_locally)"]
    M --> P["Rich Timestamped Motion Prompts (direction.py)"]
    A -. "Live only (--approve-planning)" .-> P
    F2 --> G["omni.validate_image_only_payload (Zero .mp4 Enforced)"]
    P --> G
    G --> T["4-Strategy Take Planner (timeline.compare_take_strategies)"]
    T --> D["360p Draft / 720p-1080p Final (Live only, --approve-spend)"]
    D --> O["Local Overlays & Captions (zackdclose/overlays.py)"]
    O --> E["FFmpeg Assembly (--assemble, optional --loudnorm & --overlays)"]
```

---

## 3. CLI Usage

### Offline Planning & Validation (Zero Spend, Zero Uploads)

```powershell
# Create an offline image-only plan (never creates .mp4 refs)
python pipeline.py --run-id my-image-run --ref-video "D:\3d\The Longest Sniper Shot Ever.mp4" --image-only --plan-only

# Re-validate an existing image-only run
python pipeline.py --resume my-image-run --image-only --dry-run
```

`--image-only` conflicts with `--motion` and `--extend`. Both `pipeline.validate()` and `omni.Session.call()` reject:
- Any non-`.png` asset (`.mp4`, `.mov`, `.webm`, `.mkv`, etc.)
- Any video input item (`type == "video"` or `mime_type` starting with `"video/"`)
- Any `previous_interaction_id` on image-only generation calls
- Corrupt PNG headers (when readable on disk)
- More than 6 reference PNGs per request (or `!= 2` PNGs / `> 10s` for `boundary`)
- Invalid video `response_format` durations (`3s`–`15s`, or `3s`–`10s` for `boundary`), resolutions, or non-`9:16` aspect ratio

### Assembly with Optional Loudnorm & Local Overlays

```powershell
python pipeline.py --resume my-image-run --assemble --res 720p --loudnorm --captions review\captions.srt --overlays overlay_spec.json
```

- `--loudnorm` applies EBU R128 normalization (`loudnorm=I=-14:TP=-1.5:LRA=11`) in FFmpeg assembly.
- `--overlays` accepts a JSON array of `{"path": "...", "start": 0, "end": 3, "x": 0, "y": 0}` RGBA PNG overlays generated locally by `zackdclose/overlays.py`.

---

## 4. Reference Run: `runs/sniper-image-only-v1/`

Built completely offline on `D:\3d\The Longest Sniper Shot Ever.mp4` (`38.7387s`, `720×1280`, `29.97003 fps`, `1,161` decoded frames) with **zero API calls**, **zero uploads**, and **zero `.mp4` files** inside the run directory.

### Key Measured Outputs

| Metric | Value | Source |
|---|---|---|
| Source frames decoded | `1,161` (`38.7387s`, `720×1280`, `29.97003 fps`) | `measured_locally` (`source_probe.json`, `frame_analysis.json`) |
| CV hard cuts detected | `6` (`f0414`, `f0498`, `f0562`, `f0735`, `f0849`, `f0926`) | `measured_locally` (`source_edit.json`) |
| CV action beats / verified beats | `16` CV beats / `18` verified beats enriched with flow stats | `measured_locally` (`source_edit.json`) |
| Extracted PNG sets | `48` analysis, `54` gen refs, `54` QA (`0` `.mp4` files) | `selected_frames.json` |
| Chosen strategy | `adaptive_complexity` (`11` takes, `43s` gen, `38.75s` kept, `4.25s` waste, `90.12%` util) | `generation_plan.json` |
| Captions & narration check | `29` cues, `76` words, `1.961` wps overall, `0` warnings, `0` `"No dialogue"` contradictions | `review/narration_timing_report.json` |
| Omni multimodal analysis | Prepared payloads saved offline (`omni_multimodal_not_executed`) | `motion_analysis.json` |

### Analysis Frame Sampling Comparison (`1,120` est. tok/img, `$1.50/1M`, FX `92.295`)

| Strategy | Frames | Energy Capture | Cut Coverage | Redundancy | Est. Input Tokens | Est. USD | Est. INR |
|---|---:|---:|---:|---:|---:|---:|---:|
| `uniform_2fps` | 78 | 73.12% | 100.00% | 0.3247 | 87,360 | $0.13104 | ₹12.09 |
| `uniform_4fps` | 156 | 100.00% | 100.00% | 0.3419 | 174,720 | $0.26208 | ₹24.19 |
| `uniform_6fps` | 233 | 100.00% | 100.00% | 0.3707 | 260,960 | $0.39144 | ₹36.13 |
| **`adaptive_motion` (recommended)** | **48** | **42.08%** | **100.00%** | **0.0851** | **53,760** | **$0.08064** | **₹7.44** |

### Take-Grouping Strategy Comparison (`930` frames @ `24 fps` = `38.75s`, FX `92.295`)

| Strategy | Takes | Generated (s) | Wasted (s) | Utilization | 360p Draft (USD / INR) | 720p Final (USD / INR) |
|---|---:|---:|---:|---:|---:|---:|
| `six_take_baseline` | 6 (`[9,10,6,4,3,8]`) | 40 | 1.25 | 96.88% | $0.92688 / ₹85.55 | $2.78016 / ₹256.59 |
| `eight_take` | 8 (`[5,5,5,5,6,4,3,8]`) | 41 | 2.25 | 94.51% | $0.95005 / ₹87.69 | $2.84966 / ₹263.01 |
| `individual_beat` | 18 | 57 | 18.25 | 67.98% | $1.32080 / ₹121.90 | $3.96173 / ₹365.65 |
| **`adaptive_complexity` (chosen)** | **11 (`[4,4,4,3,3,3,6,3,4,4,5]`)** | **43** | **4.25** | **90.12%** | **$0.99640 / ₹91.96** | **$2.98867 / ₹275.84** |

*Note: Table above shows output-only video token costs (`1,931` tok/s @ 360p, `5,792` tok/s @ 720p, `$12.00/1M`). Full run comparison below adds estimated input tokens.*

### Budget Comparison Across Workflows (USD / INR @ `92.295`, Estimated Tokens)

| Cost Item | Image-Only (`sniper-image-only-v1`, 11 takes, 43s) | Motion-Ref (`sniper-motion-study`, 6 takes, 40s + 8 MP4s) | Direct-Edit (`sniper-direct-edit-offline`, 6 takes, 40s) |
|---|---:|---:|---:|
| Video ref / edit clips | `0` | `8` MP4s | `6` MP4s |
| Analysis input images (`48` PNGs) | $0.10224 / ₹9.44 | n/a | n/a |
| Script & prompt gen (est.) | $0.12942 / ₹11.94 | n/a | n/a |
| Gen ref input only (`54` PNGs) | $0.09072 / ₹8.37 | (included below) | (included below) |
| 360p draft (incl. est. inputs) | $1.08712 / ₹100.34 | $1.16678 / ₹107.69 | $1.22554 / ₹113.11 |
| Direct final 720p (incl. est. inputs) | $3.07939 / ₹284.21 | $3.02006 / ₹278.74 | $3.07882 / ₹284.16 |
| Final 1080p (incl. est. inputs) | $4.57373 / ₹422.13 | $4.41014 / ₹407.03 | $4.46890 / ₹412.46 |
| Automated QA (est.) | $0.14058 / ₹12.97 | $0.07668 / ₹7.08 | $0.07668 / ₹7.08 |
| 1 correction allowance (draft pass) | $1.08712 / ₹100.34 | $1.16678 / ₹107.69 | $1.22554 / ₹113.11 |
| Max correction reserve (100% 720p) | $3.07939 / ₹284.21 | $3.02006 / ₹278.74 | $3.07882 / ₹284.16 |
| Recommended full budget (plan + draft + 720p + QA) | **$4.53875 / ₹418.90** | — | — |

*Disclaimer: All input/text token figures are **estimated locally** (`token_basis: "estimated_locally_not_provider_reported"`), not provider-reported invoice totals. Historical runs `runs/sniper-motion-study/` and `runs/sniper-direct-edit-offline/` are preserved untouched.*

---

## 5. Local Deterministic Overlays (`zackdclose/overlays.py`)

Never ask `gemini-omni-1.2-flash` to render HUD numbers, captions, reticles, or ballistic diagrams. Render them deterministically in Python with Pillow:
- `render_distance_counter("0.6 MILES", out_path)` -> crisp RGBA pill HUD overlay
- `render_scope_reticle(out_path)` -> circular vignette + mil-dot crosshair matte
- `render_trajectory_wind_diagram(out_path, wind_label="CROSSWIND")` -> parabolic trajectory arc + wind vector arrows
- `generate_timed_captions(takes, out_srt, out_ass, words_per_cue=3)` -> proportional SRT + bold white ASS subtitles
- `check_narration_timing(takes, max_wps=2.8)` -> speaking-rate verification + `"No dialogue"` contradiction detector

---

## 6. Offline Readiness & Next Live Steps

All offline verification checks pass for `runs/sniper-image-only-v1/` (see `review/offline_readiness_checklist.md`). Live generation requires explicit user authorization:
1. Review `prompts/shot_*.txt` and `contact_sheets/*.png`.
2. Authorize planning (`--approve-planning --allow-reference-upload --max-usd ...`) to execute Omni multimodal analysis and write `quality.json`.
3. Run a single-take pilot draft (`--draft --pilot shot_001 --approve-spend --allow-reference-upload --max-usd ...`).
4. Review drafts, approve individually, render finals (`--final --fresh-render`), approve finals, and assemble with `--assemble --loudnorm`.
