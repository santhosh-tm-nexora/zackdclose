# ZackDClose Architecture

*Last updated: 2026-12-20*

## 1. Overview

ZackDClose is a lightweight, budget-gated 3D CGI explainer video generation pipeline built on **one AI model exclusively**: `gemini-omni-1.2-flash` (via the official Google `google-genai==3.11.1` Interactions API), paired with local Python, OpenCV, Pillow, FFmpeg, and FFprobe for deterministic CV analysis, overlays, assembly, and multi-metric evaluation.

No other AI models, video-to-video engines, Blender pipelines, databases, or background services are used.

---

## 2. End-to-End Production Architecture (Workflows A–G)

```mermaid
flowchart TD
    A["Input: Reference Video / Topic / Script"] --> B["Workflow A: Offline CV & Planning (--image-only --plan-only)"]
    B --> B1["zackdclose/vision.py: Full decode, global vs local flow, 4 PNG sets (analysis/, refs/, refs/continuity/, qa/)"]
    B --> B2["zackdclose/timeline.py: 4 generation strategies, conditioning_strategy.json, pilot_plan.json"]
    B --> B3["zackdclose/overlays.py: narration_plan.json, caption_plan.json, overlay_plan.json, overlays/*.png"]
    B --> B4["zackdclose/direction.py + planning.py: Editable prompts/shot_XXX.txt synced via prompts/.sync.json"]
    B --> B5["omni.py: Decimal budget_report.json + validated zero-.mp4 request_manifest.json"]
    B5 --> C{"Workflow B: Paid Planning Approved? (--approve-planning)"}
    C -- "No" --> C1["Edit prompts/shot_XXX.txt locally & re-validate (--dry-run)"]
    C -- "Yes" --> D["omni.Session.preflight_planning_cap() BEFORE Batch 1 (default INR 20 or explicit --max-planning-inr)"]
    D --> E["direction.py: Batched <=6 sheets (analysis -> continuity -> direction -> verification) -> quality.json"]
    E --> F["Workflow C: Consecutive 2-Take Pilot (--draft --pilot shot_001,shot_002 --approve-spend)"]
    F --> G{"Pilot Approved?"}
    G -- "Needs Fix (<=1/take)" --> G1["Edit prompts/shot_XXX.txt -> REGEN"]
    G1 --> F
    G -- "Workflow D" --> H["Full 360p Drafts (--draft) -> Review & APPROVE"]
    H --> I["Workflow E: 720p/1080p Finals (--final --fresh-render)"]
    G -- "Workflow F (Explicit --direct-final)" --> I
    I --> J["Individual Final Approval (--approve-final shot_XXX)"]
    J --> K["Workflow G: zackdclose/finish.py (--assemble --loudnorm --overlays --captions)"]
    K --> L["zackdclose/evaluation.py (--evaluate): 10-dimension reference evaluation -> evaluation_report.json"]
    L --> M["final_short.mp4 + comparison.mp4 + native.mka + ffprobe.json + review.json"]
```

---

## 3. Reference Methodology: Confirmed Facts vs Local Evidence vs Unconfirmed Details

Based on confirmed creator workflow facts and offline CV analysis in [REVERSE_ENGINEERING_REPORT.md](file:///D:/zackdclose/REVERSE_ENGINEERING_REPORT.md):

```mermaid
flowchart LR
    R1["Original Reference Video"] --> R2["Full Frame Decode & Local CV (vision.py)"]
    R2 --> R3["4 Clean PNG Sets (analysis, refs, continuity, qa)"]
    R2 --> R4["Global Camera vs Local Subject Motion + 0.5s Sub-Beats"]
    R3 --> R5["Omni Multimodal Planning & Scene-Scoped Locks (direction.py)"]
    R4 --> R5
    R5 --> R6["Omni Image-to-Video (<=6 PNGs, 0 .mp4, 0 previous_interaction_id)"]
    R6 --> R7["FFmpeg Assembly, Deterministic Pillow Overlays, 2-Pass Loudnorm & Evaluation"]
```

### Confirmed Creator Facts (Approach A)
1. **Single model:** `gemini-omni-1.2-flash` used for multimodal visual analysis and video generation.
2. **Frame extraction:** Frames were extracted from the original reference video.
3. **Multimodal prompt authoring:** Omni analyzed extracted frames and generated detailed motion/animation prompts.
4. **Image-only conditioning:** Extracted reference images were supplied for generation — **no motion reference `.mp4` clips** and **no direct video-to-video editing**.

### Measured Local CV Findings (Tornado Reverse-Engineering)
From `runs/tornado-reverse-eng/` (865 aligned frames @ 180×320; `clone_3d`, `clone_3d_edit`, and `final_mixed` share identical H.264 stream MD5 `28d5de62b734c72064df6e343e9b40a0`):
- Visual similarity: MAE `0.18656`, SSIM `0.3591` (peak `0.7725`), PSNR `12.56 dB`, HSV (H-S) hist corr `0.3356` (H-only `0.5782`), brightness shift `dL=+12.50`, sharpness `0.47×` median.
- Motion (2D Farneback optical flow): Original `678.2` vs Clone `372.7` px/s (`0.55×`), 0.5s-smoothed `speed r=0.4321`, late-video motion collapse (`33–36s`: `80` vs `500 px/s`).
- Discontinuity alignment: Original `10` (`8` hard cuts) vs Clone `25` (`21` hard cuts); `10/25` clone cuts sit on exact `1.000s` marks (`p=2.893e-08`) and `14/25` on exact `0.500s` marks (`p=1.427e-09`), informing `re_tornado_informed` cadence design (`<=6s` windows, `<=5s` high-motion/final takes).

### Unconfirmed Details (Not Provable from Exported MP4s)
Exact frame extraction interval, exact images per analysis/generation request, exact API segmentation boundaries, whether first/last-frame interpolation was used, exact prompts/parameters, and exact live provider billing totals.

---

## 4. Module Ownership & Interface Map

### Primary Production Pipeline (24 fps Portrait `9:16`)

| Module | Responsibility | Key Interfaces |
|---|---|---|
| `config.py` | Single source of truth for model ID, pricing rates, token constants, safe `Decimal` FX parsing, FFmpeg/FFprobe discovery, default `PLANNING_INR = 20`, and `PLANNING_LIMITS` (incl. `continuity`). | `MODEL`, `RATES`, `PLANNING_INR`, `PLANNING_LIMITS`, `cost()`, `money()`, `live_fx()`, `parse_decimal()` |
| `pipeline.py` | CLI orchestrator for Workflows A–G, `--pilot` multi-take/range parsing, `--direct-final` quality gates, `--max-planning-inr` explicit override, `--evaluate`, prompt-edit sync & invalidation, non-degrading final asset selection (`select_final_assets`), and offline artifact assembly. | `parser()`, `validate()`, `plan_run()`, `process()`, `build_budget_report()`, `build_request_manifest()`, `emit_offline_image_only_artifacts()`, `select_final_assets()`, `run_post_assembly_evaluation()` |
| `omni.py` | `google-genai==3.11.1` Interactions API adapter, strict `validate_image_only_payload()` (model lock, PNG headers, `<=6` refs, zero video/audio/`previous_interaction_id`), preflight multi-batch INR planning cap (`preflight_planning_cap`), Decimal `build_budget_report()`, and OS-locked atomic `cost_log.json` ledger with pre-ID rejection release vs ambiguous timeout lock. | `Session`, `validate_image_only_payload()`, `build_image_only_request_body()`, `effective_planning_inr()`, `planning_stage()`, `estimate_request_cost()`, `build_budget_report()`, `metered()` |
| `zackdclose/vision.py` | Full-frame OpenCV decode, global camera vs residual foreground motion (corrected pan/tilt sign conventions & normalized `px/s`), cut-frame exclusion, half-second sub-beats, 8 sampling strategies, and 4 clean PNG collections (`analysis/`, `refs/`, `refs/continuity/`, `qa/`) + PIL contact sheets. | `analyze_video_frames()`, `compare_sampling_strategies()`, `select_frame_sets()`, `build_contact_sheet()`, `build_scene_breakdown()` |
| `zackdclose/timeline.py` | Separate 24 fps Edit Timeline (`shots`) and Billable Generation Timeline (`takes`), 4 generation strategies (`min_seconds`, `max_fidelity`, `adaptive_complexity`, `re_tornado_informed`), per-take conditioning selection (`multi_image_ref`, `first_frame`, `boundary`, `shared_anchor`, `intermediate_ref`) with natural-language `"Image N"` bindings, and consecutive 2-take pilot scoring. | `build()`, `partition()`, `compare_generation_strategies()`, `compare_take_strategies()`, `select_conditioning_strategy()`, `apply_conditioning_to_plan()`, `select_consecutive_pilot()` |
| `zackdclose/direction.py` | Batched (`<=6` sheets) 5-stage multimodal planning (`analysis`, `continuity`, `direction`, `verification`, prompt synthesis), preflight planning cap integration, scene-scoped continuity locks, rich offline provisional prompts, and `quality.json` signature gate. | `direct()`, `gate()`, `signature()`, `build_local_provisional_prompts()`, `build_analysis_request_payload()`, `write_prompt_files()`, `sync_prompt_files()` |
| `zackdclose/overlays.py` | Deterministic Pillow RGBA overlay renderers (animated distance counter, aerial map, force arrow, scope reticle, wind-drift diagram, Coriolis arrow), narration timing & trim-bleed planning (`narration_plan.json`), word-proportional vs verified-alignment caption planning (`caption_plan.json`, SRT/ASS), and PCM/FFprobe audio anomaly inspection. | `build_narration_plan()`, `check_narration_timing()`, `build_caption_plan()`, `generate_timed_captions()`, `build_sniper_overlay_plan()`, `validate_overlay_plan()`, `inspect_audio_file()` |
| `zackdclose/finish.py` | Frame-accurate 24 fps FFmpeg assembly, `native.mka` extraction, unified overlay/caption filtergraph with Windows path escaping, `-pix_fmt yuv420p`, 2-pass EBU R128 `-14 LUFS` `loudnorm`, stream & audio verification (`ffprobe.json`, `review.json`), and `comparison.mp4`. | `assemble()`, `inspect_clip()`, `measure_loudnorm()`, `escape_ffmpeg_filter_path()` |
| `zackdclose/evaluation.py` | 10-dimension offline multi-metric reference evaluator (temporal alignment, SSIM/edge grid, subject centroid, optical-flow camera motion, late-clip collapse, exposure/color stability, cut offsets, audio/loudnorm sync, caption safe-zones), severity classification (`Critical` blocks approval; semantic checks always require human sign-off), and visual comparison sheets. | `build_evaluation_plan()`, `evaluate_take()`, `classify_findings()`, `render_comparison_sheet()`, `build_side_by_side_preview()` |
| `zackdclose/planning.py` | Atomic JSON I/O, `--pilot` multi-take/range parser, consecutive pilot approval gate helper, two-way `prompts/shot_XXX.txt` <-> `plan.json` synchronization (`prompts/.sync.json`), and legacy 30 fps offline plan builders. | `read_json()`, `write_json()`, `parse_pilot_spec()`, `has_consecutive_approved_pilot()`, `write_take_prompts()`, `sync_take_prompts()` |
| `zackdclose/media.py` | FFmpeg/FFprobe subprocess wrappers, safe FPS/duration parsing (`probe()`, `probe_detailed()`), scene cut detection, native or scaled PNG frame extraction (`extract_frame()`), and legacy 30 fps offline assembly. | `run()`, `probe()`, `probe_detailed()`, `cuts()`, `extract_frame()`, `scale_and_pad()` |

### Legacy / Offline-Only (`zackdclose/__main__.py`)
- Preserved strictly for historical 30 fps offline plans and assemblies; all paid routes (`--generate`, `--author-topic`) remain disabled to enforce `pipeline.py`'s budget gate.

---

## 5. Model & API Surface (`gemini-omni-1.2-flash`)

Verified offline against `.sdk` (`google-genai==3.11.1`) and official Google documentation:
- **Model ID:** `gemini-omni-1.2-flash` (Paid Tier only; `gemini-omni-1.1-flash` deprecated).
- **API:** Interactions API (`client.interactions.create()`, `store=True`, `background=True`).
- **Response Formats:** `VideoResponseFormatParam` (`type="video"`, `duration="3s".."15s"`, `resolution="360p"|"720p"|"1080p"|"4k"`, `aspect_ratio="9:16"`), `TextResponseFormatParam` (`type="text"`).
- **Pricing (Paid Tier):** Input `$1.50/1M`, Text output `$9.00/1M`, Video output (with native audio) `$12.00/1M`.
- **24 fps Video Token Rates:** `360p = 1,931`, `720p = 5,792`, `1080p = 8,688`, `4K = 17,376` tok/s.
- **Image-Only Limits:** `<= 6` PNG reference images (`image/png`), natural-language role binding (`"Image 1 is ..."`), strictly 2 PNGs & `3–10s` for `boundary`, zero legacy `<FIRST_FRAME>` tags, zero `.mp4`/audio inputs, zero `previous_interaction_id`.

---

## 6. Budget, Cache Invalidation & Safety Guarantees

1. **Zero-Spend Default:** `--plan-only` and `--dry-run` (without `--approve-planning`) perform zero network calls and zero spend.
2. **INR 20 Planning Cap Integrity:** `PLANNING_INR = D("20")` is never silently raised. `Session.preflight_planning_cap()` validates total conservative INR across all planning batches **before** Batch 1 submits; multi-batch runs exceeding ₹20 require explicit `--max-planning-inr <amount>`.
3. **Editable Prompt Integrity:** Editing `prompts/shot_XXX.txt` updates `plan.json` via `prompts/.sync.json`, flows into `request_manifest.json` and `Session.call()`, and invalidates both `quality.json` and `state.json` approvals.
4. **Final Reference Preservation:** `--final --fresh-render` preserves crisp original `boundary` PNGs and keeps original source PNGs in exact prompt-bound order (`<= 6` total), never silently dropping refs 4–6 or scrambling `"Image N"` indices.
5. **Authorized Direct 720p (`--direct-final`):** Strictly gated behind valid `quality.json`, `>= 2` consecutive verified & approved pilot takes, explicit `--direct-final --fresh-render --approve-spend`, and individual `--approve-final` review before `--assemble`.
6. **Crash-Safe Atomic Ledger:** `cost_log.json` uses OS sidecar locking + `fsync` + `os.replace()`. Confirmed pre-ID client rejections (`400/401/403/404/413/422/429`) release `reserve_usd="0"` and do not block `EDIT`/`REGEN` retries; ambiguous timeouts/`408`/5xx remain `"submitting"` with reservation locked until reconciled.
