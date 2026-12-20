# ZackDClose Final Independent QA & Adversarial Audit Report

**Audit Date:** 2026-12-20  
**Auditor:** Independent QA & Adversarial Verification Engineer (`qa-adversary`)  
**Workspace:** `D:\zackdclose` (zero access to `D:\animod`, zero GitHub pushes)  
**Target Reference Media:** `D:\3d\The Longest Sniper Shot Ever.mp4` (`720×1280`, `38.7387s`, `30000/1001 fps`, `1,161` frames, read-only)  
**Model & Methodology:** Exclusively `gemini-omni-1.2-flash` via Google `google-genai==3.11.1` Interactions API, strict `--image-only` PNG reference methodology (zero motion-ref `.mp4` clips, zero video-to-video, zero `previous_interaction_id`).  
**API Spend During Audit:** **$0.00 / ₹0.00** (zero live Gemini requests, zero uploads, zero network traffic; all offline tests enforce strict socket/urllib blocking).

---

## 1. Executive Summary & Test Verification Results

| Test Runner | Baseline (Pre-Sprint) | Final Verified Suite | Duration | Exit Code |
|---|---:|---:|---:|---:|
| `python -m unittest discover -s tests -v -b` | 37 tests (static baseline; multiple shallow/vacuous checks) | **68 / 68 passed (0 failures, 0 errors, 0 skipped)** | `84.000s` | `0` |
| `python -m pytest -q tests` | 37 tests | **68 passed, 3 subtests passed (0 failures, 0 skipped)** | `75.75s` | `0` |

### Test Suite Inventory (`tests/`)
- [test_offline.py](file:///D:/zackdclose/tests/test_offline.py) — 5 tests (legacy 30fps offline planner/assembly & mock resume)
- [test_pipeline.py](file:///D:/zackdclose/tests/test_pipeline.py) — 5 tests (core `pipeline.py` caps, pending resume, metering, CLI review/assembly)
- [test_direction.py](file:///D:/zackdclose/tests/test_direction.py) — 2 tests (reference direction & INR 20 reserve across resumes)
- [test_fixes.py](file:///D:/zackdclose/tests/test_fixes.py) — 3 tests (rate-limit pre-ID release, 408 ambiguity lock, silent-clip assembly)
- [test_image_only.py](file:///D:/zackdclose/tests/test_image_only.py) — 21 tests (hardened line 686 so `validated_requests` bodies are actually validated instead of falling through to raw `takes[]`)
- [test_sdk.py](file:///D:/zackdclose/tests/test_sdk.py) — **3 tests (upgraded)** — intercepted-transport `google-genai==3.11.1` wire payload verification for text planning, multi-image 360p, 720p boundary interpolation, end-to-end `Session.call()` wire JSON, `max_retries == 0`, and local rejection of unsupported SDK kwargs before transport
- [test_budget_recovery.py](file:///D:/zackdclose/tests/test_budget_recovery.py) — **10 new adversarial tests** — INR 20 preflight block before partial spend, explicit `--max-planning-inr` opt-in, `Decimal` budget reconciliation, `metered()` thought/text/video math, model-swap/missing-PNG/JPEG/audio/extend rejection, non-image-only invalid resolution/duration rejection, pre-ID 400/429 release vs 408/503/timeout lock, `ContinuationInterruptedError` + `.partial` probe-crash cleanup, duplicate-charge prevention, corrupt ledger guard
- [test_postprod_ffmpeg.py](file:///D:/zackdclose/tests/test_postprod_ffmpeg.py) — **5 new real-FFmpeg tests** — `--overlays` + `--sfx-mix` + `--loudnorm` + `.ass` captions + `comparison.mp4` in a Windows path with spaces, empty overlay list `[]`, 360p->720p overlay scaling, Windows libavfilter path escaping, two-pass linear EBU R128 `loudnorm` measurement, audio anomaly detection (missing narration, clipping `TP > -1.0 dBTP`, trimmed-region bleed), caption round-trip sync & overlay validation
- [test_vision_cinematography.py](file:///D:/zackdclose/tests/test_vision_cinematography.py) — **5 new CV/cinematography/evaluation tests** — HSV L1 histogram fix, synthetic moving-texture camera pan-right & tilt-up sign verification, 4-set PNG extraction (`analysis/`, `refs/`, `refs/continuity/`, `qa/`) with SHA-256 & zero adjacent duplicates, 4 generation strategies (`min_seconds`, `max_fidelity`, `adaptive_complexity`, `re_tornado_informed`), per-take conditioning, 2-take consecutive pilot, and 10-dimension `evaluation.py` with `Critical` blocking + mandatory human approval
- [test_workflows_e2e.py](file:///D:/zackdclose/tests/test_workflows_e2e.py) — **3 new end-to-end tests** — full Workflows A through G with mocked Omni responses, `prompts/shot_XXX.txt` edit propagation & approval invalidation, unapproved `--final --pilot` error (no silent skip), `--image-only` blocking `EDIT`, Workflow F `--direct-final` pilot gating, multi-batch INR 20 preflight block in `direct()`, and 7 adversarial Stage E prompt corruptions
- [test_sniper_v2_audit.py](file:///D:/zackdclose/tests/test_sniper_v2_audit.py) — **6 new Phase 3 artifact audit tests** — independent verification of `D:\zackdclose\runs\sniper-production-v2\`

---

## 2. Phase 1 Bugs Found & Independently Verified Fixed

| # | Severity | Module / Location | Defect Found in Baseline | Fix & Regression Test |
|---|---|---|---|---|
| 1 | **CRITICAL** | [finish.py](file:///D:/zackdclose/zackdclose/finish.py) (orig L133, L156) | `options = [x for x in options if x not in ("-map", "0:v:0")]` deleted **every** `-map` flag including audio `-map 0:a` / `-map [mix]` whenever `--overlays` was used, breaking FFmpeg completely. Never caught by the 37 baseline tests. | Unified `-filter_complex` builder preserving video & audio mappings. Verified in `test_postprod_ffmpeg.py::test_assemble_overlays_sfx_loudnorm_ass_captions_and_comparison`. |
| 2 | **CRITICAL** | [finish.py](file:///D:/zackdclose/zackdclose/finish.py) (orig L119, L141–162) | Empty overlay list `[]` crashed FFmpeg (`[vout]` missing); `.ass` captions were copied to `timed.srt` and lacked Windows libavfilter path escaping; overlay re-encodes omitted `-pix_fmt yuv420p` and target resolution scaling; single-pass `loudnorm` omitted `-ar 48000` and verification. | Added `escape_ffmpeg_filter_path()`, `.ass` vs `.srt` handling, empty-overlay guard, `scale` + `yuv420p`, two-pass linear EBU R128 `loudnorm` + `aresample=48000`. Verified in `test_postprod_ffmpeg.py`. |
| 3 | **CRITICAL** | [omni.py](file:///D:/zackdclose/omni.py) & [direction.py](file:///D:/zackdclose/zackdclose/direction.py) | `PLANNING_INR = 20` was checked only per-call, allowing multi-batch planning (`>6` sheets) to spend Batch 1 and then abort midway on Batch 2. | Added `Session.preflight_planning_cap(stages, force_replan=...)` called before Batch 1 + explicit `--max-planning-inr` opt-in while preserving default `PLANNING_INR = D("20")`. Verified in `test_budget_recovery.py` & `test_workflows_e2e.py`. |
| 4 | **CRITICAL** | [pipeline.py](file:///D:/zackdclose/pipeline.py) & [direction.py](file:///D:/zackdclose/zackdclose/direction.py) | Editable `prompts/shot_XXX.txt` files were never read or synced into `plan.json` / generation payloads and never invalidated `quality.json` / `state.json`. | Added three-way `prompts/.sync.json` sync (`sync_take_prompts` / `sync_prompt_files`) propagating disk edits into `plan.json` & `request_manifest.json` and invalidating `quality.json`/`state.json`. Verified in `test_workflows_e2e.py`. |
| 5 | **CRITICAL** | [vision.py](file:///D:/zackdclose/zackdclose/vision.py) (orig L52) | `cv2.normalize(hist, hist, alpha=0.0, beta=1.0, norm_type=cv2.NORM_L1)` zeroed every HSV histogram, forcing `hist_delta = 1.0` on all 1,161 frames in v1. | Fixed L1 normalization (`hist /= total`). Verified in `test_vision_cinematography.py::test_hsv_hist_normalization_and_static_frame_zero_delta`. |
| 6 | **HIGH** | [vision.py](file:///D:/zackdclose/zackdclose/vision.py) & [direction.py](file:///D:/zackdclose/zackdclose/direction.py) | Inverted optical-flow camera pan/tilt signs (`dx > 0` labeled `pan_right` instead of `pan_left`; `dy > 0` labeled `tilt_down` instead of `tilt_up`), cut frames contaminated `flow_accel` (`+10.72` spikes), and thresholds depended on raw `work_width`. | Fixed physical camera sign convention (`+camera_pan_px_s = pan right`, `+camera_tilt_up_px_s = tilt up`) normalized to `px/s @ 1080px`, cut-frame exclusion, RANSAC affine/homography separation. Verified with synthetic moving-texture clips in `test_vision_cinematography.py`. |
| 7 | **HIGH** | [omni.py](file:///D:/zackdclose/omni.py) (orig L31–86, L211–243) | `validate_image_only_payload()` did not enforce `model == MODEL`, skipped missing files, allowed `image/jpeg` or missing `mime_type`, did not reject `operation="extend"`; non-image-only `Session.call()` allowed invalid `resolution="480p"` yielding `$0` reserve; `actual_inr="0"` written when `fx == 0`. | Hardened `validate_image_only_payload()`, `Session.call()`, and `metered()`. Verified in `test_budget_recovery.py`. |
| 8 | **HIGH** | [pipeline.py](file:///D:/zackdclose/pipeline.py) (orig L222–226, L301–304) | `--final --pilot` silently skipped unapproved takes (exit 0); `--final` replaced crisp `boundary` PNGs with 360p draft frames and dropped source refs 4–6; `EDIT` was not blocked early in `--image-only` mode; Workflows C (2-take pilot), F (`--direct-final`), and G (`--evaluate`) were missing. | Fixed all flags, non-degrading `select_final_assets()`, strict error on unapproved pilot, early `EDIT` block in `--image-only`, and Workflows A–G. Verified in `test_workflows_e2e.py`. |
| 9 | **HIGH** | [timeline.py](file:///D:/zackdclose/zackdclose/timeline.py) (orig L152–177, L352) | Hardcoded 18-beat sniper magic numbers; emitted `"Controlled camera, stable lighting."` which collided with `direction.py`'s `GENERIC` blacklist; tight cut rounding could collapse adjacent edges. | Removed magic numbers, added 4 production strategies (`re_tornado_informed` recommended), per-take conditioning selector, 2-take pilot selector, and sanitized edges. Verified in `test_vision_cinematography.py`. |
| 10 | **HIGH** | `runs/sniper-image-only-v1/` & `tests/test_image_only.py:686` | v1 `continuity.json` tagged all 11 takes `orbital_globe`, said `"all 9 takes"`, dumped raw `dx/dy/div` telemetry, lacked `Image N` role bindings; `test_image_only.py:686` read `manifest["takes"]` instead of `manifest["validated_requests"]`, passing vacuously. | Fixed in v2 (`direction.py` Stage B/D/E) and tightened `test_image_only.py:686` to validate `validated_requests`. |

---

## 3. Phase 3 Independent Artifact Audit: `runs/sniper-production-v2/`

Independently audited via [test_sniper_v2_audit.py](file:///D:/zackdclose/tests/test_sniper_v2_audit.py) and direct JSON inspection:

- **Completeness:** All **16 required JSON files** (`source_probe.json`, `source_edit.json`, `frame_analysis.json`, `selected_frames.json`, `motion_analysis.json`, `continuity.json`, `generation_plan.json`, `conditioning_strategy.json`, `narration_plan.json`, `caption_plan.json`, `overlay_plan.json`, `budget_report.json`, `request_manifest.json`, `evaluation_plan.json`, `pilot_plan.json`, `plan.json`) and all **6 required directories** (`refs/`, `analysis/`, `prompts/`, `contact_sheets/`, `overlays/`, `review/`) are present, non-empty, and internally consistent.
- **Image-Only Integrity:** **0 `.mp4`/video files** anywhere in `runs/sniper-production-v2/`; **0 `.mp4` strings** in `request_manifest.json`; all **14 / 14** request payloads pass `omni.validate_image_only_payload(..., image_only=True)` with `model == "gemini-omni-1.2-flash"`, `<= 6` valid PNGs, and zero `previous_interaction_id`.
- **Timeline & Prompts:** `14` takes (`49s` generated, `38.75s` retained, `10.25s` wasted, `79.08%` utilization, `61` PNG refs) using recommended `re_tornado_informed` strategy; **14 / 14** editable `prompts/shot_XXX.txt` files match `plan.json` and **pass Stage E** (`verify_prompt_offline(strict_17=True)`), with explicit `Image 1..N` bindings, domain-scoped continuity (both target soldier and Canadian ghillie sniper distinct; desert vs orbital separated), **0** `"No dialogue"` contradictions, and **0** overlay/caption safe-zone collisions.
- **Budget Reconciliation (`FX = 92.295` illustrative offline, `token_basis = "estimated_locally_not_provider_reported"`):**
  - Default `PLANNING_INR = 20` preserved untouched; multi-batch planning (3 batches, 10 calls incl. `continuity`) projects **INR 55.96 reserved** (`USD 0.60632`, typical est. `INR 47.53` / `USD 0.51494`) and emits an explicit pre-flight warning requiring `--max-planning-inr 56` before Batch 1 can submit.
  - 360p Draft: video output-only `$1.13543` (`₹104.79`), est. with inputs `$1.43477` (`₹132.42`), reserved (+25%) `$1.80691` (`₹166.77`).
  - 720p Final: video output-only `$3.40570` (`₹314.33`), est. with inputs `$3.70504` (`₹341.96`), reserved (+25%) `$4.64474` (`₹428.69`).
  - 1080p Final: video output-only `$5.10854` (`₹471.49`), est. with inputs `$5.40789` (`₹499.12`), reserved (+25%) `$6.77330` (`₹625.14`).
  - Recommended 2-Take Pilot (`shot_002,shot_003`, 7s, 12 PNGs): 360p draft est. **`$0.21475` (`₹19.82`)** / reserved **`$0.27035` (`₹24.95`)**; 720p est. `$0.53907` (`₹49.75`) / reserved `$0.67576` (`₹62.37`).
  - Recommended Full Run (plan + 360p draft + 720p final + est. QA): est. **`$6.11874` (`₹564.73`)**; Workflow F (pilot + direct 720p) est. **`$3.91979` (`₹361.78`)**.
- **Historical Runs Preserved Untouched:** Verified `runs/sniper-image-only-v1/`, `runs/tornado-reverse-eng/`, `runs/sniper-motion-study/`, and `runs/sniper-direct-edit-offline/` intact.
- **Open Content Defect Found in `runs/sniper-production-v2/` (Pre-Pilot Action Required):** Because `timeline.py:build()` distributes script words proportionally by frame span, several takes split **mid-sentence** — specifically the selected pilot pair `shot_002` (`"a figure. From above, the ridge spans"`) and `shot_003` (`"two miles. Low on"`). Operators must align complete sentences/clauses in `prompts/shot_002.txt` and `prompts/shot_003.txt` (and full script takes) before live spend.

---

## 4. Strict Epistemic Capability Classification

### (a) Implemented & Offline Verified
- Strict zero-network offline execution (`--plan-only`, `--dry-run`, `StrictOfflineGuardMixin`).
- Real `google-genai==3.11.1` Interactions API request wire serialization (`CreateModelInteraction`, `VideoResponseFormatParam`, `TextResponseFormatParam`, `GenerationConfig`, `max_retries == 0`) via intercepted `httpx2.Client.send`.
- Strict `--image-only` enforcement in `pipeline.py`, `omni.py`, `timeline.py`, `direction.py` (0 `.mp4` inputs, 0 `previous_interaction_id`, `model == gemini-omni-1.2-flash`, valid PNG headers, `<= 6` PNGs, boundary 2 PNGs & 3–10s).
- Crash-safe ledger (`cost_log.json` with OS advisory lock + `fsync` + `os.replace`), INR 20 upfront preflight block + `--max-planning-inr` opt-in, pre-ID 400/429 reservation release, 408/5xx/timeout ambiguity lock, `ContinuationInterruptedError` recovery, shared `MAX_CORRECTIONS = 1`, `Decimal` accounting.
- Upgraded local CV (`vision.py`: L1 HSV fix, sign-correct physical camera pan/tilt, RANSAC affine/homography, 4 PNG collections with SHA-256), 5-stage offline direction & Stage E validator (`direction.py`), editable `prompts/shot_XXX.txt` three-way sync + approval invalidation, 4-strategy timeline & per-take conditioning & 2-take pilot (`timeline.py`), 10-dimension offline evaluation with `Critical` auto-block (`evaluation.py`), reference-calibrated Pillow overlays, ASS/SRT caption generation & round-trip sync, audio anomaly inspection, and real two-pass EBU R128 `loudnorm` + overlay + ASS caption FFmpeg assembly (`overlays.py`, `finish.py`).

### (b) Implemented but Live Unverified
- Actual `gemini-omni-1.2-flash` server-side JSON adherence during live paid planning (`analysis`, `continuity`, `direction`, `verification`).
- Actual provider-billed input image token counts (`1,120 tok/img` is a conservative local upper bound; tiled images may bill differently) and whether `total_thought_tokens` is additive to or a subset of `total_output_tokens` on live responses.
- Live generated visual fidelity, character/wardrobe likeness across takes (target soldier vs Canadian ghillie sniper), motion speed/energy tracking without late-clip collapse, clean-plate compliance (absence of hallucinated captions/HUDs), and cross-take native narrator voice timbre & pronunciation consistency.
- Live `background=True` polling latency and provider-side `429` / `5xx` / `incomplete` / `budget_exceeded` behavior on a billed account.

### (c) Unsupported by the Selected API (`gemini-omni-1.2-flash`)
- Legacy inline tags (`<FIRST_FRAME>`, `<LAST_FRAME>`, `<IMAGE_REF_0>`) — rejected by Stage E.
- Standalone consumer audio inputs (`audio/*`) in `input[]` — rejected by `validate_image_only_payload()`.
- `video_format` under `generation_config` and deprecated `temperature`/`top_p`/`image_config` parameters.
- Boundary interpolation (`boundary`) exceeding `10s` or with `!= 2` images (`400 INVALID_ARGUMENT`).
- Direct standalone draft-to-720p upscaling via Developer API (pipeline requires explicit `--fresh-render`).
- Exact 3D world-space camera coordinate recovery from 2D reference video (local CV is strictly 2D screen-space).

### (d) Remaining Engineering Work
1. **Sentence-boundary-aware narration alignment** in `timeline.py:build()` so takes never split mid-sentence (currently observed in `sniper-production-v2` `shot_002`/`shot_003`).
2. **Optional local forced-alignment pass** (e.g., wiring installed `whisper` / word-level timestamps) to upgrade captions from `estimated_word_proportional` to `verified_speech_timestamps` post-generation.
3. **Bounded `max_output_tokens` for `--qa`** (optional future optimization: currently uncapped QA reserves `$3.324288`/call conservatively).
4. **Live pilot calibration** (Workflows B -> C -> G on 2 takes) to measure real provider token billing, JSON adherence, and visual/audio quality before authorizing full 14-take generation.
