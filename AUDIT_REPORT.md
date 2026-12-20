# ZackDClose Audit Report

## A. Executive Summary
This audit covers `D:\zackdclose` (`pipeline.py`, `config.py`, `omni.py`, `zackdclose/*`, and `tests/*`).
- Verification completed on 18 December 2026 using local Python, FFmpeg and FFprobe. Live service behavior remains unverified.
- **Code Fixes Applied:** Fixed the `submitting` lock on `RateLimitError`/`ClientError`/`BadRequestError` in `omni.py`, fixed `zackdclose/finish.py` to allow clips without native audio when `--narration` is supplied (generating silent audio during normalization), and added offline unit tests in `tests/test_fixes.py`.

## B. Baseline & Codebase Architecture
Two parallel pipelines exist in the repository:
1. **Active Pipeline (`pipeline.py`):** 24 fps portrait edit timeline (`9:16`), backed by `omni.py`, `zackdclose/timeline.py`, `zackdclose/direction.py`, and `zackdclose/finish.py`.
2. **Legacy Pipeline (`zackdclose/__main__.py`):** 30 fps pipeline backed by `zackdclose/omni.py`, `zackdclose/planning.py`, and `zackdclose/media.py`. Paid routes in `zackdclose/__main__.py` are intentionally disabled to enforce the budget gate in `pipeline.py`.

## C. Verified `gemini-omni-1.2-flash` Capability Matrix
Previously reviewed against Google documentation (`ai.google.dev/gemini-api/docs/omni`, `pricing`, `googleapis/python-genai`):
- **Model ID:** `gemini-omni-1.2-flash` (`gemini-omni-1.1-flash` deprecated, auto-routes to `1.2-flash`).
- **API & Auth:** Interactions API (`POST /v1beta/interactions`, `client.interactions.create()` with `previous_interaction_id` for multi-turn). Paid Tier only.
- **Modalities:** Inputs: text, image, video. Outputs: synchronized video + native audio + text; text and video request serialization tested locally. Model-specific JSON adherence remains unverified.
- **Durations:** 3s–15s native generation/editing; 3s–10s for frame interpolation; video extension up to 30s total.
- **Resolutions & Token Rates (24 FPS):** `360p` (~1,931 tok/s), `720p` (~5,792 tok/s), `1080p` (~8,688 tok/s), `4K` (~17,376 tok/s).
- **Pricing (Paid Tier):** $1.50/1M input, $9.00/1M text output, $12.00/1M video output.
- **Reference Limits:** Up to 6 reference images per request; natural language media binding.

## D. Bugs Found & Fixed
1. **`omni.py` (`submitting` lock on `RateLimitError`):** Previously, if `client.interactions.create(**body)` raised `RateLimitError`, `ClientError`, or `BadRequestError` before returning an interaction ID, `row["status"]` remained `"submitting"`, permanently blocking `--resume` with `"Unconfirmed submission. Reconcile with provider before continuing."`. Fixed in `omni.py` to mark `row["status"] = "failed"` when no ID was returned for those client-side errors.
2. **`zackdclose/finish.py` (Audio requirement with `--narration`):** Previously, `assemble()` raised `ValueError("Missing native audio...")` even when `--narration` was provided. Fixed in `zackdclose/finish.py` to allow silent clips when `args.narration` is set, and to synthesize a silent 48kHz stereo AAC stream via `anullsrc` during normalization.

## E. Two-Timeline Shot Planner
`zackdclose/timeline.py` implements separate Edit Timeline (`shots`) and Generation Timeline (`takes`):
- `partition()` uses dynamic programming to minimize paid whole seconds (minimum 3s, maximum 15s, or 10s for `boundary_frames`), then favors takes near 10s.
- Sub-3s shots are grouped into multi-beat takes, and `trim_frames` tracks retained frame ranges.

## F. Budget, Billing & Approval Gates
- `config.py` uses `Decimal` arithmetic (`cost()` and `money()`).
- `omni.py:Session.call()` enforces `--plan-only`, `--dry-run`, `--approve-planning`, `--approve-spend`, `--allow-reference-upload`, and `--max-usd`, plus the `INR 20` planning cap (`PLANNING_INR`).
- Fresh video requests reserve estimated input and video output plus 25%. Requests with prior interaction history and uncapped QA reserve USD 3.324288. Planning uses its own token limits.

## G. Review, Corrections & Assembly
- `MAX_CORRECTIONS = 1` per take (`EDIT` or `REGEN`) is enforced in `pipeline.py` and `state.json`.
- `zackdclose/finish.py` supports stream-copy when all takes match, or normalization to 24 fps `libx264`/`aac`, plus `--narration`, `--sfx-mix`, and `--captions` (`timed.srt`).

## H. Offline verification and tornado dry run

The initial unittest run passed 14 of 15 tests. The silent-clip mock omitted the shots timeline. Real mixed-clip testing exposed a second issue. Normalization used the last inspected clip’s audio flag for every clip. The assembler now uses each clip’s own flag and forces normalization when native audio is missing. The new regression test checks silence, retained sound and the final narrated export with real FFmpeg.

Confirmed HTTP rejections before an ID now release their reservation. A 408 or ambiguous transport failure retains its reservation and blocks automatic resubmission. An explicit retry is allowed for confirmed rejections without a provider ID. A later accepted submission takes precedence on resume. No automatic retry is implied.

- python -m unittest discover -s tests -v -b passed 16 of 16 in 56.605 seconds.
- python -m pytest -q tests passed the same 16 tests in 55.93 seconds.
- The fresh run runs/tornado-verification-1218 preserved the previous run. Three contact sheets, source_probe.json, source_edit.json, generation_plan.json, request_manifest.json and budget_report.json are available there.
- The 36.2362 second source produced three automatic cut candidates at 3.970633, 21.788433 and 22.922900 seconds. The 12.879533 boundary splits continuous footage. Fast pans and changes in action need visual review.
- The 24 fps edit retains 870 frames or 36.25 seconds. The three planned requests total 37 seconds (13 + 9 + 15). Estimated trim is 0.75 seconds per pass and utilization is 97.97%. No generated footage was submitted.
- Output-only estimates at the configured rates are USD 0.85736 draft, USD 2.57165 fresh 720p final and USD 3.42901 combined. At an illustrative 92.295 INR/USD from the earlier dry run the combined output is INR 316.48. Input, planning, QA, tax and corrections are additional.

## I. Remaining verification

Review the three contact sheets before approving a paid pilot. The alternative allocations in budget_report.json are cost scenarios only. The current planner has not established that the model can reproduce the rapid action changes within those takes. Review the bottle launch and the transition through the house wall separately. An approved live pilot would be required to assess motion, speech and fidelity.

This verification used zero API credits, zero reference uploads and zero live generation requests.
