# ZackDClose Architecture

*Last updated: 2026-12-19*

## 1. Overview

ZackDClose is a lightweight, budget-gated 3D CGI explainer video generation pipeline built on **one AI model exclusively**: `gemini-omni-1.2-flash` (via the Google `google-genai` Interactions API), paired with local Python, FFmpeg, and FFprobe for deterministic media processing, assembly, and verification.

No other AI models, databases, background services, or provider-routing frameworks are used.

---

## 2. Pipeline Workflow

```mermaid
flowchart TD
    A["Input: Topic / Script / Reference Video"] --> B["Offline Planning (--plan-only / --dry-run)"]
    B --> C["Outputs: plan.json, narration.txt, refs/, request_manifest.json"]
    C --> D{"Paid Planning Approved? (--approve-planning)"}
    D -- "No" --> D2["Edit plan.json and stop"]
    D -- "Yes" --> E["Gemini Omni 1.2 Flash: Analysis & Direction"]
    E --> F["quality.json Gate"]
    F --> G["Draft Generation (360p, --draft --approve-spend)"]
    G --> H["Review & QA: APPROVE / EDIT / REGEN (1 correction per take)"]
    H -- "EDIT / REGEN" --> G
    H -- "APPROVE" --> I["Final Render (720p / 1080p, --final --fresh-render)"]
    I --> J["Approve Finals (--approve-final)"]
    J --> K["FFmpeg Assembly (--assemble): Trim, Audio/Narration/SFX, Captions"]
    K --> L["final_short.mp4 + comparison.mp4 + ffprobe.json"]
```

---

## 3. Active vs Legacy Modules

The repository currently contains two entry points:

1. **Primary Pipeline (`pipeline.py`)** — 24 fps portrait (`9:16`) pipeline with full budget gating, ledger tracking, and review workflow:
   - `pipeline.py`: CLI entry point, planning, budget checks, pilot/draft/final/assemble orchestration.
   - `config.py`: Pricing constants, token rates, USD/INR conversion, and budget configuration.
   - `omni.py`: `google-genai` Interactions API adapter, atomic `cost_log.json` ledger, reservation/actuals tracking, and `RateLimitError` / client-error recovery.
   - `zackdclose/timeline.py`: 24 fps edit timeline and take allocation.
   - `zackdclose/direction.py`: Scene analysis, beat direction, verification, and `quality.json` gate.
   - `zackdclose/finish.py`: FFmpeg/FFprobe assembly, native audio extraction (`native.mka`), external `--narration` replacement (including for silent clips), `--sfx-mix`, `--captions`, and `comparison.mp4`.

2. **Legacy / Offline-Only (`zackdclose/__main__.py`)** — 30 fps historical format:
   - `zackdclose/__main__.py`, `zackdclose/omni.py`, `zackdclose/planning.py`, `zackdclose/media.py`.
   - Paid routes (`--generate`, `--author-topic`) are intentionally disabled to enforce the `pipeline.py` budget gate.

---

## 3. Model & API Surface (`gemini-omni-1.2-flash`)

- **Model ID:** `gemini-omni-1.2-flash` (Paid Tier only; `gemini-omni-1.1-flash` is deprecated).
- **API:** Interactions API (`client.interactions.create()`, `previous_interaction_id` for multi-turn/edits).
- **Durations:** 3–15s native generation/editing; 3–10s frame interpolation; extension up to 30s total.
- **Resolutions & Token Rates (24 fps):**
  - `360p`: ~1,931 tok/s (drafts)
  - `720p`: ~5,792 tok/s (standard/final)
  - `1080p`: ~8,688 tok/s (upsampling)
  - `4K`: ~17,376 tok/s (upsampling)
- **Pricing (Paid Tier):**
  - Input (text/image/video): `$1.50 / 1M` tokens
  - Text output: `$9.00 / 1M` tokens
  - Video output: `$12.00 / 1M` tokens
- **References:** Up to 6 reference images per request.

---

## 4. Budget, Safety & Recovery

- **Default Zero-Spend:** `--plan-only` and `--dry-run` (without `--approve-planning`) perform zero paid API calls.
- **Explicit Approval Flags:**
  - `--approve-planning`: Authorizes paid text/analysis planning.
  - `--allow-reference-upload`: Authorizes uploading local reference/generated frames.
  - `--approve-spend`: Authorizes paid video generation/editing.
  - `--max-usd`: Hard per-run USD ceiling.
- **Ledger & Retry Safety (`omni.py`):**
  - Every request is recorded atomically in `cost_log.json` with estimated cost, reservation (`$3.324288` conservative bound), request hash, interaction ID, and provider usage.
  - On `RateLimitError` or client-side submission failure before an interaction is created, the row transitions cleanly to `failed` (not stuck in `submitting`), allowing safe `--resume`.
  - One shared correction per take (`EDIT` or `REGEN`).

---

## 5. Recent Updates & Verification

- **Fixed `omni.py`:** Cleared `submitting` lock on `RateLimitError` / client errors so `--resume` is not permanently blocked.
- **Fixed `zackdclose/finish.py`:** Allowed silent clips during assembly when `--narration` is supplied.
- **Added `tests/test_fixes.py`:** Offline unit tests covering both fixes with mocked APIs.
- **Added `AUDIT_REPORT.md`:** Full audit report (sections A–I).
- **Pending Environment Verification:** `run_command` in this environment is currently blocked (`powershell` not found in `%PATH%`), so `pytest`, `ffmpeg.exe`/`ffprobe.exe`, and the fresh tornado offline dry run remain to be executed locally.
