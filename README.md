# ZackDClose

A lightweight, budget-gated 3D CGI explainer video pipeline powered exclusively by **`gemini-omni-1.2-flash`** plus local Python, OpenCV, Pillow, FFmpeg, and FFprobe.

No other AI models, motion-reference `.mp4` clips (in primary `--image-only` mode), video-to-video editing, Blender, databases, or external orchestration services are used.

---

## Core Documentation

- [ARCHITECTURE.md](file:///D:/zackdclose/ARCHITECTURE.md) — system architecture, Mermaid workflow diagrams, module contracts, and confirmed vs unconfirmed evidence boundaries
- [IMAGE_ONLY_WORKFLOW.md](file:///D:/zackdclose/IMAGE_ONLY_WORKFLOW.md) — image-only reference methodology, sampling & take-strategy studies, and baseline reference run
- [REVERSE_ENGINEERING_REPORT.md](file:///D:/zackdclose/REVERSE_ENGINEERING_REPORT.md) — quantitative offline forensic analysis of the tornado reference vs recreated outputs
- [AUDIT_REPORT.md](file:///D:/zackdclose/AUDIT_REPORT.md) — prior verification and audit log

---

## Seven Production Workflows (A–G)

All paid stages are gated behind explicit CLI authorization flags (`--approve-planning`, `--allow-reference-upload`, `--approve-spend`, `--fresh-render`, `--direct-final`, `--max-usd`, and optional `--max-planning-inr`). Default behavior (`--plan-only` / `--dry-run`) performs **zero paid API calls and zero uploads**.

### Workflow A: Offline Analysis (Zero Spend, Zero Uploads)

Decodes the reference video locally, extracts clean PNG collections (`analysis/`, `refs/`, `refs/continuity/`, `qa/`), runs 2D optical-flow & cut/beat detection, compares sampling and take strategies, builds editable `prompts/shot_XXX.txt`, deterministic local overlays/captions, evaluation plan, pilot plan, Decimal `budget_report.json`, and validated image-only `request_manifest.json`:

```powershell
# Full offline image-only analysis (zero spend, zero .mp4 refs)
python pipeline.py --run-id sniper-production-v2 --ref-video "D:\3d\The Longest Sniper Shot Ever.mp4" --image-only --plan-only

# Optional: choose a specific take strategy
python pipeline.py --run-id my-run --ref-video "D:\input\ref.mp4" --image-only --strategy re_tornado_informed --plan-only

# Re-validate after editing prompts/shot_XXX.txt locally
python pipeline.py --resume sniper-production-v2 --image-only --dry-run
```

### Editable Prompts & Automatic Approval Invalidation

Every run writes `prompts/shot_001.txt` .. `prompts/shot_NNN.txt` synchronized with `plan.json` via `prompts/.sync.json`:
- Edit any `prompts/shot_XXX.txt` directly and re-run `--resume NAME --dry-run` (or any live stage).
- Edited prompt text flows automatically into `plan.json`, `request_manifest.json`, and actual `gemini-omni-1.2-flash` submission payloads.
- Any edit to `prompts/shot_XXX.txt` or `plan.json` automatically invalidates `quality.json` (forcing re-verification via `--approve-planning`) and marks affected clips in `state.json` as `stale=True` (`approved=False`, `accepted=False`).
- Conflicting edits to both `prompts/shot_XXX.txt` and `plan.json` are detected and blocked with an actionable error.

### Workflow B: Paid Multimodal Planning

Executes batched (`<= 6` contact sheets per call) Omni multimodal analysis, continuity lock extraction, timed direction, and independent verification, producing `quality.json`:

```powershell
# Default INR 20 planning cap (preflight checks ALL batches BEFORE Batch 1 submits)
python pipeline.py --resume sniper-production-v2 --image-only --approve-planning --allow-reference-upload --dry-run --max-usd 1

# If multi-batch planning exceeds default INR 20, preflight blocks with zero spend until explicitly authorized:
python pipeline.py --resume sniper-production-v2 --image-only --approve-planning --allow-reference-upload --dry-run --max-usd 1 --max-planning-inr 35
```

- `PLANNING_INR = 20` remains the strict default cap and is **never** silently raised.
- Preflight validation sums conservative reservations across **all** planning batches before submitting Batch 1 so partial spend never occurs on a cap overflow.

### Workflow C: Consecutive 2-Take Pilot Generation

Validate identity, motion, camera pacing, narrator voice, and join continuity across 2 consecutive takes before committing full-video spend (`--pilot` accepts a single ID, comma list `shot_001,shot_002`, or range `shot_001-shot_002` / `shot_001..shot_002`):

```powershell
python pipeline.py --resume sniper-production-v2 --image-only --draft --pilot shot_001,shot_002 --allow-reference-upload --approve-spend --max-usd 2
python pipeline.py --resume sniper-production-v2 --review "APPROVE shot_001"
python pipeline.py --resume sniper-production-v2 --review "APPROVE shot_002"
```

### Workflow D: Full 360p Draft Generation & Review

Generate remaining 360p drafts, inspect `review/` sheets with audio, apply at most 1 correction per take (`REGEN` in `--image-only` mode; `EDIT` or `REGEN` in legacy mode), and approve each take:

```powershell
python pipeline.py --resume sniper-production-v2 --image-only --draft --allow-reference-upload --approve-spend --max-usd 8
python pipeline.py --resume sniper-production-v2 --review "REGEN shot_003" --image-only --allow-reference-upload --approve-spend --max-usd 8
python pipeline.py --resume sniper-production-v2 --review "APPROVE shot_003"
```

*(Note: `--image-only` forbids `EDIT` because `EDIT` uses `previous_interaction_id`; instead edit `prompts/shot_XXX.txt` and run `REGEN`.)*

### Workflow E: Approved 720p / 1080p Final Generation

Render fresh 720p (or `--res 1080p`) finals for approved drafts without degrading crisp boundary PNGs or scrambling `"Image N"` prompt bindings:

```powershell
python pipeline.py --resume sniper-production-v2 --image-only --final --pilot shot_001,shot_002 --res 720p --fresh-render --allow-reference-upload --approve-spend --max-usd 8
python pipeline.py --resume sniper-production-v2 --approve-final shot_001
python pipeline.py --resume sniper-production-v2 --approve-final shot_002
python pipeline.py --resume sniper-production-v2 --image-only --final --res 720p --fresh-render --allow-reference-upload --approve-spend --max-usd 8
```

### Workflow F: Authorized Direct 720p After Successful Pilot

After at least **2 consecutive pilot takes** pass review and approval (plus a valid `quality.json`), skip 360p drafts on remaining takes with explicit `--direct-final --fresh-render --approve-spend`:

```powershell
python pipeline.py --resume sniper-production-v2 --image-only --final --direct-final --res 720p --fresh-render --allow-reference-upload --approve-spend --max-usd 8
# Every direct-final take still requires individual --approve-final shot_XXX before assembly
```

### Workflow G: Final Production (Assembly, Overlays, Captions, Loudnorm, Evaluation, Export)

Assembles approved 24 fps finals, extracts `native.mka`, applies deterministic Pillow RGBA overlays (`--overlays`), burns SRT/ASS captions (`--captions`), runs 2-pass EBU R128 `-14 LUFS` normalization (`--loudnorm`), verifies streams & audio anomalies (`ffprobe.json`, `review.json`, `comparison.mp4`), and executes offline multi-metric reference evaluation (`evaluation_report.json`):

```powershell
python pipeline.py --resume sniper-production-v2 --assemble --res 720p --loudnorm --overlays overlay_plan.json --captions review\captions.ass

# Run standalone offline reference evaluation on an assembled export
python pipeline.py --resume sniper-production-v2 --evaluate
```

---

## Image-Only Guardrails (`--image-only`)

`--image-only` enforces across `pipeline.py`, `omni.py`, `timeline.py`, and `direction.py`:
- Zero `.mp4` / `.mov` / `.webm` / `.mkv` / video input items and zero standalone audio input items.
- Valid PNG headers (`\x89PNG\r\n\x1a\n`) and `mime_type == "image/png"` on every reference asset.
- Strict model lock (`gemini-omni-1.2-flash`), zero silent model substitution.
- `<= 6` reference PNGs per request (`== 2` PNGs and `3–10s` for `boundary`; `3–15s` otherwise).
- Blocks `--motion`, `--extend`, `EDIT`, and `previous_interaction_id` before any ledger write or submission.
- Blocks `"No dialogue"` contradictions on narrated takes.

---

## Offline Verification & Tests

```powershell
Set-Location D:\zackdclose
python -m unittest discover -s tests -v -b
python -m pytest -q tests
python tests/demo_offline.py
python pipeline.py --run-id local30 --topic "why a siphon works" --plan-only
python pipeline.py --run-id local36 --ref-video runs\reference-fixture\source.mp4 --image-only --plan-only
```

---

## Live Setup & Spending Safety

```powershell
python -m pip install -r requirements-live.txt
Copy-Item .env.example .env -Confirm
```

Set `GEMINI_API_KEY` privately in `.env` or environment, plus positive `USD_INR` and dated `FX_DATE`.
- **Pricing (`gemini-omni-1.2-flash`, Paid Tier):** Input `$1.50 / 1M`, Text output (incl. thoughts) `$9.00 / 1M`, Video output (with native audio) `$12.00 / 1M`; 24 fps video rates `360p = 1,931`, `720p = 5,792`, `1080p = 8,688`, `4K = 17,376` tok/s.
- **Ledger & Crash Recovery (`omni.py`):** Atomic OS-locked `cost_log.json` with `fsync` + `os.replace()`, conservative reservations, confirmed pre-ID `400/401/403/404/413/422/429` reservation release, ambiguous timeout/408/5xx lock (blocks duplicate billing until reconciled), SDK auto-retries disabled (`attempts: 1`), and 1 shared correction limit per take.
- **Honesty & Verification Boundary:** All offline code, payload serialization (`google-genai==3.11.1`), CV analysis, and FFmpeg assembly are locally testable without spending money. Live provider billing, exact billed image tokens, and model video fidelity remain unverified until an explicitly authorized live pilot is executed.

Legacy `python -m zackdclose` remains available strictly for offline 30 fps plans/assemblies; paid legacy routes stay disabled to enforce `pipeline.py`'s budget gate.
