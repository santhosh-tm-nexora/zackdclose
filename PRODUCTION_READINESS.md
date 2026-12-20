# ZackDClose Production Readiness Assessment & Pilot GO / NO-GO

**Assessment Date:** 2026-12-20  
**Scope:** Readiness of `D:\zackdclose` and `D:\zackdclose\runs\sniper-production-v2\` for a **paid 2-take pilot** (`gemini-omni-1.2-flash`, strict `--image-only` mode).  
**Evidence Base:** [FINAL_AUDIT_REPORT.md](file:///D:/zackdclose/FINAL_AUDIT_REPORT.md), **68 / 68 passing offline tests** (`unittest` 84.000s, `pytest` 75.75s, zero network calls), and independent artifact verification of `runs/sniper-production-v2/`.

---

## 1. Recommendation: **CONDITIONAL GO** for Paid 2-Take Pilot / **NO-GO** for Full 14-Take Run

| Scope | Verdict | Rationale |
|---|---|---|
| **Paid 2-Take Pilot (`shot_002,shot_003`, 360p draft, 7s total)** | **CONDITIONAL GO** | All offline safety gates, SDK 3.11.1 wire serialization, strict image-only validation, crash-safe ledger, preflight budget caps, and real FFmpeg post-production pass **68/68** tests. **GO is conditioned on completing the 3 mandatory pre-flight operator steps in Section 2 below** (most importantly fixing the mid-sentence narration split on `shot_002`/`shot_003`). |
| **Full 14-Take 360p / 720p Generation (`49s`, est. `$6.12` / `₹564.73`)** | **NO-GO (until pilot passes)** | Live `gemini-omni-1.2-flash` JSON adherence, billed token counts, cross-take narrator consistency, and clean-plate visual fidelity remain unverified on a billed account. Must pass all 6 `PILOT-01..06` criteria (including human review) before unlocking Workflows D, E, or F. |

---

## 2. Mandatory Pre-Flight Checklist Before Authorizing Any Live Spend

Complete **all 3 items** before running any paid command:

1. **Fix Mid-Sentence Narration Split in Pilot Prompts (Offline, ₹0):**
   - In `runs/sniper-production-v2/prompts/shot_002.txt` and `prompts/shot_003.txt`, proportional word splitting currently breaks mid-sentence (`"a figure. From above, the ridge spans"` -> `"two miles. Low on"`).
   - Edit `prompts/shot_002.txt` and `prompts/shot_003.txt` (and `plan.json` `lines` if needed) so each take speaks complete, self-contained clauses within its retained duration (`3.21s` for `shot_002`, `2.17s` for `shot_003`), then re-verify offline:
     ```powershell
     python pipeline.py --resume sniper-production-v2 --image-only --dry-run
     ```
2. **Configure Live Credentials & Dated FX Rate Privately:**
   - Set `GEMINI_API_KEY`, a live dated `USD_INR`, and `FX_DATE` (e.g., `2026-12-20`) in `.env` (never commit `.env` or print credentials).
3. **Explicitly Authorize Planning Cap & Run Ceiling:**
   - Default `PLANNING_INR = 20` is intentionally preserved. Full 3-batch planning for `sniper-production-v2` reserves **INR 55.96** (`$0.60632`, typical est. `INR 47.53`), so pre-flight validation will cleanly block Batch 1 until you explicitly pass `--max-planning-inr 56` (plus `--max-usd`, e.g., `--max-usd 2.00` for planning + 2-take 360p pilot + 1 correction reserve).

---

## 3. Exact Authorized Commands for the Paid 2-Take Pilot

```powershell
# Step 1 (Paid Planning — Workflow B; explicit INR cap override, stops before video gen)
python pipeline.py --resume sniper-production-v2 --image-only --approve-planning --allow-reference-upload --dry-run --max-planning-inr 56 --max-usd 2.00

# Step 2 (Inspect analysis.json, continuity.json, direction.json, verification.json, quality.json, prompts/*.txt)

# Step 3 (Paid 2-Take 360p Pilot — Workflow C; est. $0.21475 / ₹19.82, reserved $0.27035 / ₹24.95)
python pipeline.py --resume sniper-production-v2 --image-only --draft --pilot shot_002,shot_003 --approve-spend --allow-reference-upload --max-usd 2.00
```

---

## 4. Strict Status Matrix

### (a) Implemented & Offline Verified (68/68 Tests Green)
- **Zero-Spend & Zero-Leak Safety:** `--plan-only` and `--dry-run` (without `--approve-planning`) cannot invoke the SDK; `StrictOfflineGuardMixin` proves zero outbound sockets/urllib calls across all 68 tests.
- **SDK 3.11.1 Wire Fidelity:** Intercepted `httpx2.Client.send` tests prove exact `CreateModelInteraction` JSON payloads, `max_retries == 0`, zero `path` leaks, and pre-transport rejection of unsupported kwargs.
- **Image-Only Enforcement:** `0` `.mp4` refs in `runs/sniper-production-v2/`, `model == gemini-omni-1.2-flash` locked, PNG signature verified on disk & inline, `<= 6` refs, zero `previous_interaction_id`, `EDIT` blocked early with `REGEN` guidance.
- **Budget & Crash Recovery:** Upfront multi-batch INR 20 preflight block, explicit `--max-planning-inr` opt-in, atomic OS-locked `cost_log.json`, pre-ID 400/429 release & retry, 408/5xx/timeout ambiguity lock, `ContinuationInterruptedError` resume, shared `MAX_CORRECTIONS = 1`.
- **Pipeline Workflows A–G & Post-Production:** Editable `prompts/shot_XXX.txt` three-way sync + automatic `quality.json`/`state.json` invalidation, 2-take `--pilot`, `--direct-final` pilot gating, real FFmpeg two-pass linear EBU R128 `loudnorm`, reference-calibrated Pillow overlays, Windows-safe `.ass`/`.srt` captions, `comparison.mp4`, audio anomaly checks, and 10-dimension `evaluation.py` with `Critical` blocking.

### (b) Implemented but Live Unverified
- Live `gemini-omni-1.2-flash` JSON schema compliance during Workflow B planning.
- Live provider-reported token usage (image tiling token counts, thought-token billing semantics).
- Live generated video quality: character/wardrobe likeness (target soldier vs Canadian ghillie sniper), motion speed/acceleration fidelity, clean-plate compliance (zero hallucinated text/HUDs), and cross-take native narrator voice consistency.
- Live `background=True` polling behavior and error codes on a billed account.

### (c) Unsupported by the Selected API (`gemini-omni-1.2-flash`)
- Legacy prompt tags (`<FIRST_FRAME>`, `<LAST_FRAME>`, `<IMAGE_REF_0>`).
- Standalone audio inputs (`audio/*`), `generation_config.video_format`, deprecated `temperature`/`top_p`/`image_config`.
- Boundary interpolation `> 10s` or with `!= 2` images.
- Standalone draft-to-720p upscaling via Developer API (requires `--fresh-render`).

### (d) Remaining Engineering Work (Post-Pilot / Non-Blocking for Pilot)
- Sentence-boundary-aware narration splitting in `zackdclose/timeline.py:build()` (manual prompt edit required for pilot takes right now).
- Optional local forced-alignment integration (using installed `whisper`) to upgrade captions from `estimated_word_proportional` to `verified_speech_timestamps` after live audio is generated.
- Optional `max_output_tokens` cap on `--qa` calls to reduce conservative `$3.324288`/call reservation.

---

## 5. Pilot Exit Criteria (Required to Unlock Full Run / Workflow F)

Before authorizing Workflows D, E, or F (`--direct-final`):
1. **PILOT-01 (Critical):** Both `shot_002` and `shot_003` decode cleanly at 24 fps, 9:16, within `±0.08s` of requested duration, with valid audio.
2. **PILOT-02 (Critical):** Zero AI-rendered captions, distance counters, scope reticles, arrows, or watermarks.
3. **PILOT-03 (Critical, Human Review):** Consistent desert lighting/palette (`|dL*| <= 15`, HSV Bhattacharyya `<= 0.45`) and recognizable silhouette continuity.
4. **PILOT-04 (Major):** 2D optical-flow direction cosine `>= 0.35`, energy ratio `[0.55, 1.65]`, no late-clip collapse (`< 0.30`).
5. **PILOT-05 (Major, Human Review):** Clean spatial handoff from `shot_002` outgoing frame to `shot_003` incoming frame with zero unintended jump cuts.
6. **PILOT-06 (Critical, Human Review):** Spoken words complete inside retained duration (zero trimmed-tail bleed), `TP <= -1.0 dBTP`, no unintended BGM, and matching narrator voice timbre across both takes.
7. **Ledger Reconciliation:** `cost_log.json` shows `status == "done"`, zero `submitting` locks, and actual provider USD/INR matches expectations within budget ceiling.
