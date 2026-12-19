# ZackDClose

## Required planning review

Both modes start with a provisional offline plan. Generation requires a saved quality report covering the exact prompts, timeline and visual assets. A paid planning run performs scene analysis, timed direction for each beat and independent verification. Topic authoring shares the same ₹20 per-run planning allowance. The separate USD run ceiling still applies. Set a positive USD_INR and dated FX_DATE before live planning. The ledger counts reported token cost or the outstanding reservation at the exchange rate recorded for each call. The cap limits submissions using estimated input bounds and requested output limits. Provider billing may differ. Optional post-generation QA and video use the separate run budget.

After offline planning, the following **paid** example authorizes planning on an existing reference run and stops before video generation. Omit the upload flag for text-only original plans.

```powershell
python pipeline.py --resume local36 --approve-planning --allow-reference-upload --dry-run --max-usd 1
```

Inspect analysis.json, direction.json, verification.json and quality.json. Reference analysis uses ordered frame sheets. Unresolved issues, missing beat directions, placeholder descriptions or changes after verification prevent video generation. Use a fresh run for revised source cuts or scripts. Previous offline runs remain provisional until verified. A dry run without planning approval remains local.

From PowerShell, work in D:\zackdclose with Python 3.11+ and FFmpeg including libx264, AAC and subtitles. The new CLI uses Gemini Omni 1.2 Flash for all model calls. It keeps source cuts separate from generated takes and uses a 24 fps portrait edit timeline.

## Offline checks

```powershell
Set-Location D:\zackdclose
python -m unittest discover -s tests -v -b
python tests/demo_offline.py
python pipeline.py --run-id local30 --topic "why a siphon works" --plan-only
python pipeline.py --run-id local36 --ref-video runs\reference-fixture\source.mp4 --motion --dry-run
python pipeline.py --resume local36 --dry-run
```

The demo writes synthetic clips with a tone to runs\original-fixture and runs\reference-fixture. It uses its own test fixtures to exercise assembly, including comparison.mp4. Use dedicated run names. Planning saves plan.json, narration.txt, refs and request_manifest.json. Offline direction is provisional. Edit the prompt in each take in plan.json and repeat the dry run before approving. Replan from an edited script in a new run to update narration timing.

Use --script file.txt to preserve narration, --facts file.txt for local facts, --visual-brief "..." for appearance, --anchor image.png for a recurring subject and --sfx-only for effects without dialogue or music. For a reference use --ref-video file.mp4 with optional --duration 30, --motion or --boundary-frames. Override scene detection with --cuts cuts.json containing a sorted JSON array of seconds starting at zero and ending at the source duration. The detector estimates hard cuts. Source frame indices use average fps and are approximate on variable-rate footage. Inspect fast cuts, transitions, source captions and clean reference images before upload. The planner groups adjacent beats and reports padding. Generation timing and visual similarity need review.

## Live setup

```powershell
python -m pip install -r requirements-live.txt
Copy-Item .env.example .env -Confirm
```

Use the copy command only for a new configuration. Set GEMINI_API_KEY privately in .env or the environment. Set USD_INR and FX_DATE to a dated exchange rate. The CLI reads MAX_RUN_USD or --max-usd. Examples below use USD 8 as an illustrative ceiling. All live operations can incur charges. Approval flags apply to the commands where supplied. --allow-reference-upload permits sending the selected media including source frames and generated frames to Google. The SDK uses stored interactions for follow-up edits.

```powershell
python pipeline.py --run-id own --topic "How a bicycle freewheel works" --dry-run --approve-planning --max-usd 8
python pipeline.py --run-id ref --ref-video "D:\input\my reference.mp4" --motion --approve-planning --allow-reference-upload --dry-run --max-usd 8
python pipeline.py --resume own --draft --pilot shot_001 --approve-spend --max-usd 8
python pipeline.py --resume ref --draft --pilot shot_001 --allow-reference-upload --approve-spend --max-usd 8
```

--plan-only always works offline. --dry-run by itself performs no paid operations. With --approve-planning on a new run, it requests paid text direction and optional analysis of approved inputs. The video stage remains disabled. Use --resume with the same settings to recover a pending video interaction. To recover interrupted live planning before plan.json exists, repeat the exact original planning command and run ID. The ledger reuses the completed text outputs. If a text response fails validation, inspect the saved file and plan offline with the corrected script.

## Review and release

Inspect the sheets in review and play each draft with sound. Check the hook, action, cut placement, identity, direction, prop position, narrator, sound effects and final frame. Optional QA sends sample frames for semantic review. It cannot verify speech or continuous motion. Choose EDIT or REGEN once per take. Corrections invalidate the affected approvals. Repeat approval for each take. Review before continuing.

```powershell
python pipeline.py --resume ref --qa shot_001 --allow-reference-upload --approve-planning --max-usd 8
python pipeline.py --resume ref --review "EDIT shot_001 soften the shadows" --approve-spend --max-usd 8
python pipeline.py --resume ref --review "APPROVE shot_001"
python pipeline.py --resume ref --draft --allow-reference-upload --approve-spend --max-usd 8
python pipeline.py --resume ref --review "REGEN shot_002" --allow-reference-upload --approve-spend --max-usd 8
python pipeline.py --resume ref --review "APPROVE shot_002"
python pipeline.py --resume ref --final --pilot shot_001 --res 720p --fresh-render --allow-reference-upload --approve-spend --max-usd 8
python pipeline.py --resume ref --approve-final shot_001
python pipeline.py --resume ref --final --res 720p --fresh-render --allow-reference-upload --approve-spend --max-usd 8
python pipeline.py --resume ref --assemble --res 720p
```

Replace ref with your run name. --extend shot_002 can replace --draft for a pending 3–10 second take after an approved standalone draft. The model continues the stored video and the editor retains the new tail. Approve every final individually before assembly. Use --res 1080p for both final rendering and assembly when desired. This CLI requires explicit --fresh-render because standalone draft upscaling was not confirmed for the Developer API. A fresh render can change the appearance and sound.

Assembly preserves native sound, extracts native.mka and supports --narration voice.wav for replacement, --sfx-mix effects.mp3 for mixing and --captions timed.srt for burning captions. Copy-compatible clips use stream copy. Trimming, frame rate conversion, resizing or incompatible streams require normalization. Check commands.ps1, ffprobe.json, review.json and final_short.mp4. Review sheet measurements are inspection aids.

## Spending and recovery

Each request stores an estimate, reservation, request hash, settings, state, interaction ID when returned and provider usage in cost_log.json. Output-only prices use USD 12 per million video tokens. Input and text output use USD 1.50 and 9 per million. The current conservative reservation of USD 3.324288 per request uses 131072 input and 260640 output tokens priced at the highest output rate. It is a guard against uncertain usage, not the expected price. The local cap controls submissions and cannot guarantee an invoice total. Missing usage keeps the reservation. Estimates exclude taxes. The planning and QA examples are illustrative. Input estimates vary with media, text and retained history.

The CLI blocks ambiguous submissions. Verify them against Google billing before any manual reconciliation. Avoid deleting ledger rows or changing run IDs to retry a possibly submitted request. The CLI disables SDK retries. The local lock serializes writes to each run.

## API evidence and limits

Checked 2026-12-18 against [Developer API guide](https://aistudio.google.com/docs/omni), [pricing](https://aistudio.google.com/docs/pricing) and [model limits](https://docs.cloud.google.com/gemini/platform/models/gemini/omni-1-2-flash). Python SDK 3.11.1 serialization is checked offline when installed. An isolated .sdk directory, when present, takes precedence. All live operations remain unverified on a billed account. The SDK accepts text and video response formats. Service acceptance of text-only planning, JSON adherence, media combinations, asynchronous delivery and edit behavior still needs a pilot. The adapter expects inline video and stops on an unexpected response. No fallback model is used.

The earlier python -m zackdclose commands remain available for offline plans and historical 30 fps assemblies. Use pipeline.py for new runs. The earlier paid routes are disabled to enforce the budget gate. Keep the two run formats separate.
