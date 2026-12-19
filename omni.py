"""Gemini Developer API adapter and crash-safe, per-run reservations."""
import base64
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from decimal import Decimal as D

from config import ROOT, MODEL, FX, FX_DATE, RATES, cost, money, PLANNING_INR, PLANNING_LIMITS
from zackdclose.planning import read_json, write_json
from zackdclose.media import probe


def digest(value: object) -> str:
    data = value if isinstance(value, bytes) else json.dumps(value, sort_keys=True).encode()
    return hashlib.sha256(data).hexdigest()


def amount(row: dict) -> D:
    return D(row.get("actual_usd") or row["reserve_usd"])


def metered(usage: dict) -> D | None:
    if not usage or usage.get("total_input_tokens") is None:
        return None
    outputs = usage.get("output_tokens_by_modality") or []
    if not outputs or usage.get("total_output_tokens") is None:
        return None
    video = sum(x["tokens"] for x in outputs if x["modality"] == "video")
    text = usage["total_output_tokens"] - video + (usage.get("total_thought_tokens") or 0)
    return cost(usage["total_input_tokens"], text, video) if text >= 0 else None


def create_client():
    if not os.getenv("GEMINI_API_KEY"):
        raise ValueError("Set GEMINI_API_KEY for live use.")
    if (ROOT / ".sdk").is_dir():
        sys.path.insert(0, str(ROOT / ".sdk"))
    from google import genai
    return genai.Client(api_key=os.environ["GEMINI_API_KEY"], vertexai=False,
                        http_options={"retry_options": {"attempts": 1}})


class Session:
    def __init__(self, folder: Path, args, client=None):
        self.folder = folder
        self.args = args
        self.path = folder / "cost_log.json"
        self.rows = read_json(self.path) if self.path.exists() else []
        self.client = client

    def committed(self) -> D:
        return sum((amount(row) for row in self.rows), D(0))

    def planning_spend(self) -> D:
        return sum((amount(row) * D(row["fx"]) for row in self.rows
                    if row["stage"] in PLANNING_LIMITS), D(0))

    def call(self, stage: str, prompt: str, assets: list[Path], output: Path,
             resolution: str = "", seconds: int = 0, previous: str = "") -> str:
        """Submit one bounded interaction or recover by ID. Unknown POSTs stay blocked."""
        args = self.args
        if args.plan_only or (args.dry_run and resolution):
            raise ValueError("Offline mode prevents submission.")
        if not (args.approve_spend if resolution else args.approve_planning):
            raise ValueError("Missing spending approval for this stage.")
        if assets and not args.allow_reference_upload:
            raise ValueError("Media submission requires --allow-reference-upload.")
        if not args.max_usd.is_finite() or args.max_usd <= 0:
            raise ValueError("Set a positive --max-usd cap.")
        content = [{"type": "text", "text": prompt}]
        inputs = len(prompt.encode())
        for path in assets:
            data = path.read_bytes()
            video = path.suffix == ".mp4"
            if not video and not data.startswith(b"\x89PNG\r\n\x1a\n"):
                raise ValueError("Expected PNG reference.")
            inputs += int(probe(path)["seconds"] * 5824 + 5824) if video else 1120
            content.append({"type": "video" if video else "image",
                            "mime_type": "video/mp4" if video else "image/png",
                            "data": base64.b64encode(data).decode()})
        if sum(len(x.get("data", "")) for x in content) > 19_000_000:
            raise ValueError("Inline media too large. Reduce the approved assets.")
        fmt = {"type": "text"}
        if resolution:
            fmt = dict(type="video", duration=f"{seconds}s", resolution=resolution, aspect_ratio="9:16")
        body = dict(model=MODEL, input=content, response_format=fmt, store=True, background=True)
        planning = stage in PLANNING_LIMITS
        if planning:
            if resolution or previous or any(p.suffix != ".png" for p in assets):
                raise ValueError("Planning permits only text and PNG inputs.")
            body["generation_config"] = {"max_output_tokens": PLANNING_LIMITS[stage]}
        if previous:
            body["previous_interaction_id"] = previous
        key = digest([stage, body])
        row = next((item for item in self.rows if item["key"] == key), None)
        if row and row["status"] == "done":
            if output.exists() and digest(output.read_bytes()) == row["hash"]:
                return row["id"]
            raise ValueError("Cached media changed or missing. Restore it before proceeding.")
        if any(item["status"] == "submitting" for item in self.rows):
            raise ValueError("Unconfirmed submission. Reconcile with provider before continuing.")
        if any(item["status"] == "pending" and item["key"] != key for item in self.rows):
            raise ValueError("Resume the pending request with its original settings first.")
        if row and row["status"] == "failed":
            raise ValueError("Provider job failed. Check cost_log.json before requesting a correction.")
        expected = cost(inputs, 0, RATES.get(resolution, 0) * seconds)
        # Reserve full published model context/output limits until usage is known.
        reserve = cost(131072, 0, 260640)
        if planning and not row:
            if not FX.is_finite() or FX <= 0 or not FX_DATE:
                raise ValueError("Set positive USD_INR and FX_DATE for the INR planning cap.")
            # Allow one token per prompt byte, image inputs, envelope and capped output.
            reserve = cost(inputs + 512, PLANNING_LIMITS[stage], 0)
            if self.planning_spend() + reserve * FX > PLANNING_INR:
                raise ValueError("INR 20 planning cap would be exceeded. No request submitted.")
        if not row and self.committed() + reserve > args.max_usd:
            raise ValueError(f"Cap exceeded. Conservative per-call reservation {money(reserve)}.")
        if self.client is None:
            self.client = create_client()
        if not row:
            row = dict(stage=stage, key=key, status="submitting", estimate_usd=str(expected),
                       reserve_usd=str(reserve), settings=fmt, model=MODEL, cap=str(args.max_usd),
                       fx=str(FX), fx_date=FX_DATE, output=str(output), prompt=prompt,
                       assets=[digest(path.read_bytes()) for path in assets], previous=previous)
            self.rows.append(row)
            write_json(self.path, self.rows)
            print(stage, "media/input estimate", money(expected), "reserved", money(reserve), flush=True)
        try:
            if not row.get("id"):
                response = self.client.interactions.create(**body)
                if not response.id:
                    raise ValueError("Provider returned no ID.")
                row.update(id=response.id, status="pending")
                write_json(self.path, self.rows)
            else:
                response = self.client.interactions.get(row["id"])
            deadline = time.monotonic() + 900
            while response.status in ("in_progress", "queued", "pending"):
                if time.monotonic() > deadline:
                    raise ValueError("Polling timeout. Resume with the same arguments.")
                time.sleep(6)
                response = self.client.interactions.get(row["id"])
            usage = response.usage.model_dump(mode="json") if response.usage else {}
            row["usage"] = usage
            actual = metered(usage)
            if actual is not None:
                row["actual_usd"] = str(actual)
                if row["fx_date"]:
                    row["actual_inr"] = str(actual * D(row["fx"]))
            if response.status != "completed":
                row["status"] = "failed"
                raise ValueError("Provider interaction did not complete.")
            data = (base64.b64decode(response.output_video.data, validate=True) if resolution
                    else response.output_text.encode())
            temp = output.with_suffix(".partial" + output.suffix)
            temp.write_bytes(data)
            if resolution:
                probe(temp)
            temp.replace(output)
            row.update(status="done", hash=digest(data))
            row.pop("error", None)
            write_json(self.path, self.rows)
            return row["id"]
        except Exception as error:
            response = getattr(error, "raw_response", None)
            code = getattr(error, "status_code", None) or getattr(error, "code", None) or getattr(response, "status_code", None)
            rejected = code in (400, 401, 403, 404, 413, 422, 429)
            if code is None:
                rejected = type(error).__name__ in ("RateLimitError", "BadRequestError")
            if not row.get("id") and rejected:
                row.update(status="failed", rejected=True)
                row["reserve_usd"] = "0"
            row["error"] = type(error).__name__
            write_json(self.path, self.rows)
            raise ValueError(f"{stage} stopped ({type(error).__name__}). Check cost_log.json.") from None
