"""Gemini platform video requests, estimated costs, and resumable interactions."""

import base64
import hashlib
import math
import time
from urllib.parse import quote, urlsplit

from .media import probe
from .planning import read_json, write_json

MODEL = "gemini-omni-1.2-flash"
VIDEO_HOST = "https://aiplatform.googleapis.com"
STORAGE_HOST = "https://storage.googleapis.com"
OUTPUT_RATE = 0.07
IMAGE_RATE = 1120 * 1.50 / 1_000_000


def requests_for(plan, folder, model):
    requests = []
    for shot in plan["shots"]:
        operation = shot["operation"]
        frames = shot["frames"]
        limits = {"text_to_video": (0, 0, 15), "reference_to_video": (1, 10, 15),
                  "image_to_video": (2, 2, 10)}
        if operation not in limits:
            raise ValueError(f"Unsupported operation: {operation}")
        minimum, maximum, duration_limit = limits[operation]
        if not minimum <= len(frames) <= maximum:
            raise ValueError(f'{shot["id"]} has the wrong number of frames for {operation}.')
        seconds = max(3, math.ceil(round(shot["end"] - shot["start"], 6)))
        if seconds > duration_limit:
            raise ValueError(f'{shot["id"]} exceeds the {duration_limit}s limit for {operation}.')
        prompt = (folder / shot["prompt_file"]).read_text(encoding="utf-8-sig").strip()
        if not prompt:
            raise ValueError(f'Empty prompt for {shot["id"]}.')
        assets = []
        for relative in frames:
            path = folder / relative
            data = path.read_bytes()
            if not data.startswith(b"\x89PNG\r\n\x1a\n") or len(data) > 30_000_000:
                raise ValueError(f"Reference must be a PNG under 30 MB: {path}")
            assets.append({"path": relative, "sha256": hashlib.sha256(data).hexdigest()})
        requests.append({
            "shot": shot["id"], "operation": operation, "assets": assets,
            "estimated_media_usd": round(seconds * OUTPUT_RATE + len(assets) * IMAGE_RATE, 4),
            "body": {
                "model": model, "background": True,
                "input": [{"type": "text", "text": prompt}],
                "response_format": [{"type": "video", "delivery": "inline", "aspect_ratio": "9:16",
                                     "resolution": "720p", "duration": f"{seconds}s"}],
                "generation_config": {"video_config": {"task": operation}},
            },
        })
    return requests


def output_parts(response, kind):
    return [
        part for step in response.get("steps", []) if step.get("type") == "model_output"
        for part in step.get("content", []) if part.get("type") == kind
    ]


class ApiError(RuntimeError):
    def __init__(self, message, status=None, terminal=False):
        super().__init__(message)
        self.status = status
        self.terminal = terminal


class Omni:
    def __init__(self, *args):
        raise ValueError('Live requests require the budgeted pipeline.py entry point.')


def generate(folder, requests, project, bucket, approve_upload, regenerate):
    log_path = folder / "generation.json"
    log = read_json(log_path) if log_path.exists() else {}
    if any(item["assets"] for item in requests) and not (approve_upload and bucket):
        raise ValueError("Reference generation needs --allow-reference-upload and --bucket.")
    target = folder / "clips"
    target.mkdir(exist_ok=True)
    client = None
    for item in requests:
        shot = item["shot"]
        path = target / f"{shot}.mp4"
        previous = log.get(shot, {})
        identity = {"request": item, "project": project, "bucket": bucket}
        same_request = previous.get("identity") == identity
        if previous.get("status") == "complete" and same_request and shot != regenerate and path.is_file():
            probe(path)
            print(f"{shot}: reusing validated clip")
            continue
        if previous.get("status") == "submitting":
            raise ValueError(f"{shot}: a prior submission has no provider ID. Check Google Cloud before retrying.")
        if previous.get("status") == "submitted" and not same_request:
            raise ValueError(f"{shot}: restore the prior request settings and resume its pending interaction first.")
        if previous.get("status") == "failed" and same_request and shot != regenerate:
            raise ValueError(f"{shot}: the previous job failed. Use --regenerate {shot} to submit a new job.")
        if client is None:
            client = Omni(project, bucket)
        record = previous if previous.get("status") == "submitted" else {"identity": identity}
        log[shot] = record
        try:
            if "interaction_id" not in record:
                body = dict(item["body"])
                body["input"] = body["input"] + [client.upload_frame(folder, asset) for asset in item["assets"]]
                record.update(status="submitting", body=body)
                write_json(log_path, log)
                try:
                    response = client.submit(body)
                except ApiError as error:
                    if error.status in {400, 401, 403, 404, 413, 422}:
                        record["status"] = "rejected"
                    raise
                interaction_id = response.get("id")
                if not interaction_id:
                    raise ApiError("The submission returned no provider interaction ID.")
                record.update(status="submitted", interaction_id=interaction_id)
                write_json(log_path, log)
            response = client.poll(record["interaction_id"])
            temp = path.with_suffix(".partial.mp4")
            temp.write_bytes(client.video_bytes(response))
            record["video"] = probe(temp)
            temp.replace(path)
            record.update(status="complete", clip=str(path), usage=response.get("usage"))
            record.pop("error", None)
            write_json(log_path, log)
            print(f"{shot}: saved {path}")
        except (ApiError, ValueError, OSError) as error:
            if isinstance(error, ApiError) and error.terminal:
                record["status"] = "failed"
            record["error"] = str(error)
            write_json(log_path, log)
            raise

