"""
FastAPI HTTP server wrapping LocateAnythingWorker.

Start:
    python server.py

Endpoints:
    POST /locate  — accepts JSON with image (path or base64) and query.
    GET  /health  — returns worker status.
"""

from __future__ import annotations

import base64
import io
import os
import tempfile
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from worker import LocateAnythingWorker

app = FastAPI(title="LocateAnything Tool", version="1.0.0")

# Load model at startup
MODEL_PATH = os.environ.get("LOCATEANYTHING_MODEL", "nvidia/LocateAnything-3B")
DEVICE = os.environ.get("LOCATEANYTHING_DEVICE", "cuda")

print(f"Loading LocateAnything worker from {MODEL_PATH} ...")
worker = LocateAnythingWorker(model_path=MODEL_PATH, device=DEVICE)
print("Server ready.")


class LocateRequest(BaseModel):
    image: str  # file path, URL, or base64-encoded image
    query: str
    task: str = "gui"  # gui, object, text, point
    multi: bool = False


class BoundingBox(BaseModel):
    label: str
    x1: int
    y1: int
    x2: int
    y2: int


class LocateResponse(BaseModel):
    boxes: list[BoundingBox]


def _resolve_image(image_spec: str) -> str:
    """Resolve image input to a local file path.

    Accepts:
      - Existing file path
      - Base64-encoded image data (writes to temp file)
    """
    # Try as file path first
    if os.path.isfile(image_spec):
        return image_spec

    # Try as base64
    try:
        # Handle optional data:image/...;base64, prefix
        if "," in image_spec and image_spec.startswith("data:"):
            image_spec = image_spec.split(",", 1)[1]
        raw = base64.b64decode(image_spec)
        suffix = ".png"
        # Detect JPEG magic bytes
        if raw[:3] == b"\xff\xd8\xff":
            suffix = ".jpg"
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
        tmp.write(raw)
        tmp.close()
        return tmp.name
    except Exception:
        pass

    raise HTTPException(
        status_code=400,
        detail="image must be a valid file path or base64-encoded string",
    )


@app.get("/health")
async def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "model": MODEL_PATH,
        "device": DEVICE,
    }


@app.post("/locate", response_model=LocateResponse)
async def locate(req: LocateRequest) -> LocateResponse:
    """Locate objects in an image matching the query."""
    try:
        image_path = _resolve_image(req.image)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

    try:
        boxes = worker.locate(
            image_path,
            req.query,
            task=req.task,
            multi=req.multi,
        )
        # Clean up temp file if we created one
        if image_path.startswith(tempfile.gettempdir()):
            os.unlink(image_path)
    except Exception as e:
        if image_path.startswith(tempfile.gettempdir()):
            os.unlink(image_path)
        raise HTTPException(status_code=500, detail=str(e))

    return LocateResponse(
        boxes=[BoundingBox(**b) for b in boxes]
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8765)
