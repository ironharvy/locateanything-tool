# LocateAnything Tool

Agent-callable visual grounding using NVIDIA's [LocateAnything-3B](https://huggingface.co/nvidia/LocateAnything-3B). Runs on an RTX 4090 (24 GB VRAM) with BF16 precision (~6 GB).

## Quick Start

```bash
# 1. One-shot setup (creates venv, installs deps, downloads model)
bash setup.sh

# 2. Activate venv
source venv/bin/activate

# 3. Run a smoke test
python test_worker.py
```

## Usage

### Python API (worker.py)

```python
from worker import LocateAnythingWorker

worker = LocateAnythingWorker("nvidia/LocateAnything-3B")

# Locate a single element
boxes = worker.locate("screenshot.png", "email field")
# => [{"label": "email field", "x1": 120, "y1": 340, "x2": 580, "y2": 390}]

# Locate all matching elements
boxes = worker.locate("gui.png", "all buttons")
# => [{"label": "button", "x1": 100, "y1": 200, "x2": 300, "y2": 260}, ...]

# Object detection by category
boxes = worker.detect("photo.jpg", ["person", "car"])
```

### HTTP Server (server.py)

```bash
python server.py
# Server running on http://0.0.0.0:8765

# Call from any agent:
curl -X POST http://localhost:8765/locate \
  -H "Content-Type: application/json" \
  -d '{"image": "screenshot.png", "query": "submit button"}'
```

The server also accepts base64-encoded images:

```bash
curl -X POST http://localhost:8765/locate \
  -H "Content-Type: application/json" \
  -d '{"image": "<base64-encoded-image>", "query": "search bar"}'
```

## Output Format

All methods return a list of bounding boxes in pixel coordinates:

```json
[
  {
    "label": "submit button",
    "x1": 450,
    "y1": 820,
    "x2": 610,
    "y2": 860
  }
]
```

## Requirements

- Linux with NVIDIA GPU (RTX 4090 or similar, 24 GB VRAM recommended)
- CUDA 12.x
- Python 3.11+
- ~6 GB VRAM for BF16 inference

## Model Info

- **Model**: [nvidia/LocateAnything-3B](https://huggingface.co/nvidia/LocateAnything-3B)
- **Code**: [NVlabs/Eagle](https://github.com/NVlabs/Eagle/tree/main/Embodied)
- **License**: NVIDIA License (non-commercial research use only)
- **Architecture**: MoonViT vision encoder + Qwen2.5-3B language decoder
- **Key Feature**: Parallel Box Decoding (PBD) for fast coordinate prediction

## Files

| File | Purpose |
|------|---------|
| `setup.sh` | One-shot venv creation, dependency install, model download |
| `requirements.txt` | Python dependencies |
| `worker.py` | Core worker: loads model once, exposes `locate()` / `detect()` |
| `server.py` | FastAPI HTTP wrapper (optional) |
| `test_worker.py` | Smoke test — downloads a test image and validates output |
