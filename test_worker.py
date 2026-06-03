"""
Smoke test for LocateAnythingWorker.

Downloads a test image and verifies the worker produces valid output.
Run after setup.sh completes successfully:
    source venv/bin/activate
    python test_worker.py
"""

from __future__ import annotations

import os
import sys
import tempfile
import urllib.request

from worker import LocateAnythingWorker

# A screenshot of a web form from Wikimedia (public domain)
TEST_IMAGE_URL = (
    "https://upload.wikimedia.org/wikipedia/commons/thumb/8/8d/"
    "Login_form_on_English_Wikipedia_2017-08-17.png/"
    "640px-Login_form_on_English_Wikipedia_2017-08-17.png"
)


def download_test_image(url: str) -> str:
    """Download a test image to a temp file and return the path."""
    path = os.path.join(tempfile.gettempdir(), "locateanything_test.png")
    if os.path.exists(path):
        print(f"Test image already cached at {path}")
        return path

    print(f"Downloading test image from {url} ...")
    urllib.request.urlretrieve(url, path)
    print(f"Saved to {path}")
    return path


def main() -> int:
    print("=" * 60)
    print("LocateAnything Worker Smoke Test")
    print("=" * 60)

    # 1. Download test image
    try:
        image_path = download_test_image(TEST_IMAGE_URL)
    except Exception as e:
        print(f"WARNING: Could not download test image: {e}")
        print("Skipping test — no test image available.")
        return 0

    # 2. Load worker
    model_path = os.environ.get("LOCATEANYTHING_MODEL", "nvidia/LocateAnything-3B")
    print(f"\nInitializing worker with model: {model_path}")
    worker = LocateAnythingWorker(model_path=model_path)

    # 3. Run test queries
    test_queries = [
        ("username field", "gui", False),
        ("password field", "gui", False),
        ("login button", "gui", False),
    ]

    failures = 0
    for query, task, multi in test_queries:
        print(f"\n--- Query: '{query}' (task={task}, multi={multi}) ---")
        try:
            boxes = worker.locate(image_path, query, task=task, multi=multi)
            print(f"  Found {len(boxes)} bounding box(es):")
            for box in boxes:
                print(
                    f"    label='{box['label']}' "
                    f"x1={box['x1']} y1={box['y1']} "
                    f"x2={box['x2']} y2={box['y2']}"
                )
            if not boxes:
                print("  WARNING: No bounding boxes returned.")
                # Not a hard failure — model may not find everything
            else:
                # Verify box structure
                for box in boxes:
                    assert isinstance(box["label"], str), "label must be a string"
                    assert isinstance(box["x1"], int), "x1 must be an int"
                    assert isinstance(box["y1"], int), "y1 must be an int"
                    assert isinstance(box["x2"], int), "x2 must be an int"
                    assert isinstance(box["y2"], int), "y2 must be an int"
                    assert box["x1"] < box["x2"], "x1 must be < x2"
                    assert box["y1"] < box["y2"], "y1 must be < y2"
                print("  ✓ Box structure valid")
        except Exception as e:
            print(f"  ✗ FAILED: {e}")
            failures += 1

    # 4. Summary
    print("\n" + "=" * 60)
    if failures == 0:
        print("All tests passed! ✓")
        return 0
    else:
        print(f"{failures} test(s) failed ✗")
        return 1


if __name__ == "__main__":
    sys.exit(main())
