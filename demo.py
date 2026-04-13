"""
demo.py — Quick smoke-test for the pallet detector.

Downloads a public domain warehouse image and runs detection on it
so you can verify the pipeline works end-to-end without needing your own image.

Usage:
    python demo.py
    python demo.py --model llava:13b
"""

import argparse
import urllib.request
from pathlib import Path

from pallet_detector import detect_pallets, pretty_print_result

# A freely-licensed warehouse stock photo (Wikimedia Commons)
DEMO_IMAGE_URL = (
    "https://upload.wikimedia.org/wikipedia/commons/thumb/b/b9/"
    "Above_Gotham.jpg/320px-Above_Gotham.jpg"
)

# Use a local warehouse-ish image if it exists, otherwise fall back to the download
LOCAL_FALLBACK = Path("sample_warehouse.jpg")


def download_demo_image(dest: Path = Path("demo_image.jpg")) -> Path:
    if dest.exists():
        print(f"Using cached demo image: {dest}")
        return dest
    print(f"Downloading demo image → {dest} ...")
    urllib.request.urlretrieve(DEMO_IMAGE_URL, dest)
    print("Download complete.\n")
    return dest


def main():
    parser = argparse.ArgumentParser(description="Run a quick demo of the pallet detector.")
    parser.add_argument("--model", default="llava:7b", help="Ollama vision model to use.")
    parser.add_argument(
        "--image",
        default=None,
        help="Path to a custom image (skips the demo download).",
    )
    args = parser.parse_args()

    if args.image:
        image_path = args.image
    elif LOCAL_FALLBACK.exists():
        image_path = str(LOCAL_FALLBACK)
        print(f"Found local sample image: {image_path}")
    else:
        image_path = str(download_demo_image())

    result = detect_pallets(image_path, model=args.model, verbose=True)
    pretty_print_result(result, image_path)


if __name__ == "__main__":
    main()
