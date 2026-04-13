"""
Warehouse Pallet Detector
Uses a local LLaVA multimodal model via Ollama to analyze images
and identify pallets in a warehouse setting.
"""

import base64
import json
import sys
from pathlib import Path

import ollama
import argparse


# ─── Configuration ────────────────────────────────────────────────────────────

DEFAULT_MODEL = "llava:7b"

SYSTEM_PROMPT = """You are a warehouse vision AI specialized in identifying pallets.
When given an image, you carefully analyze it and provide structured information about any pallets you detect.
Always respond in valid JSON format only — no extra text outside the JSON block."""

DETECTION_PROMPT = """Analyze this warehouse image and identify all pallets present.

For each pallet detected, provide:
- id: a sequential integer starting from 1
- location: describe where in the image it is (e.g., "left foreground", "center background")
- type: the pallet type if distinguishable (e.g., "wooden", "plastic", "euro", "unknown")
- condition: estimated condition ("good", "damaged", "heavily damaged", "unknown")
- loaded: whether the pallet appears loaded with goods (true / false / null if unclear)
- notes: any additional relevant observations (e.g., stacked, broken board, shrink-wrapped, etc.)

Respond ONLY with a JSON object in this format:
{
  "pallet_count": <integer>,
  "pallets": [
    {
      "id": 1,
      "location": "...",
      "type": "...",
      "condition": "...",
      "loaded": true,
      "notes": "..."
    }
  ],
  "scene_summary": "One-sentence summary of the warehouse scene."
}

If no pallets are detected, return:
{
  "pallet_count": 0,
  "pallets": [],
  "scene_summary": "..."
}
"""


# ─── Helpers ──────────────────────────────────────────────────────────────────

def load_image_as_base64(image_path: str) -> str:
    """Read an image file and return its base64-encoded string."""
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")
    if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".gif"}:
        raise ValueError(f"Unsupported image format: {path.suffix}")
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def parse_response(raw: str) -> dict:
    """Extract the JSON block from the model's response."""
    raw = raw.strip()
    # Strip markdown code fences if present
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
    try:
        return json.loads(raw)
    except json.JSONDecodeError as e:
        return {"error": f"Failed to parse model response as JSON: {e}", "raw": raw}


def pretty_print_result(result: dict, image_path: str):
    """Print detection results in a human-friendly format."""
    print("\n" + "═" * 60)
    print(f"  PALLET DETECTION REPORT")
    print(f"  Image: {image_path}")
    print("═" * 60)

    if "error" in result:
        print(f"\n⚠  Error: {result['error']}")
        print(f"\nRaw model output:\n{result.get('raw', '')}")
        return

    count = result.get("pallet_count", 0)
    pallets = result.get("pallets", [])
    summary = result.get("scene_summary", "N/A")

    print(f"\n📦  Pallets detected: {count}")
    print(f"🏭  Scene: {summary}\n")

    for pallet in pallets:
        print(f"  ── Pallet #{pallet.get('id')} ──────────────────────────")
        print(f"     Location : {pallet.get('location', 'N/A')}")
        print(f"     Type     : {pallet.get('type', 'N/A')}")
        print(f"     Condition: {pallet.get('condition', 'N/A')}")
        loaded = pallet.get("loaded")
        loaded_str = "Yes" if loaded is True else ("No" if loaded is False else "Unknown")
        print(f"     Loaded   : {loaded_str}")
        notes = pallet.get("notes", "")
        if notes:
            print(f"     Notes    : {notes}")
    print()


# ─── Core Detection ───────────────────────────────────────────────────────────

def detect_pallets(image_path: str, model: str = DEFAULT_MODEL, verbose: bool = False) -> dict:
    """
    Send the image to the local LLaVA model and return structured pallet info.

    Args:
        image_path: Path to the warehouse image.
        model:      Ollama model name to use (must support vision).
        verbose:    If True, print the raw model response.

    Returns:
        A dict with pallet detection results.
    """
    print(f"\n🔍 Analyzing image: {image_path}")
    print(f"   Model: {model}")
    print("   Please wait...\n")

    image_b64 = load_image_as_base64(image_path)

    response = ollama.chat(
        model=model,
        messages=[
            {
                "role": "system",
                "content": SYSTEM_PROMPT,
            },
            {
                "role": "user",
                "content": DETECTION_PROMPT,
                "images": [image_b64],
            },
        ],
    )

    raw_text = response["message"]["content"]

    if verbose:
        print("─── Raw model response ───────────────────────────────")
        print(raw_text)
        print("──────────────────────────────────────────────────────\n")

    return parse_response(raw_text)


# ─── Batch Mode ───────────────────────────────────────────────────────────────

def detect_batch(image_paths: list[str], model: str = DEFAULT_MODEL, verbose: bool = False) -> list[dict]:
    """Run pallet detection on multiple images."""
    results = []
    for path in image_paths:
        try:
            result = detect_pallets(path, model=model, verbose=verbose)
            pretty_print_result(result, path)
            results.append({"image": path, "result": result})
        except (FileNotFoundError, ValueError) as e:
            print(f"\n❌ Skipping {path}: {e}")
            results.append({"image": path, "error": str(e)})
    return results


# ─── CLI Entry Point ──────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pallet_detector",
        description="Detect pallets in warehouse images using a local LLaVA model.",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "images",
        nargs="+",
        metavar="IMAGE",
        help="Path(s) to one or more warehouse image files.",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"Ollama model to use (default: {DEFAULT_MODEL}).\nExamples: llava:7b, llava:13b, llava-llama3",
    )
    parser.add_argument(
        "--json-out",
        metavar="FILE",
        help="Save results as JSON to this file.",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Print the raw model response.",
    )
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    results = detect_batch(args.images, model=args.model, verbose=args.verbose)

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.write_text(json.dumps(results, indent=2))
        print(f"💾 Results saved to: {out_path.resolve()}")


if __name__ == "__main__":
    main()
