"""
pallet_detector_lc.py — LangChain-powered Warehouse Pallet Detector

Where LangChain is used (and WHY it helps):

  1. Pydantic output schemas        → type-safe, validated results instead of raw dicts
  2. ChatOllama (LangChain LLM)     → swappable, composable LLM interface
  3. LCEL chain (|)                 → clean, readable pipeline that's easy to extend
  4. PydanticOutputParser           → automatic JSON → validated Python object
  5. OutputFixingParser             → automatic retry/repair of malformed JSON using a
                                      lightweight text model (no re-running the vision model)

Usage:
    python pallet_detector_lc.py warehouse.jpg
    python pallet_detector_lc.py img1.jpg img2.jpg --model llava:13b
    python pallet_detector_lc.py warehouse.jpg --json-out results.json --verbose
"""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path
from typing import Optional

# ── LangChain imports ──────────────────────────────────────────────────────────
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.runnables import RunnableLambda
from langchain.output_parsers import OutputFixingParser

# ── Pydantic models for type-safe structured output ───────────────────────────
from pydantic import BaseModel, Field

# ─── Configuration ────────────────────────────────────────────────────────────

DEFAULT_VISION_MODEL = "llava:7b"
DEFAULT_FIX_MODEL    = "llama3.2:3b"   # lightweight text model for JSON repair

SYSTEM_PROMPT = (
    "You are a warehouse vision AI specialized in identifying pallets. "
    "When given an image, analyze it carefully and return ONLY a valid JSON object "
    "describing the pallets you detect. No extra text, no markdown, just raw JSON."
)

DETECTION_PROMPT = """Analyze this warehouse image and identify every pallet present.

Return ONLY a JSON object with this exact structure (no markdown, no code fences):
{{
  "pallet_count": <integer>,
  "pallets": [
    {{
      "id": 1,
      "location": "<where in the image, e.g. left foreground>",
      "type": "<wooden | plastic | euro | unknown>",
      "condition": "<good | damaged | heavily damaged | unknown>",
      "loaded": <true | false | null>,
      "notes": "<any extra observations>"
    }}
  ],
  "scene_summary": "<one-sentence description of the warehouse scene>"
}}

If no pallets are detected return:
{{"pallet_count": 0, "pallets": [], "scene_summary": "<description>"}}
"""


# ─── 1. Pydantic output schemas ───────────────────────────────────────────────
# LangChain benefit: structured, validated, auto-documented output.
# If the model returns {"condition": 42} it will fail loudly instead of silently.

class PalletInfo(BaseModel):
    """Describes a single detected pallet."""
    id: int                    = Field(description="Sequential pallet ID starting at 1")
    location: str              = Field(description="Position in the image, e.g. 'left foreground'")
    type: str                  = Field(description="Pallet material: wooden, plastic, euro, unknown")
    condition: str             = Field(description="Condition: good, damaged, heavily damaged, unknown")
    loaded: Optional[bool]     = Field(None, description="True if loaded with goods, False if empty, None if unclear")
    notes: str                 = Field("", description="Additional observations about the pallet")


class PalletDetectionResult(BaseModel):
    """Full detection result for one image."""
    pallet_count: int          = Field(description="Total number of pallets detected")
    pallets: list[PalletInfo]  = Field(description="One entry per detected pallet")
    scene_summary: str         = Field(description="One-sentence summary of the warehouse scene")


# ─── 2. Image loader helper ───────────────────────────────────────────────────

def load_image_as_base64(image_path: str) -> str:
    """Read an image file and return its base64-encoded bytes."""
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")
    if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".gif"}:
        raise ValueError(f"Unsupported image format: {path.suffix}")
    return base64.b64encode(path.read_bytes()).decode("utf-8")


# ─── 3. LCEL chain builder ────────────────────────────────────────────────────
# LangChain benefit: the | operator composes steps into a single Runnable.
# You can insert logging, caching, or retry middleware without changing the core logic.

def _build_messages(inputs: dict) -> list:
    """Convert an image path into a list of LangChain messages."""
    image_b64 = load_image_as_base64(inputs["image_path"])
    return [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=[
            {"type": "text", "text": DETECTION_PROMPT},
            {
                "type": "image_url",
                "image_url": f"data:image/jpeg;base64,{image_b64}",
            },
        ]),
    ]


def build_detection_chain(
    vision_model: str = DEFAULT_VISION_MODEL,
    fix_model: str    = DEFAULT_FIX_MODEL,
    auto_fix: bool    = True,
):
    """
    Build and return the LCEL detection chain.

    Pipeline:
        RunnableLambda(_build_messages)   — image path → LangChain messages
            | ChatOllama(vision_model)    — messages → raw LLM text (with image)
            | parser                      — raw text → PalletDetectionResult Pydantic object

    If auto_fix=True, wraps the parser with OutputFixingParser so that malformed
    JSON is automatically repaired by fix_model (a cheap text-only model) rather
    than crashing or re-running the expensive vision model.
    """
    # 4. PydanticOutputParser — parses + validates JSON into a typed Python object
    base_parser = PydanticOutputParser(pydantic_object=PalletDetectionResult)

    if auto_fix:
        # 5. OutputFixingParser — retries/repairs bad JSON with a lightweight LLM
        fix_llm = ChatOllama(model=fix_model, temperature=0)
        parser  = OutputFixingParser.from_llm(parser=base_parser, llm=fix_llm)
    else:
        parser = base_parser

    vision_llm = ChatOllama(model=vision_model)

    # LCEL chain — each step is a Runnable connected with |
    chain = RunnableLambda(_build_messages) | vision_llm | parser
    return chain


# ─── Display helper ───────────────────────────────────────────────────────────

def pretty_print_result(result: PalletDetectionResult, image_path: str):
    print("\n" + "═" * 60)
    print("  PALLET DETECTION REPORT  (LangChain)")
    print(f"  Image: {image_path}")
    print("═" * 60)
    print(f"\n📦  Pallets detected: {result.pallet_count}")
    print(f"🏭  Scene: {result.scene_summary}\n")
    for p in result.pallets:
        print(f"  ── Pallet #{p.id} ──────────────────────────")
        print(f"     Location : {p.location}")
        print(f"     Type     : {p.type}")
        print(f"     Condition: {p.condition}")
        loaded_str = "Yes" if p.loaded is True else ("No" if p.loaded is False else "Unknown")
        print(f"     Loaded   : {loaded_str}")
        if p.notes:
            print(f"     Notes    : {p.notes}")
    print()


# ─── Public API ───────────────────────────────────────────────────────────────

def detect_pallets(
    image_path: str,
    vision_model: str = DEFAULT_VISION_MODEL,
    fix_model: str    = DEFAULT_FIX_MODEL,
    verbose: bool     = False,
) -> PalletDetectionResult:
    """
    Analyze a warehouse image and return a validated PalletDetectionResult.

    This function is importable by warehouse_agent.py and other modules.
    """
    print(f"\n🔍 Analyzing: {image_path}  [model={vision_model}]")
    chain = build_detection_chain(vision_model=vision_model, fix_model=fix_model)
    result: PalletDetectionResult = chain.invoke({"image_path": image_path})

    if verbose:
        print("─── Validated result (Pydantic) ──────────────────────")
        print(result.model_dump_json(indent=2))
        print("──────────────────────────────────────────────────────\n")

    return result


# ─── CLI ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        prog="pallet_detector_lc",
        description="LangChain-powered warehouse pallet detector (Pydantic output + LCEL).",
    )
    parser.add_argument("images", nargs="+", metavar="IMAGE")
    parser.add_argument("--model",      default=DEFAULT_VISION_MODEL,
                        help="Ollama vision model (default: llava:7b)")
    parser.add_argument("--fix-model",  default=DEFAULT_FIX_MODEL,
                        help="Ollama text model for JSON repair (default: llama3.2:3b)")
    parser.add_argument("--no-fix",     action="store_true",
                        help="Disable the OutputFixingParser")
    parser.add_argument("--json-out",   metavar="FILE",
                        help="Save results as JSON to this file")
    parser.add_argument("--verbose", "-v", action="store_true")
    args = parser.parse_args()

    all_results = []
    for img in args.images:
        try:
            result = detect_pallets(
                img,
                vision_model=args.model,
                fix_model=args.fix_model,
                verbose=args.verbose,
            )
            pretty_print_result(result, img)
            all_results.append({"image": img, "result": result.model_dump()})
        except (FileNotFoundError, ValueError) as e:
            print(f"\n❌ Skipping {img}: {e}")
            all_results.append({"image": img, "error": str(e)})

    if args.json_out:
        out = Path(args.json_out)
        out.write_text(json.dumps(all_results, indent=2))
        print(f"💾 Results saved to: {out.resolve()}")


if __name__ == "__main__":
    main()
