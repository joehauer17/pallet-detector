"""
warehouse_agent.py — Natural-language Warehouse Assistant via LangChain Agent

Architecture (two-model split):
  ┌─────────────────────────────────────────────────────────┐
  │  User (natural language)                                │
  │        ↓                                                │
  │  llama3.2:3b  ← AgentExecutor (reasoning + tool calls) │
  │        ↓  calls tools as needed                         │
  │  Tool: detect_pallets_in_image → llava:7b (vision)     │
  │  Tool: list_images_in_folder   → filesystem scan       │
  │        ↓                                                │
  │  llama3.2:3b  ← synthesizes tool outputs → Answer      │
  └─────────────────────────────────────────────────────────┘

Why this split?
  • llava:7b  is great at seeing images but slow and poor at reasoning/synthesis
  • llama3.2:3b is fast, good at tool-calling and summarizing JSON data
  • Together they're more capable AND cheaper than running llava for everything

LangChain features used:
  • @tool decorator          — wraps Python functions as LLM-callable tools
  • create_tool_calling_agent — ReAct-style agent that calls tools via JSON
  • AgentExecutor            — runs the agent loop, handles tool dispatch
  • ChatPromptTemplate        — structured system/user/scratchpad prompt
  • MessagesPlaceholder       — enables conversation history (multi-turn)
  • ConversationBufferMemory  — stores chat history across turns (optional)

Usage:
    python warehouse_agent.py                       # interactive chat
    python warehouse_agent.py --query "Are there any damaged pallets in ./images?"
    python warehouse_agent.py --images-dir ./images # pre-load image list context
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

# ── LangChain imports ──────────────────────────────────────────────────────────
from langchain_ollama import ChatOllama
from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, AIMessage
from langchain.memory import ConversationBufferMemory

# ── Vision chain (from our LangChain detector) ────────────────────────────────
from pallet_detector_lc import (
    build_detection_chain,
    DEFAULT_VISION_MODEL,
    DEFAULT_FIX_MODEL,
    PalletDetectionResult,
)

# ─── Configuration ────────────────────────────────────────────────────────────

AGENT_MODEL  = "llama3.2:3b"   # reasoning / tool-calling model
VISION_MODEL = DEFAULT_VISION_MODEL
FIX_MODEL    = DEFAULT_FIX_MODEL
IMAGE_EXTS   = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Lazy-init detection chain (avoids loading model at import time)
_detection_chain = None

def _get_chain():
    global _detection_chain
    if _detection_chain is None:
        _detection_chain = build_detection_chain(
            vision_model=VISION_MODEL,
            fix_model=FIX_MODEL,
        )
    return _detection_chain


# ─── LangChain Tools ──────────────────────────────────────────────────────────
# LangChain benefit: @tool converts a plain Python function into something the
# agent can discover, call, and pass structured arguments to automatically.

@tool
def detect_pallets_in_image(image_path: str) -> str:
    """
    Analyze a single warehouse image and detect all pallets in it.

    Returns a JSON string containing:
      - pallet_count: total pallets found
      - pallets: list of objects with id, location, type, condition, loaded, notes
      - scene_summary: one-sentence description of the scene

    Use this tool whenever the user asks about pallets in a specific image file.
    The input must be a valid path to an image (.jpg, .jpeg, .png, etc.).
    """
    try:
        result: PalletDetectionResult = _get_chain().invoke({"image_path": image_path})
        return result.model_dump_json(indent=2)
    except FileNotFoundError:
        return json.dumps({"error": f"Image not found: {image_path}"})
    except ValueError as e:
        return json.dumps({"error": str(e)})
    except Exception as e:
        return json.dumps({"error": f"Detection failed: {e}"})


@tool
def list_images_in_folder(folder_path: str) -> str:
    """
    List all image files (.jpg, .jpeg, .png, .bmp, .webp) in the given folder.

    Returns a newline-separated list of absolute image file paths.
    Use this before calling detect_pallets_in_image on multiple images,
    or when the user says something like "check all images in this directory".
    Input: an absolute or relative path to a folder/directory.
    """
    folder = Path(folder_path)
    if not folder.exists():
        return f"Folder not found: {folder_path}"
    if not folder.is_dir():
        return f"Not a directory: {folder_path}"

    images = [p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTS]
    if not images:
        return f"No image files found in: {folder_path}"

    paths = "\n".join(str(p.resolve()) for p in sorted(images))
    return f"Found {len(images)} image(s):\n{paths}"


@tool
def summarize_detection_results(results_json: str) -> str:
    """
    Summarize a collection of pallet detection results in plain English.

    Input: a JSON string that is a list of detection result objects
           (as returned by detect_pallets_in_image called multiple times).
    Returns a human-readable summary including:
      - total pallet count across all images
      - breakdown by condition (good / damaged / heavily damaged)
      - breakdown by type (wooden / plastic / euro)
      - any notable observations

    Use this after collecting results from multiple images.
    """
    try:
        data = json.loads(results_json)
    except json.JSONDecodeError:
        return "Could not parse the results JSON. Please pass valid JSON."

    if not isinstance(data, list):
        data = [data]

    total = 0
    conditions: dict[str, int] = {}
    types: dict[str, int]      = {}
    loaded_count = 0
    empty_count  = 0
    images_scanned = len(data)

    for entry in data:
        pallets = entry.get("pallets", [])
        total  += len(pallets)
        for p in pallets:
            cond = p.get("condition", "unknown").lower()
            typ  = p.get("type",      "unknown").lower()
            conditions[cond] = conditions.get(cond, 0) + 1
            types[typ]       = types.get(typ,  0) + 1
            if p.get("loaded") is True:
                loaded_count += 1
            elif p.get("loaded") is False:
                empty_count  += 1

    lines = [
        f"Scanned {images_scanned} image(s).",
        f"Total pallets detected: {total}",
        "",
        "Condition breakdown:",
    ]
    for cond, count in sorted(conditions.items()):
        lines.append(f"  • {cond}: {count}")
    lines += ["", "Type breakdown:"]
    for typ, count in sorted(types.items()):
        lines.append(f"  • {typ}: {count}")
    lines += [
        "",
        f"Loaded pallets : {loaded_count}",
        f"Empty pallets  : {empty_count}",
    ]
    return "\n".join(lines)


# ─── Agent builder ────────────────────────────────────────────────────────────

def build_warehouse_agent(agent_model: str = AGENT_MODEL) -> AgentExecutor:
    """
    Build the LangChain agent that reasons over warehouse images.

    LangChain features:
      • ChatOllama           — local Ollama LLM as the reasoning engine
      • ChatPromptTemplate   — system prompt + conversation history + scratchpad
      • MessagesPlaceholder  — injects dynamic chat history for multi-turn use
      • create_tool_calling_agent — agent that calls tools via structured JSON calls
      • AgentExecutor        — handles the think → call tool → observe → repeat loop
    """
    llm = ChatOllama(model=agent_model, temperature=0.1)

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """You are an expert warehouse management AI assistant.

Your job is to help users understand the state of pallets in their warehouse by analyzing images.

You have access to the following tools:
- detect_pallets_in_image: analyzes one image and returns pallet details
- list_images_in_folder: lists all images in a directory
- summarize_detection_results: aggregates multiple detection results into a summary

When the user asks about images or pallets:
1. If they mention a folder, first list the images in it.
2. Then detect pallets in each image (call the tool once per image).
3. If multiple images were analyzed, use summarize_detection_results to aggregate.
4. Always give a clear, actionable answer referencing actual findings.

Be concise and professional.""",
        ),
        MessagesPlaceholder("chat_history", optional=True),
        ("human", "{input}"),
        MessagesPlaceholder("agent_scratchpad"),
    ])

    tools = [
        detect_pallets_in_image,
        list_images_in_folder,
        summarize_detection_results,
    ]

    agent = create_tool_calling_agent(llm, tools, prompt)
    return AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=True,
        handle_parsing_errors=True,
        max_iterations=10,
    )


# ─── Interactive chat loop ────────────────────────────────────────────────────

def chat_loop(agent_executor: AgentExecutor):
    """Run an interactive multi-turn conversation with the warehouse agent."""
    chat_history: list = []

    print("\n" + "═" * 65)
    print("  🏭  Warehouse Assistant  (LangChain Agent)")
    print("  Powered by llama3.2:3b + llava:7b")
    print("  Type 'quit' or 'exit' to stop.")
    print("═" * 65 + "\n")

    example_queries = [
        "Check all images in ./images and tell me how many pallets there are",
        "Are there any damaged pallets in warehouse.jpg?",
        "Which image has the most pallets?",
        "How many empty pallets did you find across all images?",
    ]
    print("Example queries:")
    for q in example_queries:
        print(f"  → {q}")
    print()

    while True:
        try:
            user_input = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            break

        if not user_input:
            continue
        if user_input.lower() in {"quit", "exit", "q"}:
            print("Goodbye!")
            break

        try:
            response = agent_executor.invoke(
                {"input": user_input, "chat_history": chat_history}
            )
            answer = response.get("output", "No response.")
            print(f"\nAssistant: {answer}\n")

            # Update conversation history for multi-turn context
            chat_history.append(HumanMessage(content=user_input))
            chat_history.append(AIMessage(content=answer))

        except Exception as e:
            print(f"\n⚠  Error: {e}\n")


# ─── CLI ──────────────────────────────────────────────────────────────────────

def main():
    global VISION_MODEL, FIX_MODEL

    parser = argparse.ArgumentParser(
        prog="warehouse_agent",
        description="Natural-language warehouse assistant using a LangChain agent.",
    )
    parser.add_argument(
        "--query", "-q",
        metavar="QUERY",
        help="Run a single query and exit (non-interactive).",
    )
    parser.add_argument(
        "--images-dir",
        metavar="DIR",
        help="Hint the agent about a default images directory.",
    )
    parser.add_argument(
        "--agent-model",
        default=AGENT_MODEL,
        help=f"Ollama model to use as the reasoning agent (default: {AGENT_MODEL}).",
    )
    parser.add_argument(
        "--vision-model",
        default=VISION_MODEL,
        help=f"Ollama vision model for image analysis (default: {VISION_MODEL}).",
    )
    args = parser.parse_args()

    # Override global models if specified
    if args.vision_model != VISION_MODEL:
        VISION_MODEL = args.vision_model

    agent_executor = build_warehouse_agent(agent_model=args.agent_model)

    if args.query:
        query = args.query
        if args.images_dir:
            query += f" (images are located in: {args.images_dir})"
        response = agent_executor.invoke({"input": query, "chat_history": []})
        print(f"\nAnswer: {response.get('output', '')}\n")
    else:
        if args.images_dir:
            print(f"ℹ  Images directory hint: {args.images_dir}")
        chat_loop(agent_executor)


if __name__ == "__main__":
    main()
