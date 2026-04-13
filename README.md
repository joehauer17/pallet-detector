# 🏭 Warehouse Pallet Detector

Detect and describe pallets in warehouse images using a **local multimodal LLM** (LLaVA) served by [Ollama](https://ollama.com) — no cloud APIs, no data leaves your machine.

---

## Features

| Feature | Details |
|---|---|
| **Local & private** | Runs entirely on your machine via Ollama |
| **Structured output** | Returns clean JSON: count, location, type, condition, load status |
| **Batch processing** | Analyze multiple images in one command |
| **JSON export** | Save results to a file for downstream pipelines |
| **CLI + importable** | Use from the command line or import as a Python module |
| **LangChain integration** | Typed Pydantic output, LCEL chain, OutputFixingParser, and an agentic assistant |

---

## Project Structure

```
pallet-detector/
├── pallet_detector.py      # Core detection — raw ollama client, CLI
├── pallet_detector_lc.py   # LangChain version — LCEL chain, Pydantic output
├── warehouse_agent.py      # LangChain agent — natural-language warehouse assistant
├── demo.py                 # Quick smoke-test / demo runner
├── requirements.txt        # Python dependencies
└── README.md
```

---

## Prerequisites

### 1. Install Ollama
Download from [https://ollama.com/download](https://ollama.com/download) and install it.

### 2. Pull the models
```bash
# Vision model — analyzes warehouse images
ollama pull llava:7b

# Already installed on your machine — used as the agent brain + JSON fixer
# ollama pull llama3.2:3b   (skip if already present)
```

> Other supported vision models: `llava:13b`, `llava-llama3`, `llava-phi3`

### 3. Install Python dependencies
```bash
cd pallet-detector
pip install -r requirements.txt
```

---

## Quick Start

### Run the demo
```bash
python demo.py
```

### Analyze your own image (original, no LangChain)
```bash
python pallet_detector.py warehouse.jpg
python pallet_detector.py img1.jpg img2.jpg --json-out results.json
python pallet_detector.py warehouse.jpg --model llava:13b --verbose
```

### Analyze with LangChain (Pydantic-validated output)
```bash
python pallet_detector_lc.py warehouse.jpg
python pallet_detector_lc.py warehouse.jpg --verbose
```

### Natural-language warehouse assistant (LangChain agent)
```bash
python warehouse_agent.py                                          # interactive chat
python warehouse_agent.py --query "Any damaged pallets in ./images?"
python warehouse_agent.py --images-dir ./images                   # folder hint
```

---

## Example Output

```
════════════════════════════════════════════════════════════
  PALLET DETECTION REPORT
  Image: warehouse.jpg
════════════════════════════════════════════════════════════

Pallets detected: 3
Scene: A busy warehouse aisle with stacked wooden pallets along the left wall.

  -- Pallet #1 --
     Location : left foreground
     Type     : wooden
     Condition: good
     Loaded   : Yes
     Notes    : Shrink-wrapped boxes stacked ~1.5 m high

  -- Pallet #2 --
     Location : center middle
     Type     : euro
     Condition: damaged
     Loaded   : No
     Notes    : One broken bottom board visible
```

---

## JSON Output Schema

```json
{
  "pallet_count": 2,
  "pallets": [
    {
      "id": 1,
      "location": "left foreground",
      "type": "wooden",
      "condition": "good",
      "loaded": true,
      "notes": "Shrink-wrapped boxes stacked ~1.5 m high"
    }
  ],
  "scene_summary": "A busy warehouse aisle with stacked wooden pallets."
}
```

---

## Use as a Python Module

```python
# Original (raw ollama client)
from pallet_detector import detect_pallets, pretty_print_result

result = detect_pallets("warehouse.jpg", model="llava:7b")
pretty_print_result(result, "warehouse.jpg")
print(result["pallet_count"])

# LangChain version (Pydantic-validated)
from pallet_detector_lc import detect_pallets as detect_pallets_lc

result = detect_pallets_lc("warehouse.jpg")  # returns PalletDetectionResult
print(result.pallet_count)
for pallet in result.pallets:
    print(pallet.type, pallet.condition)
```

---

## LangChain Integration

Two files extend the project with LangChain, adding composability, type safety, and agentic natural-language control.

### Where LangChain is used

| Feature | File | LangChain Component | Benefit |
|---|---|---|---|
| **Type-safe output** | `pallet_detector_lc.py` | `PydanticOutputParser` | Results validated as `PalletDetectionResult`, not a raw dict |
| **LCEL chain** | `pallet_detector_lc.py` | `RunnableLambda / ChatOllama / parser` | Composable pipeline — add caching, logging, retry in one line |
| **JSON auto-repair** | `pallet_detector_lc.py` | `OutputFixingParser` | Malformed JSON fixed by `llama3.2:3b` without re-running the expensive vision model |
| **Swappable LLM** | `pallet_detector_lc.py` | `ChatOllama` | One-line model swap |
| **Vision tool** | `warehouse_agent.py` | `@tool` decorator | Wraps detection so an agent can call it autonomously |
| **Folder scan tool** | `warehouse_agent.py` | `@tool` decorator | Agent discovers images without being told explicit paths |
| **Aggregate tool** | `warehouse_agent.py` | `@tool` decorator | Rolls up multi-image stats into a plain-English summary |
| **Agent reasoning** | `warehouse_agent.py` | `create_tool_calling_agent` + `AgentExecutor` | `llama3.2:3b` plans which tools to call and in what order |
| **Multi-turn memory** | `warehouse_agent.py` | `MessagesPlaceholder` + `chat_history` | Remembers previous turns for follow-up questions |

### Two-model architecture

```
User (natural language)
      |
      v
llama3.2:3b  <-- AgentExecutor  (fast, good at tool-calling + reasoning)
      |
      +---> detect_pallets_in_image  ---> llava:7b  (slow, sees images)
      +---> list_images_in_folder    ---> filesystem
      +---> summarize_detection_results -> pure Python
      |
      v
llama3.2:3b synthesizes all tool outputs --> Answer
```

**Why split?** `llava:7b` is great at *seeing* images but poor at multi-step reasoning. `llama3.2:3b` (already on your machine) is fast and excellent at tool-calling and summarizing JSON. Together they are more capable and cheaper than running llava for everything.

### Example agent session

```
You: Check all images in ./images and tell me how many pallets there are total

[Agent] Calling list_images_in_folder("./images")
  -> Found 3 images: aisle1.jpg, dock2.jpg, storage3.jpg

[Agent] Calling detect_pallets_in_image("aisle1.jpg")   -> 4 pallets
[Agent] Calling detect_pallets_in_image("dock2.jpg")    -> 2 pallets
[Agent] Calling detect_pallets_in_image("storage3.jpg") -> 7 pallets

[Agent] Calling summarize_detection_results(...)
  -> Scanned 3 images. Total: 13 pallets.
     Condition: good x9, damaged x3, heavily damaged x1
     Type: wooden x8, euro x3, plastic x2