# 🖼 The Pitch Visualizer — From Words to Storyboard

A service that ingests narrative text, deconstructs it into key scenes, engineers visually-descriptive AI prompts, and generates a multi-panel storyboard with mood-aware imagery. Paste a startup pitch, customer success story, or any narrative — and watch it transform into a visual storyboard powered by AI image generation.

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.104-green)
![License](https://img.shields.io/badge/License-MIT-yellow)

---

## 📖 Project Description & Capabilities

The Pitch Visualizer solves the problem of turning text narratives into visual stories. It processes any multi-sentence text through a four-stage pipeline:

1. **Narrative Segmentation** — Algorithmically breaks input text into 3–7 balanced scenes using intelligent sentence merging, splitting, and grouping.
2. **Mood Detection** — Classifies each scene as positive, negative, dramatic, or neutral using keyword analysis, then injects mood-appropriate visual cues (lighting, color temperature, atmosphere) into prompts.
3. **Prompt Engineering** — Transforms raw scene text into richly descriptive image generation prompts with subject extraction, compositional framing, and user-chosen art style tokens. Optionally uses LLM refinement (GPT-3.5 / Gemini) for even higher quality prompts.
4. **AI Image Generation** — Sends engineered prompts to FLUX.1-schnell (via HuggingFace free inference API), DALL-E 3, or Stability AI to produce actual scene images. Falls back to PNG placeholders if no API is available.

### Key Features

- **6 Art Styles** — Digital Art, Watercolor, Photorealistic, Comic Book, Minimalist, Storybook. Style tokens are appended to every prompt for visual consistency across all panels.
- **Mood-Aware Imagery** — Positive scenes get warm golden lighting; negative scenes get muted tones and dramatic shadows; dramatic scenes get high-contrast cinematic compositions.
- **Parallel Generation** — All scenes are processed concurrently using `asyncio.gather`, making storyboard generation significantly faster than sequential processing.
- **Expandable Prompt Inspector** — Each panel in the UI has a "Show engineered prompt" button so you can see exactly how raw text was transformed into an image prompt.
- **Multiple Interfaces** — Polished web UI with staggered panel animations, REST API endpoints, CLI mode, and a streaming SSE endpoint for progressive panel-by-panel generation.
- **Graceful Degradation** — No image API? PNG placeholders. No LLM? Rule-based prompt engineering. No network? Full offline operation with local segmentation and placeholder images.

---

## 🚀 Setup & Execution

### Prerequisites

- Python 3.10+
- pip

### Step 1: Clone & Install

```bash
git clone https://github.com/tanishq21-08/Pitch-Visualizer.git
cd Pitch-Visualizer
python -m venv venv

# Activate virtual environment
# Linux/Mac:
source venv/bin/activate
# Windows:
venv\Scripts\activate

pip install -r requirements.txt
```

### Step 2: API Key Management

Create a `.env` file in the project root:

```bash
# Linux/Mac:
cp .env.example .env

# Windows:
copy .env.example .env
```

Open `.env` and configure your API keys:

```env
# Image generation backend: "openai" | "stability" | "huggingface" | "placeholder" | "auto"
IMAGE_BACKEND=auto

# Prompt refinement: "openai" | "gemini" | "rule_based" | "auto"
PROMPT_REFINER=auto

# API Keys — set at least one for real image generation
# HuggingFace (FREE — recommended for getting started)
# Get your token at: https://huggingface.co/settings/tokens
# Create a fine-grained token with "Make calls to Inference Providers" permission
HF_API_TOKEN=hf_your_token_here

# OpenAI (paid — for DALL-E 3 images and GPT-3.5 prompt refinement)
OPENAI_API_KEY=

# Stability AI (paid — for Stable Diffusion XL)
STABILITY_API_KEY=

# Google Gemini (free tier — for LLM-powered prompt refinement)
GEMINI_API_KEY=

# Server port
PORT=8001
```

**Recommended free setup:** Only `HF_API_TOKEN` is needed. HuggingFace provides free inference via FLUX.1-schnell with no credit card required. Get a token at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens) — create a fine-grained token and check "Make calls to Inference Providers."

**API key priority (auto mode):** The app tries image backends in this order: OpenAI DALL-E 3 → Stability AI → HuggingFace → PNG placeholder. It uses the first one that has a valid key set.

**Security:** The `.env` file contains secrets and is excluded from Git via `.gitignore`. Never commit it. The `.env.example` file (without real keys) is safe to commit and shows others what configuration is needed.

### Step 3: Run the Application

```bash
python app.py
# → Server starts at http://localhost:8001
```

Open your browser to [http://localhost:8001](http://localhost:8001), paste a narrative, choose an art style, and click "Generate Storyboard."

### Alternative: CLI Mode

```bash
python app.py --cli
```

### Alternative: Direct API Usage

```bash
curl -X POST http://localhost:8001/api/generate \
  -H "Content-Type: application/json" \
  -d '{
    "text": "The startup began in a garage. After months of work, they launched. Users loved it.",
    "style": "comic_book"
  }'
```

**API Endpoints:**

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Web UI |
| `/api/generate` | POST | Generate complete storyboard (JSON) |
| `/api/generate-stream` | POST | Stream scenes via Server-Sent Events |
| `/api/styles` | GET | List available art styles |
| `/api/health` | GET | Backend status and key availability |

---

## 🏗 Architecture

```
┌───────────────┐     ┌─────────────────────┐     ┌────────────────────────┐
│  Narrative     │────▶│ Scene Segmenter      │────▶│  Prompt Engineer        │
│  Text Input    │     │ (sentence split +    │     │  (Rule-based or         │
│  (UI / API)    │     │  merge + balance)    │     │   LLM-powered)          │
└───────────────┘     └─────────────────────┘     └──────────┬─────────────┘
                                                              │
                    ┌─────────────────────────────────────────┘
                    ▼
              ┌────────────────┐     ┌─────────────────────────┐
              │  Style Tokens   │────▶│  Image Generator          │──▶ 🖼 Panel
              │  (user-chosen)  │     │  (FLUX.1 / DALL-E /      │
              │                 │     │   SD / placeholder)       │
              └────────────────┘     └─────────────────────────┘
```

---

## 🎨 Design Choices & Prompt Engineering Methodology

### Prompt Engineering Pipeline

This is the core innovation of the project. Raw narrative text makes poor image prompts — "Sarah had been struggling with inventory management" tells an image model nothing about composition, lighting, or visual style. Our pipeline transforms it through five stages:

**Stage 1 — Mood Detection:**
Each scene is classified using keyword matching against four mood categories (positive, negative, dramatic, neutral). The detected mood drives visual cue injection:
- **Positive** → "warm golden lighting, uplifting atmosphere, bright colors"
- **Negative** → "dramatic shadows, muted tones, tension in the scene"
- **Dramatic** → "cinematic dramatic lighting, high contrast, epic composition"
- **Neutral** → "balanced lighting, professional setting, clear composition"

**Stage 2 — Subject Extraction:**
Capitalized words are identified as likely proper nouns or key subjects (e.g., "Sarah", "AI", "Series A") and used as visual anchors in the prompt.

**Stage 3 — Compositional Framing:**
The scene's position in the narrative determines its camera framing:
- Opening scenes → "establishing wide shot, setting the scene"
- Dramatic moments → "dynamic angle, close-up on key moment"
- Other scenes → "medium shot, focused composition"

**Stage 4 — Style Suffix:**
The user-chosen art style (e.g., "digital art style, clean lines, vibrant colors, professional illustration, 4k") is appended to every prompt, ensuring visual consistency across all panels in the storyboard.

**Stage 5 — Optional LLM Refinement:**
If an OpenAI or Gemini API key is available, the rule-based prompt is further refined by an LLM that adds artistic detail, better composition descriptions, and richer visual language. Falls back to rule-based output if no LLM is available.

**Example transformation:**
- **Input:** "Sarah had been struggling with inventory management for months."
- **Output:** "A vivid scene depicting: Sarah had been struggling with inventory management for months. Visual focus on Sarah. establishing wide shot, setting the scene. balanced lighting, professional setting, clear composition. digital art style, clean lines, vibrant colors, professional illustration, 4k"

### Narrative Segmentation Strategy

Rather than naive sentence splitting, the segmenter:
1. Splits text on sentence boundaries (`.!?`)
2. Merges short sentences (< 30 characters) with neighbors to avoid thin panels
3. Groups long texts into balanced chunks (target: 3–7 panels)
4. Splits overly-long segments at midpoints to maintain visual balance

This ensures every storyboard has well-proportioned panels regardless of input format.

### Visual Consistency via Style Tokens

The biggest challenge in AI storyboards is visual inconsistency between panels. Our solution: append identical style descriptors to every prompt in a storyboard. When you choose "Watercolor," every scene gets "watercolor painting style, soft edges, gentle color washes, artistic, handpainted look" — nudging the image model toward a cohesive aesthetic across all panels.

### Parallel Async Processing

Both prompt engineering and image generation run concurrently via `asyncio.gather`. A 5-scene storyboard fires all 5 image generation requests simultaneously instead of waiting for each one sequentially, reducing total generation time by ~4×.

### Graceful Degradation

Every component has a fallback: HuggingFace API fails → try Stability AI → try placeholder PNG. LLM refinement fails → use rule-based engineering. No API keys at all → full offline operation with local segmentation and mood-colored placeholder images.

---

## 📁 Project Structure

```
pitch-visualizer/
├── app.py                 # Main application (FastAPI + segmentation + prompt engineering + image gen)
├── requirements.txt       # Python dependencies
├── README.md              # This file
├── .env.example           # Environment variable template (safe to commit)
├── .env                   # Your actual API keys (git-ignored, never committed)
├── .gitignore             # Git ignore rules
├── templates/
│   └── index.html         # Web UI (Jinja2 template)
└── static/
    └── images/            # Generated images (auto-created at runtime)
```

---

## ⚙️ Configuration Reference

| Variable | Options | Default | Description |
|----------|---------|---------|-------------|
| `IMAGE_BACKEND` | `openai`, `stability`, `huggingface`, `placeholder`, `auto` | `auto` | Which image generation API to use |
| `PROMPT_REFINER` | `openai`, `gemini`, `rule_based`, `auto` | `auto` | Whether to use LLM for prompt refinement |
| `HF_API_TOKEN` | HuggingFace token | — | Free at huggingface.co/settings/tokens |
| `OPENAI_API_KEY` | OpenAI key | — | For DALL-E 3 + GPT-3.5 refinement |
| `STABILITY_API_KEY` | Stability AI key | — | For Stable Diffusion XL |
| `GEMINI_API_KEY` | Google Gemini key | — | For LLM prompt refinement |
| `PORT` | Any integer | `8001` | Server port |

---

## 📜 License

MIT
