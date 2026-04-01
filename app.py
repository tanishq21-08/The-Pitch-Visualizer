"""
The Pitch Visualizer — From Words to Storyboard 🖼
====================================================
A service that ingests narrative text, deconstructs it into key moments,
generates enhanced visual prompts, and creates a multi-panel storyboard
using AI image generation.

Author: Kaustubh
"""

import os
import re
import json
import uuid
import base64
import logging
import asyncio
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import Optional

# Auto-load .env file if present
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # python-dotenv not installed, rely on system env vars

from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# Image generation backend: "openai" | "stability" | "huggingface" | "placeholder"
IMAGE_BACKEND = os.getenv("IMAGE_BACKEND", "auto")

# LLM for prompt refinement: "openai" | "gemini" | "local" | "rule_based"
PROMPT_REFINER = os.getenv("PROMPT_REFINER", "auto")

# API Keys (set via environment)
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
STABILITY_API_KEY = os.getenv("STABILITY_API_KEY", "")
HF_API_TOKEN = os.getenv("HF_API_TOKEN", "")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")

IMAGE_DIR = Path("static/images")
IMAGE_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Visual Style Presets
# ---------------------------------------------------------------------------

@dataclass
class VisualStyle:
    name: str
    suffix: str  # Appended to every image prompt for consistency
    description: str


VISUAL_STYLES = {
    "digital_art": VisualStyle(
        name="Digital Art",
        suffix="digital art style, clean lines, vibrant colors, professional illustration, 4k",
        description="Modern digital illustration with clean lines and vibrant colors",
    ),
    "watercolor": VisualStyle(
        name="Watercolor",
        suffix="watercolor painting style, soft edges, gentle color washes, artistic, handpainted look",
        description="Soft, artistic watercolor painting aesthetic",
    ),
    "photorealistic": VisualStyle(
        name="Photorealistic",
        suffix="photorealistic, cinematic lighting, 35mm film look, high detail, professional photography",
        description="Realistic, cinematic photo-quality imagery",
    ),
    "comic_book": VisualStyle(
        name="Comic Book",
        suffix="comic book style, bold outlines, halftone dots, dynamic composition, graphic novel art",
        description="Bold graphic novel / comic book aesthetic",
    ),
    "minimalist": VisualStyle(
        name="Minimalist",
        suffix="minimalist flat illustration, simple shapes, limited color palette, modern design, vector art",
        description="Clean, modern minimalist flat design",
    ),
    "storybook": VisualStyle(
        name="Storybook",
        suffix="children's storybook illustration, whimsical, warm lighting, cozy atmosphere, gouache painting",
        description="Warm, whimsical storybook illustration style",
    ),
}

DEFAULT_STYLE = "digital_art"


# ---------------------------------------------------------------------------
# Narrative Segmentation
# ---------------------------------------------------------------------------

@dataclass
class Scene:
    index: int
    text: str
    prompt: str = ""
    image_url: str = ""
    mood: str = ""
    setting: str = ""


def segment_narrative(text: str) -> list[Scene]:
    """
    Break narrative text into logical scenes.
    
    Strategy:
    1. Split by sentence boundaries
    2. Merge very short sentences with their neighbors
    3. Limit to 3-7 scenes for a good storyboard
    """
    # Split on sentence boundaries
    raw_sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    raw_sentences = [s.strip() for s in raw_sentences if s.strip()]

    if len(raw_sentences) <= 1:
        # Single sentence — split by clauses
        clauses = re.split(r'[,;]\s+', text.strip())
        clauses = [c.strip() for c in clauses if len(c.strip()) > 10]
        if len(clauses) >= 3:
            raw_sentences = clauses

    # Merge very short sentences (< 30 chars) with next
    merged = []
    buffer = ""
    for sent in raw_sentences:
        buffer = (buffer + " " + sent).strip() if buffer else sent
        if len(buffer) >= 30:
            merged.append(buffer)
            buffer = ""
    if buffer:
        if merged:
            merged[-1] += " " + buffer
        else:
            merged.append(buffer)

    # Limit to 3-7 scenes
    if len(merged) > 7:
        # Group sentences into ~5 panels
        chunk_size = max(1, len(merged) // 5)
        grouped = []
        for i in range(0, len(merged), chunk_size):
            grouped.append(" ".join(merged[i:i + chunk_size]))
        merged = grouped[:7]

    # Ensure at least 3 scenes by splitting longest
    while len(merged) < 3 and merged:
        longest_idx = max(range(len(merged)), key=lambda i: len(merged[i]))
        s = merged[longest_idx]
        mid = len(s) // 2
        # Find nearest space to midpoint
        space_pos = s.find(" ", mid)
        if space_pos == -1:
            space_pos = s.rfind(" ", 0, mid)
        if space_pos > 0:
            part1 = s[:space_pos].strip()
            part2 = s[space_pos:].strip()
            merged[longest_idx] = part1
            merged.insert(longest_idx + 1, part2)
        else:
            break

    scenes = [Scene(index=i, text=t) for i, t in enumerate(merged)]
    return scenes


# ---------------------------------------------------------------------------
# Prompt Engineering
# ---------------------------------------------------------------------------

# Mood keywords for enhanced prompting
MOOD_KEYWORDS = {
    "positive": ["success", "happy", "achieved", "won", "celebrated", "delighted",
                  "breakthrough", "exceeded", "fantastic", "amazing", "grew"],
    "negative": ["struggled", "failed", "lost", "frustrated", "difficult", "problem",
                  "challenge", "crisis", "dropped", "declined", "worried"],
    "dramatic": ["transformed", "revolutionary", "unprecedented", "shocking",
                  "dramatic", "pivotal", "crucial", "turning point"],
    "neutral": [],
}


def detect_scene_mood(text: str) -> str:
    text_lower = text.lower()
    scores = {}
    for mood, keywords in MOOD_KEYWORDS.items():
        scores[mood] = sum(1 for kw in keywords if kw in text_lower)
    top_mood = max(scores, key=scores.get)
    return top_mood if scores[top_mood] > 0 else "neutral"


MOOD_VISUAL_CUES = {
    "positive": "warm golden lighting, uplifting atmosphere, bright colors",
    "negative": "dramatic shadows, muted tones, tension in the scene",
    "dramatic": "cinematic dramatic lighting, high contrast, epic composition",
    "neutral": "balanced lighting, professional setting, clear composition",
}


def engineer_prompt_rule_based(scene: Scene, style: VisualStyle, context: str = "") -> str:
    """
    Rule-based prompt engineering: transforms raw text into a visual description.
    
    Strategy:
    1. Extract key nouns/verbs as visual anchors
    2. Add mood-based visual cues
    3. Add compositional direction
    4. Append style suffix for consistency
    """
    text = scene.text
    mood = detect_scene_mood(text)
    scene.mood = mood

    # Extract potential visual subjects
    # Simple heuristic: capitalize words are likely proper nouns / subjects
    subjects = re.findall(r'\b[A-Z][a-z]+(?:\s[A-Z][a-z]+)*\b', text)
    subject_str = ", ".join(subjects[:3]) if subjects else "a person"

    # Action words
    action_words = re.findall(r'\b(?:ing|ed|tion)\b', text.lower())

    # Compositional templates based on scene position
    if scene.index == 0:
        composition = "establishing wide shot, setting the scene"
    elif mood == "dramatic":
        composition = "dynamic angle, close-up on key moment"
    else:
        composition = "medium shot, focused composition"

    visual_cue = MOOD_VISUAL_CUES.get(mood, MOOD_VISUAL_CUES["neutral"])

    prompt = (
        f"A vivid scene depicting: {text}. "
        f"Visual focus on {subject_str}. "
        f"{composition}. "
        f"{visual_cue}. "
        f"{style.suffix}"
    )

    scene.prompt = prompt
    return prompt


async def engineer_prompt_llm(
    scene: Scene, style: VisualStyle, context: str = ""
) -> str:
    """
    Use an LLM to generate a highly detailed, artistic image prompt.
    Falls back to rule-based if API fails.
    """
    system_msg = (
        "You are a visual prompt engineer. Given a text description of a scene, "
        "create a detailed, vivid image generation prompt. Focus on: "
        "1) Visual composition and framing, "
        "2) Lighting and atmosphere, "
        "3) Key subjects and their actions/expressions, "
        "4) Color palette and mood. "
        f"Maintain this art style: {style.suffix}. "
        "Output ONLY the prompt, nothing else. Keep it under 200 words."
    )

    user_msg = f"Scene text: {scene.text}"
    if context:
        user_msg += f"\nOverall narrative context: {context}"

    # Try OpenAI
    if OPENAI_API_KEY:
        try:
            import openai
            client = openai.AsyncOpenAI(api_key=OPENAI_API_KEY)
            response = await client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[
                    {"role": "system", "content": system_msg},
                    {"role": "user", "content": user_msg},
                ],
                max_tokens=250,
                temperature=0.8,
            )
            prompt = response.choices[0].message.content.strip()
            prompt += f" {style.suffix}"
            scene.prompt = prompt
            scene.mood = detect_scene_mood(scene.text)
            return prompt
        except Exception as e:
            logger.warning(f"OpenAI prompt refinement failed: {e}")

    # Try Gemini
    if GEMINI_API_KEY:
        try:
            import google.generativeai as genai
            genai.configure(api_key=GEMINI_API_KEY)
            model = genai.GenerativeModel("gemini-pro")
            response = await asyncio.to_thread(
                model.generate_content,
                f"{system_msg}\n\n{user_msg}"
            )
            prompt = response.text.strip()
            prompt += f" {style.suffix}"
            scene.prompt = prompt
            scene.mood = detect_scene_mood(scene.text)
            return prompt
        except Exception as e:
            logger.warning(f"Gemini prompt refinement failed: {e}")

    # Fallback to rule-based
    return engineer_prompt_rule_based(scene, style, context)


async def engineer_prompt(scene: Scene, style: VisualStyle, context: str = "") -> str:
    """Route to appropriate prompt engineering backend."""
    if PROMPT_REFINER in ("openai", "gemini", "auto"):
        return await engineer_prompt_llm(scene, style, context)
    return engineer_prompt_rule_based(scene, style, context)


# ---------------------------------------------------------------------------
# Image Generation
# ---------------------------------------------------------------------------

async def generate_image_openai(prompt: str) -> Path:
    import openai
    client = openai.AsyncOpenAI(api_key=OPENAI_API_KEY)
    response = await client.images.generate(
        model="dall-e-3",
        prompt=prompt[:4000],
        size="1024x1024",
        quality="standard",
        n=1,
        response_format="b64_json",
    )
    img_data = base64.b64decode(response.data[0].b64_json)
    filepath = IMAGE_DIR / f"{uuid.uuid4().hex}.png"
    filepath.write_bytes(img_data)
    return filepath


async def generate_image_stability(prompt: str) -> Path:
    import httpx
    async with httpx.AsyncClient() as client:
        response = await client.post(
            "https://api.stability.ai/v1/generation/stable-diffusion-xl-1024-v1-0/text-to-image",
            headers={
                "Authorization": f"Bearer {STABILITY_API_KEY}",
                "Content-Type": "application/json",
            },
            json={
                "text_prompts": [{"text": prompt[:2000], "weight": 1}],
                "cfg_scale": 7,
                "width": 1024,
                "height": 1024,
                "samples": 1,
                "steps": 30,
            },
            timeout=60,
        )
        response.raise_for_status()
        data = response.json()
        img_data = base64.b64decode(data["artifacts"][0]["base64"])
        filepath = IMAGE_DIR / f"{uuid.uuid4().hex}.png"
        filepath.write_bytes(img_data)
        return filepath


async def generate_image_huggingface(prompt: str) -> Path:
    import httpx

    headers = {"Accept": "image/png"}
    if HF_API_TOKEN:
        headers["Authorization"] = f"Bearer {HF_API_TOKEN}"

    # Models to try in order — these are free on HF Inference API
    models = [
        "black-forest-labs/FLUX.1-schnell",
        "stabilityai/stable-diffusion-xl-base-1.0",
        "runwayml/stable-diffusion-v1-5",
    ]

    async with httpx.AsyncClient() as client:
        for model in models:
            try:
                logger.info(f"Trying HuggingFace model: {model}")
                response = await client.post(
                    f"https://router.huggingface.co/hf-inference/models/{model}",
                    headers=headers,
                    json={"inputs": prompt[:500]},
                    timeout=120,
                )

                # Check if response is actually an image (not a JSON error)
                content_type = response.headers.get("content-type", "")
                if response.status_code == 200 and "image" in content_type:
                    filepath = IMAGE_DIR / f"{uuid.uuid4().hex}.png"
                    filepath.write_bytes(response.content)
                    logger.info(f"Image generated successfully with {model}")
                    return filepath

                # Log the error and try next model
                error_detail = response.text[:200] if response.text else f"HTTP {response.status_code}"
                logger.warning(f"HF model {model} failed: {error_detail}")

            except Exception as e:
                logger.warning(f"HF model {model} exception: {e}")
                continue

    raise RuntimeError("All HuggingFace models failed")


async def generate_placeholder_image(prompt: str, scene_index: int, mood: str) -> Path:
    """
    Generate a PNG placeholder image when no image API is available.
    Uses mood-based color palettes rendered via an HTML canvas approach with SVG→PNG.
    """
    MOOD_PALETTES = {
        "positive": [(245, 197, 66), (255, 154, 60), (255, 107, 107), (255, 236, 210)],
        "negative": [(45, 52, 54), (99, 110, 114), (178, 190, 195), (223, 230, 233)],
        "dramatic": [(108, 92, 231), (162, 155, 254), (253, 121, 168), (255, 234, 167)],
        "neutral":  [(9, 132, 227), (116, 185, 255), (129, 236, 236), (223, 230, 233)],
    }
    colors = MOOD_PALETTES.get(mood, MOOD_PALETTES["neutral"])

    # Generate a placeholder PNG using struct + zlib (pure Python, no PIL needed)
    import struct
    import zlib
    import hashlib

    width, height = 800, 450
    seed = int(hashlib.md5(prompt.encode()).hexdigest()[:8], 16)

    # Create pixel data — gradient background with mood colors
    bg_r, bg_g, bg_b = 10, 10, 15  # dark background
    c1 = colors[0]
    c2 = colors[2]

    rows = []
    for y in range(height):
        row = []
        for x in range(width):
            # Gradient blend from c1 (top-left) to c2 (bottom-right)
            t = (x / width + y / height) / 2
            r = int(bg_r + (c1[0] * 0.15 + (c2[0] - c1[0]) * t * 0.15))
            g = int(bg_g + (c1[1] * 0.15 + (c2[1] - c1[1]) * t * 0.15))
            b = int(bg_b + (c1[2] * 0.15 + (c2[2] - c1[2]) * t * 0.15))

            # Add some circles based on seed
            for i in range(5):
                cx = (seed * (i + 1) * 137) % (width - 100) + 50
                cy = (seed * (i + 2) * 251) % (height - 100) + 50
                cr = (seed * (i + 3)) % 80 + 30
                dist = ((x - cx) ** 2 + (y - cy) ** 2) ** 0.5
                if dist < cr:
                    ci = colors[i % len(colors)]
                    alpha = 0.25 * (1 - dist / cr)
                    r = int(r * (1 - alpha) + ci[0] * alpha)
                    g = int(g * (1 - alpha) + ci[1] * alpha)
                    b = int(b * (1 - alpha) + ci[2] * alpha)

            row.extend([max(0, min(255, r)), max(0, min(255, g)), max(0, min(255, b))])
        rows.append(bytes([0] + row))  # PNG filter byte: 0 = None

    raw = b''.join(rows)
    compressed = zlib.compress(raw)

    def png_chunk(chunk_type, data):
        chunk = chunk_type + data
        return struct.pack('>I', len(data)) + chunk + struct.pack('>I', zlib.crc32(chunk) & 0xffffffff)

    png = b'\x89PNG\r\n\x1a\n'
    png += png_chunk(b'IHDR', struct.pack('>IIBBBBB', width, height, 8, 2, 0, 0, 0))
    png += png_chunk(b'IDAT', compressed)
    png += png_chunk(b'IEND', b'')

    filepath = IMAGE_DIR / f"{uuid.uuid4().hex}.png"
    filepath.write_bytes(png)
    return filepath


async def generate_image(prompt: str, scene_index: int = 0, mood: str = "neutral") -> Path:
    """Try image generation backends in order."""
    backends = []
    if IMAGE_BACKEND == "auto":
        if OPENAI_API_KEY:
            backends.append("openai")
        if STABILITY_API_KEY:
            backends.append("stability")
        # Always try HuggingFace (works with or without token)
        backends.append("huggingface")
        backends.append("placeholder")
    else:
        backends = [IMAGE_BACKEND]

    for backend in backends:
        try:
            if backend == "openai":
                return await generate_image_openai(prompt)
            elif backend == "stability":
                return await generate_image_stability(prompt)
            elif backend == "huggingface":
                return await generate_image_huggingface(prompt)
            elif backend == "placeholder":
                return await generate_placeholder_image(prompt, scene_index, mood)
        except Exception as e:
            logger.warning(f"Image backend '{backend}' failed: {e}")
            continue

    # Ultimate fallback
    return await generate_placeholder_image(prompt, scene_index, mood)


# ---------------------------------------------------------------------------
# FastAPI Application
# ---------------------------------------------------------------------------

app = FastAPI(title="The Pitch Visualizer", version="1.0.0")

Path("static").mkdir(exist_ok=True)
Path("templates").mkdir(exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse("index.html", {
        "request": request,
        "styles": {k: v.description for k, v in VISUAL_STYLES.items()},
    })


@app.post("/api/generate")
async def api_generate(request: Request):
    """
    Main API endpoint.
    
    Request JSON:
        {
            "text": "Once upon a time...",
            "style": "digital_art"  // optional
        }
    
    Response JSON:
        {
            "scenes": [
                {
                    "index": 0,
                    "text": "...",
                    "prompt": "...",
                    "image_url": "/static/images/...",
                    "mood": "positive"
                },
                ...
            ],
            "style": "digital_art",
            "total_scenes": 4
        }
    """
    body = await request.json()
    text = body.get("text", "").strip()
    style_key = body.get("style", DEFAULT_STYLE)

    if not text:
        raise HTTPException(status_code=400, detail="Text input is required.")
    if len(text) > 10000:
        raise HTTPException(status_code=400, detail="Text must be under 10,000 characters.")

    style = VISUAL_STYLES.get(style_key, VISUAL_STYLES[DEFAULT_STYLE])

    # Step 1: Segment narrative
    scenes = segment_narrative(text)

    # Step 2: Engineer prompts in parallel
    context_summary = text[:300]
    await asyncio.gather(*(
        engineer_prompt(scene, style, context_summary) for scene in scenes
    ))

    # Step 3: Generate images in parallel (much faster than sequential)
    async def gen_image_for_scene(scene):
        try:
            img_path = await generate_image(scene.prompt, scene.index, scene.mood)
            scene.image_url = f"/static/images/{img_path.name}"
        except Exception as e:
            logger.error(f"Image generation failed for scene {scene.index}: {e}")
            scene.image_url = ""

    await asyncio.gather(*(gen_image_for_scene(s) for s in scenes))

    return JSONResponse({
        "scenes": [asdict(s) for s in scenes],
        "style": style_key,
        "total_scenes": len(scenes),
    })


@app.post("/api/generate-stream")
async def api_generate_stream(request: Request):
    """
    Streaming endpoint — generates scenes one at a time.
    Returns each scene as it's ready (Server-Sent Events).
    """
    from starlette.responses import StreamingResponse

    body = await request.json()
    text = body.get("text", "").strip()
    style_key = body.get("style", DEFAULT_STYLE)

    if not text:
        raise HTTPException(status_code=400, detail="Text input is required.")

    style = VISUAL_STYLES.get(style_key, VISUAL_STYLES[DEFAULT_STYLE])

    async def event_stream():
        scenes = segment_narrative(text)
        context_summary = text[:300]

        # Send scene count first
        yield f"data: {json.dumps({'type': 'init', 'total_scenes': len(scenes)})}\n\n"

        for scene in scenes:
            await engineer_prompt(scene, style, context_summary)
            try:
                img_path = await generate_image(scene.prompt, scene.index, scene.mood)
                scene.image_url = f"/static/images/{img_path.name}"
            except Exception:
                scene.image_url = ""

            yield f"data: {json.dumps({'type': 'scene', 'scene': asdict(scene)})}\n\n"

        yield f"data: {json.dumps({'type': 'done'})}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@app.get("/api/styles")
async def api_styles():
    return {k: {"name": v.name, "description": v.description} for k, v in VISUAL_STYLES.items()}


@app.get("/api/health")
async def health():
    return {
        "status": "ok",
        "image_backend": IMAGE_BACKEND,
        "prompt_refiner": PROMPT_REFINER,
        "has_openai_key": bool(OPENAI_API_KEY),
        "has_stability_key": bool(STABILITY_API_KEY),
        "has_hf_token": bool(HF_API_TOKEN),
    }


# ---------------------------------------------------------------------------
# CLI Mode
# ---------------------------------------------------------------------------

def cli_mode():
    import asyncio

    print("=" * 60)
    print("  🖼  The Pitch Visualizer — CLI Mode")
    print("=" * 60)

    text = input("\nPaste your narrative text:\n> ").strip()
    if not text:
        print("No text provided.")
        return

    print("\nAvailable styles:")
    for key, style in VISUAL_STYLES.items():
        print(f"  {key:20s} — {style.description}")
    style_key = input(f"\nChoose style [{DEFAULT_STYLE}]: ").strip() or DEFAULT_STYLE
    style = VISUAL_STYLES.get(style_key, VISUAL_STYLES[DEFAULT_STYLE])

    scenes = segment_narrative(text)
    print(f"\n📝 Segmented into {len(scenes)} scenes.\n")

    for scene in scenes:
        asyncio.run(engineer_prompt(scene, style, text[:300]))
        print(f"  Scene {scene.index + 1}: {scene.text[:60]}...")
        print(f"    Mood: {scene.mood}")
        print(f"    Prompt: {scene.prompt[:100]}...")

        img_path = asyncio.run(generate_image(scene.prompt, scene.index, scene.mood))
        scene.image_url = str(img_path)
        print(f"    Image: {img_path}\n")

    # Generate HTML storyboard
    html_path = Path("storyboard.html")
    panels = ""
    for s in scenes:
        ext = Path(s.image_url).suffix
        tag = f'<img src="{s.image_url}">' if ext != ".svg" else f'<img src="{s.image_url}">'
        panels += f"""
        <div class="panel">
            {tag}
            <div class="caption">
                <span class="scene-num">Scene {s.index + 1}</span>
                <p>{s.text}</p>
            </div>
        </div>"""

    html_path.write_text(f"""<!DOCTYPE html>
<html><head><meta charset="UTF-8"><title>Storyboard</title>
<style>
body {{ font-family: sans-serif; background: #0a0a0f; color: #e8e6f0; padding: 2rem; }}
.panel {{ margin: 2rem auto; max-width: 800px; }}
.panel img {{ width: 100%; border-radius: 12px; }}
.caption {{ padding: 1rem; }}
.scene-num {{ font-size: 0.8rem; color: #7c6ff7; text-transform: uppercase; }}
</style></head><body>
<h1>📖 Storyboard</h1>
{panels}
</body></html>""")

    print(f"✅ Storyboard saved to: {html_path.absolute()}")


if __name__ == "__main__":
    import sys
    if "--cli" in sys.argv:
        cli_mode()
    else:
        import uvicorn
        port = int(os.getenv("PORT", 8001))
        uvicorn.run("app:app", host="0.0.0.0", port=port, reload=True)