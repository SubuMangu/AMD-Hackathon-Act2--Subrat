"""
AMD Hackathon Track 2 — Video Caption Generation Pipeline
Architecture:
  Model 1 (gemma-4-31b-it)     → Video → Structured neutral JSON analysis
  Model 2 (gemma-4-e4b ft)     → Neutral JSON → 4 styled captions
  Model 3 (gemma-4-e4b verifier) → Lightweight self-consistency check
"""

import json
import time
import os
from openai import OpenAI  # Fireworks is OpenAI-compatible
from dotenv import load_dotenv
load_dotenv()
# ─── CONFIG ────────────────────────────────────────────────────────────────────

FIREWORKS_API_KEY = os.environ.get("FIREWORKS_API_KEY", "")
FIREWORKS_BASE_URL = "https://api.fireworks.ai/inference/v1"

MODEL_1 = "accounts/fireworks/models/gemma-4-31b-it"   # Video Understanding
MODEL_2 = "<YOUR_FINE_TUNED_MODEL_ID>"                 # Style Specialist (fine-tuned e4b)
MODEL_3 = "accounts/fireworks/models/gemma-4-e4b"      # Lightweight Verifier

STYLES = ["formal", "sarcastic", "humorous_tech", "humorous_non_tech"]

client = OpenAI(api_key=FIREWORKS_API_KEY, base_url=FIREWORKS_BASE_URL)


# ─── MODEL 1: VIDEO UNDERSTANDING ──────────────────────────────────────────────

MODEL_1_SYSTEM = """You are an expert video analyst. 
Analyze the given video thoroughly and output ONLY a valid JSON object — no markdown, no preamble.

The JSON must follow this exact schema:
{
  "overall_summary": "<2-3 sentence neutral description of the video>",
  "main_subjects": ["<subject1>", "<subject2>"],
  "setting": "<location/environment description>",
  "mood": "<e.g. tense, lighthearted, focused, chaotic>",
  "key_scenes": [
    {
      "timestamp": "00:00-00:10",
      "description": "<what happens>",
      "actions": ["<action1>", "<action2>"],
      "notable_details": ["<detail1>"]
    }
  ],
  "visual_style": "<e.g. handheld shaky, cinematic, screen recording>",
  "notable_text_on_screen": ["<any visible text or UI elements>"]
}
Be detailed and factual. No opinions. No humor."""


def run_model_1(video_url: str) -> dict:
    """Model 1: Structured neutral video analysis."""
    print("[Model 1] Analyzing video...")

    response = client.chat.completions.create(
        model=MODEL_1,
        max_tokens=1024,
        messages=[
            {"role": "system", "content": MODEL_1_SYSTEM},
            {
                "role": "user",
                "content": [
                    {
                        "type": "video_url",
                        "video_url": {"url": video_url},
                    },
                    {
                        "type": "text",
                        "text": "Analyze this video and return the structured JSON analysis.",
                    },
                ],
            },
        ],
    )

    raw = response.choices[0].message.content.strip()
    # Strip any accidental markdown fences
    clean = raw.replace("```json", "").replace("```", "").strip()

    try:
        analysis = json.loads(clean)
    except json.JSONDecodeError as e:
        print(f"[Model 1] JSON parse error: {e}\nRaw output:\n{raw}")
        raise

    print("[Model 1] ✓ Analysis complete")
    return analysis


# ─── MODEL 2: STYLE SPECIALIST ──────────────────────────────────────────────────

MODEL_2_SYSTEM = """You are a creative caption writer specializing in four distinct tones.
You receive a structured JSON video analysis and must produce captions in exactly four styles.

Tone guidelines:
- formal: Professional, neutral, journalistic. No slang. Past tense verbs. Factual.
- sarcastic: Dry wit, ironic observations, mock-serious. Exaggerate the mundane.
- humorous_tech: Nerdy jokes, software/hardware references, developer humor, jargon used playfully.
- humorous_non_tech: Broad relatable humor, everyday comparisons, no technical references.

Output ONLY a valid JSON object with exactly these four keys:
{
  "formal": "<caption>",
  "sarcastic": "<caption>",
  "humorous_tech": "<caption>",
  "humorous_non_tech": "<caption>"
}
Each caption should be 1-2 sentences. No markdown, no preamble."""


def run_model_2(analysis: dict) -> dict:
    """Model 2: Convert structured analysis → 4 styled captions."""
    print("[Model 2] Generating styled captions...")

    analysis_str = json.dumps(analysis, indent=2)

    response = client.chat.completions.create(
        model=MODEL_2,
        max_tokens=512,
        messages=[
            {"role": "system", "content": MODEL_2_SYSTEM},
            {
                "role": "user",
                "content": (
                    f"Here is the structured video analysis:\n\n{analysis_str}\n\n"
                    "Generate captions in all four styles."
                ),
            },
        ],
    )

    raw = response.choices[0].message.content.strip()
    clean = raw.replace("```json", "").replace("```", "").strip()

    try:
        captions = json.loads(clean)
    except json.JSONDecodeError as e:
        print(f"[Model 2] JSON parse error: {e}\nRaw output:\n{raw}")
        raise

    # Validate all 4 styles are present
    for style in STYLES:
        if style not in captions:
            raise ValueError(f"[Model 2] Missing style in output: {style}")

    print("[Model 2] ✓ Captions generated")
    return captions


# ─── MODEL 3: LIGHTWEIGHT VERIFIER ─────────────────────────────────────────────

MODEL_3_SYSTEM = """You are a caption quality checker.
Given a video analysis and four styled captions, check each caption for:
1. Factual accuracy (does it match the video analysis?)
2. Tone accuracy (does it match the intended style?)

If a caption has issues, rewrite it. If it's fine, keep it unchanged.

Output ONLY a valid JSON object with exactly these four keys (same structure as input):
{
  "formal": "<caption>",
  "sarcastic": "<caption>",
  "humorous_tech": "<caption>",
  "humorous_non_tech": "<caption>"
}
No markdown, no preamble, no explanations."""


def run_model_3(analysis: dict, captions: dict) -> dict:
    """Model 3: Lightweight verifier — catch hallucinations and tone drift."""
    print("[Model 3] Verifying captions...")

    payload = {
        "video_analysis": analysis,
        "captions_to_verify": captions,
    }

    response = client.chat.completions.create(
        model=MODEL_3,
        max_tokens=512,
        messages=[
            {"role": "system", "content": MODEL_3_SYSTEM},
            {
                "role": "user",
                "content": (
                    f"Here is the data to verify:\n\n{json.dumps(payload, indent=2)}\n\n"
                    "Return the verified (and if needed, corrected) captions."
                ),
            },
        ],
    )

    raw = response.choices[0].message.content.strip()
    clean = raw.replace("```json", "").replace("```", "").strip()

    try:
        verified = json.loads(clean)
    except json.JSONDecodeError as e:
        print(f"[Model 3] JSON parse error — falling back to Model 2 output: {e}")
        return captions  # Safe fallback: use Model 2's output unchanged

    print("[Model 3] ✓ Verification complete")
    return verified


# ─── FULL PIPELINE ──────────────────────────────────────────────────────────────

def run_pipeline(video_url: str, use_verifier: bool = True) -> dict:
    """
    Full 3-model pipeline.

    Args:
        video_url: URL or path to the input video.
        use_verifier: Set False to skip Model 3 and save latency.

    Returns:
        Final captions dict with keys: formal, sarcastic, humorous_tech, humorous_non_tech
    """
    start = time.time()
    print(f"\n{'='*60}")
    print(f"Starting pipeline for: {video_url}")
    print(f"{'='*60}\n")

    # Step 1: Video → Structured analysis
    analysis = run_model_1(video_url)

    # Step 2: Structured analysis → 4 styled captions
    captions = run_model_2(analysis)

    # Step 3 (optional): Verify and correct captions
    if use_verifier:
        captions = run_model_3(analysis, captions)

    elapsed = time.time() - start
    print(f"\n✓ Pipeline complete in {elapsed:.1f}s")
    print(f"  (Budget remaining: {600 - elapsed:.1f}s of 600s limit)\n")

    return captions


# ─── HACKATHON ENTRY POINT ──────────────────────────────────────────────────────

def main():
    """
    Hackathon runner: reads /input/tasks.json, writes /output/results.json.

    Input format (per spec):
    [
      {
        "task_id": "v1",
        "video_url": "https://...",
        "styles": ["formal", "sarcastic", "humorous_tech", "humorous_non_tech"]
      }
    ]

    Output format (per spec):
    [
      {
        "task_id": "v1",
        "captions": {
          "formal": "...",
          "sarcastic": "...",
          "humorous_tech": "...",
          "humorous_non_tech": "..."
        }
      }
    ]
    """
    input_path = "/input/tasks.json"
    output_path = "/output/results.json"

    # Read all tasks
    with open(input_path) as f:
        tasks = json.load(f)

    print(f"Loaded {len(tasks)} task(s) from {input_path}")

    results = []
    pipeline_start = time.time()

    for task in tasks:
        task_id = task["task_id"]
        video_url = task["video_url"]
        requested_styles = task.get("styles", STYLES)

        # Time budget: 10 min total; skip verifier if running tight
        elapsed_so_far = time.time() - pipeline_start
        time_remaining = 600 - elapsed_so_far
        # Skip verifier if less than 90s remain (safety margin per clip)
        use_verifier = time_remaining > 90

        print(f"\n[Task {task_id}] {video_url}")
        captions_all = run_pipeline(video_url, use_verifier=use_verifier)

        # Return only the styles that were actually requested
        captions_filtered = {s: captions_all[s] for s in requested_styles if s in captions_all}

        results.append({
            "task_id": task_id,
            "captions": captions_filtered,
        })

    # Write results
    os.makedirs("/output", exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n✓ All done. Results written to {output_path}")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
