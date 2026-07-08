"""
Fine-tuning script for Model 2: Style Specialist (gemma-4-e4b)
Uses Fireworks AI fine-tuning API.

Dataset format: JSONL where each line is a training example
showing neutral analysis → 4 styled captions.
"""

import json
import os
import time
import requests

FIREWORKS_API_KEY = os.environ.get("FIREWORKS_API_KEY", "")
FIREWORKS_ACCOUNT = os.environ.get("FIREWORKS_ACCOUNT_ID", "your-account-id")
BASE_URL = "https://api.fireworks.ai"

HEADERS = {
    "Authorization": f"Bearer {FIREWORKS_API_KEY}",
    "Content-Type": "application/json",
}


# ─── DATASET GENERATION ────────────────────────────────────────────────────────

EXAMPLE_TRAINING_DATA = [
    {
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a creative caption writer specializing in four distinct tones. "
                    "You receive a structured JSON video analysis and must produce captions "
                    "in exactly four styles.\n\n"
                    "Tone guidelines:\n"
                    "- formal: Professional, neutral, journalistic. No slang. Factual.\n"
                    "- sarcastic: Dry wit, ironic observations, mock-serious.\n"
                    "- humorous_tech: Nerdy jokes, developer humor, jargon used playfully.\n"
                    "- humorous_non_tech: Broad relatable humor, no technical references.\n\n"
                    'Output ONLY a valid JSON object with exactly these four keys: '
                    '{"formal": "...", "sarcastic": "...", "humorous_tech": "...", "humorous_non_tech": "..."}'
                ),
            },
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "overall_summary": "A software developer is debugging code on their laptop and becomes increasingly frustrated as errors pile up.",
                        "main_subjects": ["developer", "laptop", "code editor"],
                        "setting": "Home office with dual monitors",
                        "mood": "tense, frustrated",
                        "key_scenes": [
                            {
                                "timestamp": "00:00-00:20",
                                "description": "Developer types code, red error highlights appear",
                                "actions": ["typing", "reading error", "sighing"],
                                "notable_details": ["stack trace visible on screen"],
                            },
                            {
                                "timestamp": "00:20-00:45",
                                "description": "Developer searches Stack Overflow frantically",
                                "actions": ["googling", "copy-pasting", "re-running"],
                                "notable_details": ["11 browser tabs open"],
                            },
                        ],
                    },
                    indent=2,
                ),
            },
            {
                "role": "assistant",
                "content": json.dumps(
                    {
                        "formal": "A software developer encountered persistent compilation errors while working from a home office, resorting to online resources in an attempt to resolve the issue.",
                        "sarcastic": "Ah yes, another flawless day in software engineering — where 'it works on my machine' is apparently not a valid deployment strategy.",
                        "humorous_tech": "Stack trace acquired. Stack Overflow tab count: 11. Coffee level: critical. The classic O(n²) debugging loop strikes again.",
                        "humorous_non_tech": "When you spend 3 hours trying to fix something and the solution is a missing semicolon — we've all been there.",
                    }
                ),
            },
        ]
    },
    {
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a creative caption writer specializing in four distinct tones. "
                    "You receive a structured JSON video analysis and must produce captions "
                    "in exactly four styles.\n\n"
                    "Tone guidelines:\n"
                    "- formal: Professional, neutral, journalistic. No slang. Factual.\n"
                    "- sarcastic: Dry wit, ironic observations, mock-serious.\n"
                    "- humorous_tech: Nerdy jokes, developer humor, jargon used playfully.\n"
                    "- humorous_non_tech: Broad relatable humor, no technical references.\n\n"
                    'Output ONLY a valid JSON object with exactly these four keys: '
                    '{"formal": "...", "sarcastic": "...", "humorous_tech": "...", "humorous_non_tech": "..."}'
                ),
            },
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "overall_summary": "A cat repeatedly knocks items off a table while making eye contact with its owner.",
                        "main_subjects": ["cat", "table", "various objects"],
                        "setting": "Kitchen, daytime",
                        "mood": "playful, chaotic",
                        "key_scenes": [
                            {
                                "timestamp": "00:00-00:12",
                                "description": "Cat approaches table edge and begins pushing a pen off",
                                "actions": ["walking", "sniffing", "pushing"],
                                "notable_details": ["direct eye contact with camera"],
                            },
                        ],
                    },
                    indent=2,
                ),
            },
            {
                "role": "assistant",
                "content": json.dumps(
                    {
                        "formal": "A domestic cat was observed deliberately displacing objects from an elevated surface while maintaining visual contact with its owner.",
                        "sarcastic": "Truly groundbreaking research into Newtonian physics, conducted by the world's most dedicated scientist who absolutely does not care what you think.",
                        "humorous_tech": "Cat initiating gravity.exe — process cannot be terminated. All objects in range flagged as deprecated. Owner.feelings = null.",
                        "humorous_non_tech": "The look of someone who knows exactly what they're doing and simply does not care about the consequences.",
                    }
                ),
            },
        ]
    },
]


def save_training_data(examples: list, output_path: str = "train.jsonl"):
    """Save training examples to JSONL format."""
    with open(output_path, "w") as f:
        for ex in examples:
            f.write(json.dumps(ex) + "\n")
    print(f"Saved {len(examples)} training examples to {output_path}")
    return output_path


# ─── FIREWORKS FINE-TUNING API ──────────────────────────────────────────────────

def upload_dataset(file_path: str) -> str:
    """Upload JSONL dataset to Fireworks and return dataset ID."""
    print(f"Uploading dataset: {file_path}")
    url = f"{BASE_URL}/v1/accounts/{FIREWORKS_ACCOUNT}/datasets"

    with open(file_path, "rb") as f:
        response = requests.post(
            url,
            headers={"Authorization": f"Bearer {FIREWORKS_API_KEY}"},
            files={"file": (os.path.basename(file_path), f, "application/jsonl")},
            data={"userUploaded": "true"},
        )

    response.raise_for_status()
    dataset_id = response.json()["datasetId"]
    print(f"Dataset uploaded: {dataset_id}")
    return dataset_id


def create_fine_tuning_job(dataset_id: str, job_name: str = "style-specialist-v1") -> str:
    """Create a fine-tuning job on Fireworks."""
    url = f"{BASE_URL}/v1/accounts/{FIREWORKS_ACCOUNT}/fineTuningJobs"

    payload = {
        "displayName": job_name,
        "dataset": f"accounts/{FIREWORKS_ACCOUNT}/datasets/{dataset_id}",
        "model": "accounts/fireworks/models/gemma-4-e4b",
        "hyperParameters": {
            "epochCount": 3,
            "learningRate": 0.0001,
            "batchSize": 4,
            "loraRank": 8,         # LoRA rank — keep small for fast training
            "loraAlpha": 16,
        },
    }

    response = requests.post(url, headers=HEADERS, json=payload)
    response.raise_for_status()
    job_id = response.json()["jobId"]
    print(f"Fine-tuning job created: {job_id}")
    return job_id


def poll_job_status(job_id: str, poll_interval: int = 60):
    """Poll fine-tuning job until completion."""
    url = f"{BASE_URL}/v1/accounts/{FIREWORKS_ACCOUNT}/fineTuningJobs/{job_id}"

    while True:
        response = requests.get(url, headers=HEADERS)
        response.raise_for_status()
        status = response.json()

        state = status.get("state", "UNKNOWN")
        print(f"[{time.strftime('%H:%M:%S')}] Job status: {state}")

        if state == "COMPLETED":
            model_id = status.get("outputModel")
            print(f"✓ Fine-tuning complete! Model ID: {model_id}")
            return model_id
        elif state in ("FAILED", "CANCELLED"):
            raise RuntimeError(f"Fine-tuning job {state}: {status}")

        time.sleep(poll_interval)


def run_fine_tuning():
    """Full fine-tuning workflow."""
    # 1. Save training data
    path = save_training_data(EXAMPLE_TRAINING_DATA, "train.jsonl")

    # 2. Upload to Fireworks
    dataset_id = upload_dataset(path)

    # 3. Create fine-tuning job
    job_id = create_fine_tuning_job(dataset_id)

    # 4. Poll for completion
    model_id = poll_job_status(job_id)

    print(f"\nUpdate MODEL_2 in pipeline.py to: {model_id}")
    return model_id


if __name__ == "__main__":
    run_fine_tuning()
