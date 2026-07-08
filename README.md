# AMD Hackathon — Track 2: Video Captioning Agent

## Architecture

```
Input Video URL
      │
      ▼
[Model 1] gemma-4-31b-it          ← Video Understanding
      │  Structured JSON analysis
      │  (scenes, mood, actions, timeline)
      ▼
[Model 2] gemma-4-e4b (fine-tuned) ← Style Specialist
      │  4 styled captions
      ▼
[Model 3] gemma-4-e4b (base)       ← Lightweight Verifier (optional)
      │  Verified / corrected captions
      ▼
/output/results.json
```

## Files

| File | Purpose |
|---|---|
| `pipeline.py` | Main inference pipeline (hackathon entry point) |
| `finetune_model2.py` | Fine-tune the Style Specialist (Model 2) on Fireworks |
| `test_pipeline.py` | Local test runner |
| `Dockerfile` | Container definition for submission |
| `requirements.txt` | Python dependencies |

## Setup

### 1. Fine-tune Model 2 (Style Specialist)
```bash
export FIREWORKS_API_KEY=your_key
export FIREWORKS_ACCOUNT_ID=your_account_id
python finetune_model2.py
# → prints your fine-tuned model ID when done
```

Then update `MODEL_2` in `pipeline.py` with the returned model ID.

### 2. Test locally
```bash
cp .env.example .env
# fill in .env with your key

pip install -r requirements.txt

# Create a local test input
mkdir -p input && cat > input/tasks.json << 'ENDJSON'
[
  {
    "task_id": "v1",
    "video_url": "https://storage.googleapis.com/amd-hackathon-clips/1860079-uhd_2560_1440_25fps.mp4",
    "styles": ["formal", "sarcastic", "humorous_tech", "humorous_non_tech"]
  }
]
ENDJSON

python pipeline.py
cat output/results.json
```

### 3. Build & push Docker image
```bash
# For Apple Silicon (M1/M2/M3) — required for linux/amd64 judge VM
docker buildx build --platform linux/amd64 --tag your-registry/amd-track2:latest --push .

# For Intel/AMD machines
docker build --tag your-registry/amd-track2:latest .
docker push your-registry/amd-track2:latest
```

## Input / Output Format

**Input** (`/input/tasks.json`):
```json
[
  {
    "task_id": "v1",
    "video_url": "https://...",
    "styles": ["formal", "sarcastic", "humorous_tech", "humorous_non_tech"]
  }
]
```

**Output** (`/output/results.json`):
```json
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
```

## Scoring

- **Caption accuracy (0–1)**: how faithfully the caption reflects video content
- **Style match (0–1)**: how well the caption matches the requested tone
- Final score = weighted average across all clips × all styles

## Notes

- Model 3 (verifier) is automatically skipped if < 90s remain in the 10-min budget
- All 4 styles are always generated; only requested styles are written to output
- No model restriction for Track 2 — use your own Fireworks credentials
