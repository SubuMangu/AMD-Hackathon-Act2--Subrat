"""
Local test runner for the pipeline — without needing the hackathon container.
Run: python test_pipeline.py <video_url>
"""

import sys
import json
from pipeline import run_pipeline

if __name__ == "__main__":
    video_url = sys.argv[1] if len(sys.argv) > 1 else "https://example.com/test_clip.mp4"

    # Run with verifier enabled
    captions = run_pipeline(video_url, use_verifier=True)

    print("\n" + "=" * 60)
    print("FINAL CAPTIONS")
    print("=" * 60)
    for style, caption in captions.items():
        print(f"\n[{style.upper()}]\n{caption}")

    # Also save to local output for inspection
    with open("test_output.json", "w") as f:
        json.dump(captions, f, indent=2)
    print("\n✓ Saved to test_output.json")
