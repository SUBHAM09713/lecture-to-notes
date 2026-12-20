"""Clean speed measurement: each Whisper size transcribes the same ~1 hour of audio (the first
20 minutes of the three longest talks) with nothing else training on the GPU.

(src.run also records speed, but in the published run other jobs shared the GPU, so those
timings are not comparable between models.)   Usage:  python -m src.speed
"""

import gc
import json
from pathlib import Path

import torch

from src import asr
from src.run import load_talks

ROOT = Path(__file__).resolve().parent.parent


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    talks = sorted(load_talks(), key=lambda t: -len(t["audio"]))[:3]
    clips = [t["audio"][:16000 * 60 * 20] for t in talks]
    minutes = sum(len(c) for c in clips) / 16000 / 60
    out = {"audio_minutes": round(minutes, 1), "gpu": torch.cuda.get_device_name(0) if dev == "cuda" else "cpu",
           "models": {}}
    for name in asr.MODELS:
        pipe = asr.load_pipeline(name, dev)
        asr.transcribe(pipe, clips[0][:16000 * 30])      # warm-up
        secs = sum(asr.transcribe(pipe, c)[1] for c in clips)
        out["models"][name] = {"seconds": round(secs, 1), "x_realtime": round(minutes * 60 / secs, 1),
                               "peak_gpu_mb": round(torch.cuda.max_memory_allocated() / 2**20) if dev == "cuda" else None}
        print(name, out["models"][name], flush=True)
        del pipe
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    (ROOT / "results" / "speed.json").write_text(json.dumps(out, indent=2))
    print("SPEED_DONE", flush=True)


if __name__ == "__main__":
    main()
