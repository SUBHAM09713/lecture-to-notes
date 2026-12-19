"""Turn your own lecture recording into notes.

    python -m src.cli lecture.mp3                     # writes lecture.notes.md and lecture.transcript.txt
    python -m src.cli lecture.m4a --model small.en    # smaller, faster Whisper

Runs entirely on your machine (a 4 GB NVIDIA GPU is enough; CPU works but is slow).
"""

import argparse
from pathlib import Path

import torch

from src import asr
from src.notes import NoteWriter


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("audio")
    ap.add_argument("--model", default="large-v3-turbo", help=f"one of {list(asr.MODELS)} or a Hugging Face id")
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    path = Path(args.audio)
    audio = asr.load_audio_file(path)
    print(f"{len(audio) / 16000 / 60:.1f} minutes of audio; transcribing with {args.model} ...")
    pipe = asr.load_pipeline(args.model, dev)
    text, secs = asr.transcribe(pipe, audio)
    print(f"transcribed in {secs:.0f} s")
    del pipe
    torch.cuda.empty_cache()
    path.with_suffix(".transcript.txt").write_text(text)
    notes = NoteWriter(dev).notes(text)
    path.with_suffix(".notes.md").write_text(notes)
    print(notes)


if __name__ == "__main__":
    main()
