"""Full evaluation on the 11 TED-LIUM 3 test talks (long-form, with human transcripts).

1. Transcribe every talk with four Whisper sizes; word error rate (WER) and speed for each.
2. Write notes from three transcripts of each talk: the human one, the most accurate Whisper
   one and the least accurate (tiny.en).
3. Check the notes: how well each bullet is supported by the human transcript, compared with a
   baseline of bullets scored against a *different* talk; and how much the notes change when
   they are written from an imperfect transcript.

Usage:  python -m src.run      (SMOKE=1: one talk, 3 minutes, tiny.en only)
"""

import gc
import io
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src import asr
from src.notes import Grounding, NoteWriter, bullets
from src.text import normalise, wer

ROOT = Path(__file__).resolve().parent.parent
DATA = "https://huggingface.co/datasets/distil-whisper/tedlium-long-form/resolve/refs%2Fconvert%2Fparquet/default/test/0000.parquet"
SMOKE = os.environ.get("SMOKE") == "1"


def load_talks():
    import soundfile as sf
    f = ROOT / "data" / "tedlium_test.parquet"
    if not f.exists():
        f.parent.mkdir(exist_ok=True)
        pd.read_parquet(DATA).to_parquet(f)
    df = pd.read_parquet(f)
    talks = []
    for _, r in df.iterrows():
        y, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32")
        if y.ndim > 1:
            y = y.mean(1)
        if sr != 16000:
            import librosa
            y = librosa.resample(y, orig_sr=sr, target_sr=16000)
        talks.append({"speaker": r["speaker_id"], "audio": y, "text": r["text"]})
    return talks


def free():
    gc.collect()
    torch.cuda.empty_cache()


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    talks = load_talks()
    if SMOKE:
        talks = [dict(talks[0], audio=talks[0]["audio"][:16000 * 180],
                      text=" ".join(talks[0]["text"].split()[:450]))]
    out = ROOT / "results"
    (out / "transcripts").mkdir(parents=True, exist_ok=True)
    res = {"talks": [{"speaker": t["speaker"], "minutes": round(len(t["audio"]) / 16000 / 60, 1),
                      "reference_words": len(normalise(t["text"]).split())} for t in talks]}
    res["total_minutes"] = round(sum(t["minutes"] for t in res["talks"]), 1)
    print(res, flush=True)

    # ---- 1. speech recognition
    hyps, res["asr"] = {}, {}
    for name in (["tiny.en"] if SMOKE else list(asr.MODELS)):
        pipe = asr.load_pipeline(name, dev)
        asr.transcribe(pipe, talks[0]["audio"][:16000 * 20])          # warm-up, not timed
        per, texts, secs = [], [], 0.0
        for t in talks:
            text, s = asr.transcribe(pipe, t["audio"])
            secs += s
            texts.append(text)
            per.append({"speaker": t["speaker"], **wer(t["text"], text)})
            (out / "transcripts" / f"{name}__{t['speaker']}.txt").write_text(text)
        hyps[name] = texts
        errs = sum(p["substitutions"] + p["deletions"] + p["insertions"] for p in per)
        words = sum(p["reference_words"] for p in per)
        audio_s = sum(len(t["audio"]) for t in talks) / 16000
        res["asr"][name] = {"wer": round(errs / words, 4), "per_talk": per,
                            "seconds": round(secs, 1), "x_realtime": round(audio_s / secs, 1),
                            "parameters_m": round(sum(p.numel() for p in pipe.model.parameters()) / 1e6)}
        print(name, {k: v for k, v in res["asr"][name].items() if k != "per_talk"}, flush=True)
        del pipe
        free()

    best = min(res["asr"], key=lambda n: res["asr"][n]["wer"])
    worst = max(res["asr"], key=lambda n: res["asr"][n]["wer"])
    # notes only for real talks: the test set includes a 6-second fragment
    keep = [i for i, t in enumerate(talks) if len(t["audio"]) >= 16000 * 120] or [0]
    res["notes_talks"] = [talks[i]["speaker"] for i in keep]
    talks = [talks[i] for i in keep]
    sources = {"human transcript": [t["text"] for t in talks], f"whisper {best}": [hyps[best][i] for i in keep]}
    if worst != best:
        sources[f"whisper {worst}"] = [hyps[worst][i] for i in keep]

    # ---- 2. notes
    writer = NoteWriter(dev)
    notes = {}
    (out / "notes").mkdir(exist_ok=True)
    for src_name, texts in sources.items():
        notes[src_name] = []
        for t, text in zip(talks, texts):
            t0 = time.time()
            n = writer.notes(text)
            notes[src_name].append(n)
            tag = src_name.replace(" ", "_").replace(".", "")
            (out / "notes" / f"{tag}__{t['speaker']}.md").write_text(n)
            print("notes", src_name, t["speaker"], round(time.time() - t0), "s", len(bullets(n)), "bullets", flush=True)
    del writer
    free()

    # ---- 3. checks
    g = Grounding(dev)
    human = [t["text"] for t in talks]
    res["grounding"], res["agreement_with_human_notes"] = {}, {}
    for src_name, ns in notes.items():
        sup = np.concatenate([g.support(bullets(n), ref) for n, ref in zip(ns, human)])
        res["grounding"][src_name] = {"bullets": int(len(sup)), "median_support": round(float(np.median(sup)), 3),
                                      "scores": [round(float(x), 3) for x in sup]}
    # baseline: the same human-transcript notes scored against the NEXT talk's transcript
    hn = notes["human transcript"]
    wrong = np.concatenate([g.support(bullets(hn[i]), human[(i + 1) % len(human)]) for i in range(len(hn))]) \
        if len(hn) > 1 else np.array([0.0])
    cut = float(np.percentile(wrong, 90))
    res["grounding"]["baseline: bullets vs a different talk"] = {
        "bullets": int(len(wrong)), "median_support": round(float(np.median(wrong)), 3),
        "scores": [round(float(x), 3) for x in wrong]}
    res["unsupported_threshold_p90_of_baseline"] = round(cut, 3)
    for src_name in notes:
        s = np.array(res["grounding"][src_name]["scores"])
        res["grounding"][src_name]["share_below_threshold"] = round(float((s < cut).mean()), 3)
    for src_name in notes:
        if src_name == "human transcript":
            continue
        a = np.concatenate([g.agreement(bullets(n), bullets(h)) for n, h in zip(notes[src_name], hn)])
        res["agreement_with_human_notes"][src_name] = {"median": round(float(np.median(a)), 3),
                                                      "share_above_0.7": round(float((a > 0.7).mean()), 3)}
    res["best_model"], res["worst_model"] = best, worst

    suffix = "_smoke" if SMOKE else ""
    (out / f"metrics{suffix}.json").write_text(json.dumps(res, indent=2))
    if not SMOKE:
        from src.plots import grounding_chart, wer_speed_chart
        wer_speed_chart(res, ROOT / "assets" / "wer_vs_speed.png")
        grounding_chart(res, ROOT / "assets" / "grounding.png")
    print(json.dumps({k: v for k, v in res.items() if k not in ("grounding", "asr")}, indent=1))
    print({n: {k: v for k, v in r.items() if k != "scores"} for n, r in res["grounding"].items()})
    print("L2N_DONE", flush=True)


if __name__ == "__main__":
    main()
