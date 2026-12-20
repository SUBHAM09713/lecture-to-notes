import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def wer_speed_chart(res, path, speed=None):
    """Speed comes from results/speed.json (measured with the GPU to itself) when available."""
    path.parent.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.4, 3.8), dpi=120)
    for name, r in res["asr"].items():
        x = speed["models"][name]["x_realtime"] if speed else r["x_realtime"]
        ax.scatter(x, r["wer"] * 100, s=20 + r["parameters_m"] / 4, color="#2a6fb0", alpha=.8)
        ax.annotate(f"{name}\n{r['wer'] * 100:.1f}% WER, {r['parameters_m']}M params", (x, r["wer"] * 100),
                    xytext=(0, -24 if "large" in name else 12), textcoords="offset points", fontsize=7, ha="center")
    ax.set_xlim(0, 60)
    ax.set_xlabel("speed: minutes of audio transcribed per minute (RTX 3050 laptop GPU)")
    ax.set_ylabel("word error rate (%)")
    ax.set_ylim(0, max(r["wer"] for r in res["asr"].values()) * 100 * 1.25)
    ax.grid(alpha=.3)
    ax.set_title(f"Whisper on {len(res['talks'])} TED talks ({res['total_minutes']:.0f} minutes)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def grounding_chart(res, path):
    names = list(res["grounding"])
    data = [res["grounding"][n]["scores"] for n in names]
    fig, ax = plt.subplots(figsize=(6.8, 3.6), dpi=120)
    rng = np.random.default_rng(0)
    for i, d in enumerate(data):
        ax.scatter(d, i + rng.uniform(-0.15, 0.15, len(d)), s=8, alpha=.5,
                   color="#bbbbbb" if n_is_base(names[i]) else "#2a6fb0")
        ax.plot([np.median(d)] * 2, [i - 0.3, i + 0.3], color="black", lw=2)
    ax.axvline(res["unsupported_threshold_p90_of_baseline"], color="#c0392b", ls=":", lw=1)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels([f"notes from {n}" if not n_is_base(n) else n for n in names], fontsize=8)
    ax.set_xlabel("support: best match between a note bullet and the human transcript (cosine)")
    ax.set_title("Is each note bullet backed by what was said? (black = median, red = 'unsupported' line)", fontsize=8)
    ax.grid(axis="x", alpha=.3)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def n_is_base(name):
    return name.startswith("baseline")


if __name__ == "__main__":       # redraw the charts from saved results: python -m src.plots
    import json
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    res = json.loads((root / "results" / "metrics.json").read_text())
    sp = root / "results" / "speed.json"
    wer_speed_chart(res, root / "assets" / "wer_vs_speed.png", json.loads(sp.read_text()) if sp.exists() else None)
    grounding_chart(res, root / "assets" / "grounding.png")
