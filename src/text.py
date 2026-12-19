"""Text normalisation for word error rate (WER).

Whisper writes "It's 5 o'clock, Dr. Smith!" while TED-LIUM's human transcripts are lower case,
unpunctuated, split contractions ("it 's") and contain <unk> markers. Comparing raw strings
would count all of that as errors. Both sides go through the same normaliser:
- TED-LIUM artefacts: drop <unk>, re-join split contractions (it 's -> it's)
- Whisper's own English normaliser (lower case, punctuation, numbers, British/American spelling),
  falling back to a simple lower-case/punctuation strip when transformers is not installed.
"""

import re

_NORMALISER = None


def tedlium_clean(text: str) -> str:
    text = re.sub(r"<unk>", " ", text)
    text = re.sub(r" '(s|re|ve|ll|d|m|t)\b", r"'\1", text)   # it 's -> it's
    text = re.sub(r" n't\b", "n't", text)                     # do n't -> don't
    return re.sub(r"\s+", " ", text).strip()


def basic_normalise(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^\w\s']", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def normalise(text: str) -> str:
    global _NORMALISER
    if _NORMALISER is None:
        try:
            from transformers import WhisperTokenizer
            tok = WhisperTokenizer.from_pretrained("openai/whisper-tiny.en")
            _NORMALISER = tok.normalize
        except Exception:  # offline or transformers missing
            _NORMALISER = basic_normalise
    return _NORMALISER(tedlium_clean(text))


def wer(reference: str, hypothesis: str) -> dict:
    """Word error rate after normalising both sides, with its parts."""
    import jiwer
    ref, hyp = normalise(reference), normalise(hypothesis)
    o = jiwer.process_words(ref, hyp)
    n = o.hits + o.substitutions + o.deletions
    return {"wer": round(o.wer, 4), "substitutions": o.substitutions, "deletions": o.deletions,
            "insertions": o.insertions, "reference_words": n}


def sentences(text: str):
    """Split a transcript into sentence-like pieces. Human TED-LIUM transcripts have no
    punctuation, so unpunctuated text is cut into 25-word pieces instead."""
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+", text) if p.strip()]
    if len(parts) > 1:
        return parts
    w = text.split()
    return [" ".join(w[i:i + 25]) for i in range(0, len(w), 25)]
