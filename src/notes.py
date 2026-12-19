"""Transcript -> study notes with a small local LLM, plus checks on the notes.

Model: Qwen2.5-3B-Instruct loaded in 4-bit (about 2.2 GB of GPU memory), so it runs next to
nothing else on a 4 GB laptop GPU and no data leaves the machine.

Short transcripts (up to ~5,000 words, a TED talk or a short lecture) go to the model in one
call. Longer ones are split into ~2,500-word parts; each part is turned into bullet points,
and the bullets are then merged into one set of notes (map-reduce).
"""

import re

import numpy as np

LLM = "Qwen/Qwen2.5-3B-Instruct"
SYSTEM = ("You write concise, accurate study notes from lecture transcripts. Use only facts stated in "
          "the transcript. Do not add outside knowledge. The transcript was made by speech recognition "
          "and may contain misheard words.")
FORMAT = """Format (Markdown):
# <short title>
## Main idea
<one or two sentences>
## Key points
- <6 to 10 bullets, each one specific fact, claim or example from the talk>
## Terms and names
- <important terms, people or numbers mentioned, each with a few words of context>"""
NOTES_PROMPT = "Write study notes for this lecture transcript.\n\n" + FORMAT + '\n\nTranscript:\n"""{text}"""'
PART_PROMPT = """List the key points of this part of a lecture as 4 to 8 short bullets.
Only facts stated in the text.

Text:
\"\"\"{text}\"\"\""""
MERGE_PROMPT = """These bullet lists summarise consecutive parts of one lecture, in order.
Combine them into study notes, removing repeats.

{format}

Bullet lists:
{text}"""


class NoteWriter:
    def __init__(self, device="cuda", model=LLM):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        self.tok = AutoTokenizer.from_pretrained(model)
        q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16,
                               bnb_4bit_quant_type="nf4") if device == "cuda" else None
        self.model = AutoModelForCausalLM.from_pretrained(model, quantization_config=q, device_map=device,
                                                          torch_dtype=torch.float16 if device == "cuda" else torch.float32)
        self.model.eval()

    def ask(self, prompt, max_new_tokens=700):
        import torch
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]
        enc = self.tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True)
        ids = enc["input_ids"].to(self.model.device)
        with torch.no_grad():
            out = self.model.generate(ids, attention_mask=enc["attention_mask"].to(self.model.device),
                                      max_new_tokens=max_new_tokens, do_sample=False,
                                      repetition_penalty=1.05, pad_token_id=self.tok.eos_token_id)
        return self.tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()

    def notes(self, transcript, single_call_words=5000, part_words=2500):
        words = transcript.split()
        if len(words) <= single_call_words:
            return self.ask(NOTES_PROMPT.format(text=transcript))
        parts = [" ".join(words[i:i + part_words]) for i in range(0, len(words), part_words)]
        bullets = [self.ask(PART_PROMPT.format(text=p), max_new_tokens=400) for p in parts]
        return self.ask(MERGE_PROMPT.format(format=FORMAT, text="\n\n".join(bullets)), max_new_tokens=900)


# ------------------------------------------------------------------ checks on the notes
def bullets(notes_md: str):
    """The bullet lines of the notes (key points and terms), without the '- ' marker."""
    return [re.sub(r"^\s*[-*]\s+", "", l).strip() for l in notes_md.splitlines()
            if re.match(r"^\s*[-*]\s+\S", l)]


class Grounding:
    """How well is each note bullet supported by the transcript? Each bullet is compared with
    every 3-sentence window of the transcript using sentence embeddings (all-MiniLM-L6-v2);
    its support score is the best cosine similarity. A bullet that restates the transcript
    scores high; one that adds outside facts scores low."""

    def __init__(self, device="cuda"):
        from sentence_transformers import SentenceTransformer
        self.m = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=device)

    def windows(self, transcript):
        from src.text import sentences
        s = sentences(transcript)
        return [" ".join(s[i:i + 3]) for i in range(0, max(len(s) - 2, 1))]

    def support(self, bullet_list, transcript):
        if not bullet_list:
            return np.array([])
        b = self.m.encode(bullet_list, normalize_embeddings=True, show_progress_bar=False)
        w = self.m.encode(self.windows(transcript), normalize_embeddings=True, show_progress_bar=False, batch_size=64)
        return (b @ w.T).max(1)

    def agreement(self, bullets_a, bullets_b):
        """For each bullet in A, similarity to its closest bullet in B (do two sets of notes say the same things?)."""
        if not bullets_a or not bullets_b:
            return np.array([])
        a = self.m.encode(bullets_a, normalize_embeddings=True, show_progress_bar=False)
        b = self.m.encode(bullets_b, normalize_embeddings=True, show_progress_bar=False)
        return (a @ b.T).max(1)
