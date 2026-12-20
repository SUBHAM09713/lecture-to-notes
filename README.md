# Lecture to notes: Whisper + a local LLM, with the transcript and the notes both checked

![tests](https://github.com/SUBHAM09713/lecture-to-notes/actions/workflows/tests.yml/badge.svg)

Turn a recorded lecture into study notes, entirely on a laptop. Whisper writes the transcript and
a small LLM (Qwen2.5-3B, 4-bit) writes the notes. Nothing leaves the machine.

Both steps are measured rather than eyeballed:

1. **Transcription** is scored against human transcripts (word error rate), for four Whisper sizes,
   along with speed.
2. **Notes** are checked bullet by bullet against what the speaker actually said, and compared
   with notes written from a perfect transcript. That shows how much speech-recognition errors
   change the notes.

**Results:**
- **Transcription:** Whisper large-v3-turbo transcribes 2.5 hours of TED talks with **3.0% word
  error rate**. Even the tiny model (38M parameters) gets 4.9%.
- **Notes:** every bullet is clearly drawn from the talk. None fall in the range typical of
  unrelated text, except one bullet built on a misheard name.
- **What goes wrong:** the main risk is not invented content. It is **proper names that speech
  recognition got wrong** ("Hahnemann Medical School" heard as "Hanuman"), which the LLM copies
  faithfully and the similarity check cannot see.

## Use it on your own lectures

```bash
pip install -r requirements.txt
python -m src.cli my_lecture.mp3                  # writes my_lecture.notes.md and my_lecture.transcript.txt
python -m src.cli my_lecture.m4a --model small.en # smaller, faster Whisper
```

Any audio format ffmpeg can read works. A 4 GB NVIDIA GPU is enough; CPU works but is slow.
Transcripts of up to ~5,000 words go to the LLM in one call. Longer lectures are split into parts,
summarised part by part, and merged.

## Evaluation data

The 11 test talks of [TED-LIUM 3](https://huggingface.co/datasets/distil-whisper/tedlium-long-form)
as full-length recordings with their human transcripts, 149 minutes in all. TED talks stand in
for lectures: one speaker, explanatory, 5–25 minutes. One "talk" in the set is a 6-second fragment.
It counts towards WER (which is weighted by words) but gets no notes.

**WER normalisation matters.** Whisper writes "It's 5 o'clock, Dr. Smith!" while TED-LIUM writes
"it 's five o'clock doctor smith". Both sides go through Whisper's English text normaliser, after
TED-LIUM's `<unk>` markers are removed and its split contractions re-joined (`src/text.py`).
Without that, punctuation and casing would be counted as errors.

## Results

### 1. Transcription accuracy

![WER vs model size](assets/wer_vs_speed.png)

| Whisper model | parameters | WER, all 11 talks | worst talk | speed (× real time) | GPU memory |
|---|---|---|---|---|---|
| tiny.en | 38M | 4.86% | 9.6% | 48.4× | 0.6 GB |
| base.en | 73M | 3.87% | 8.4% | 29.9× | 1.0 GB |
| small.en | 242M | 3.38% | 8.1% | 13.1× | 2.9 GB |
| **large-v3-turbo** | 809M | **3.05%** | 6.5% | 11.2× | 3.1 GB |

WER is pooled over 26,582 reference words: total errors divided by total words.

- **Diminishing returns.** A 20× larger model cuts errors from 4.9% to 3.0%. Most of that gain
  comes from the first step up (tiny → base).
- **The same talk is hardest for every model:** James Cameron's (6.5–9.6% WER), about twice
  the average.
- **large-v3-turbo is the sweet spot.** It is the most accurate, yet only 17% slower than small.en,
  because it has just 4 decoder layers. A 1-hour lecture takes about 5½ minutes on a laptop RTX 3050.
- Speeds come from `src/speed.py`: the same hour of audio per model, with the GPU to itself. The
  timings recorded in `metrics.json` were taken while other jobs shared the GPU, so don't compare those.

### 2. Are the notes backed by the talk?

![grounding](assets/grounding.png)

Each bullet (about 9 per talk; 86–94 per transcript source over the 10 talks) is compared with
every 3-sentence window of the **human** transcript using sentence embeddings. Its *support* is the
best match. As a baseline, the same bullets are scored against a *different* talk's transcript.
That gives the range of an unrelated bullet (median 0.23). Anything below that baseline's 90th
percentile (0.34) is treated as unsupported.

| notes written from | bullets | median support | below the "unrelated" line |
|---|---|---|---|
| human transcript | 89 | 0.63 | 0 |
| Whisper large-v3-turbo | 86 | 0.64 | 0 |
| Whisper tiny.en | 94 | 0.62 | 1 (1.1%) |
| *baseline: bullets vs a different talk* | 89 | 0.23 | – |

The notes stay on what was said. The one flagged bullet is the interesting one. It lists
*"Hanuman Medical School"*, tiny Whisper's mishearing of *Hahnemann Medical School* in Aimee
Mullins' talk. Large-v3-turbo heard it correctly.

### 3. Do transcription errors change the notes?

For every bullet in notes written from a Whisper transcript, I found its closest bullet in the notes
written from the human transcript:

| notes from | median similarity to human-transcript notes | bullets with a close match (> 0.7) |
|---|---|---|
| Whisper large-v3-turbo (3.0% WER) | 0.68 | 45% |
| Whisper tiny.en (4.9% WER) | 0.69 | 46% |

The two are indistinguishable. At these error rates, the notes differ from the "perfect-transcript"
notes mostly in *what the LLM chooses to list and how it words it*, not because of misheard words.
Choosing a bigger Whisper model barely changes the notes.

**Where errors do matter: names.** Overall WER hides them, but names are what students copy into
their notes. Some examples from the transcripts:

| what was said | tiny.en wrote | large-v3-turbo wrote |
|---|---|---|
| Hahnemann Medical School | Hanuman Medical School | Hahnemann Medical School |
| Dr. Pizzutillo | Dr. Pete Sotilo | Dr. Pizzotillo |

The LLM faithfully copies whatever the transcript says, and a similarity check scores
"Hanuman Medical School" as close to "Hahnemann Medical School". So **for lectures full of names
and technical terms, use the largest Whisper you can afford, and check names against the slides.**

### Example

Notes for Daniel Kahneman's talk on the experiencing vs remembering self, from the turbo transcript:
[`results/notes/whisper_large-v3-turbo__DanielKahneman.md`](results/notes/whisper_large-v3-turbo__DanielKahneman.md).
All 30 sets of notes and all 44 transcripts are in `results/`.

One habit to know about: the "Terms and names" section sometimes adds a generic definition
(e.g. what a Gallup survey is) that the speaker never gave, despite the prompt saying not to.

## Limitations

- TED talks are rehearsed, well recorded and in clear English. Real lectures have room echo,
  students' questions, slides being read aloud, and accents. Expect higher WER on your own recordings.
- The grounding score is a semantic-similarity proxy, not a fact check. A bullet can be on-topic
  yet wrong in a detail, such as a number, and still score well.
- One LLM, one prompt and greedy decoding were used. Other models or prompts will change the notes.
- Qwen2.5-3B-Instruct is released under the Qwen Research License (non-commercial).
- Transcription uses transformers' chunked long-form mode: 30-second windows with 5-second overlaps,
  stitched together. It is fast with batching. OpenAI's own sequential long-form decoding can be
  slightly more accurate at chunk boundaries.

## Reproduce

```bash
python -m src.run     # downloads the talks (240 MB) and models; ~1 hour on a laptop RTX 3050
pytest -q
```

Writes `results/metrics.json`, every transcript in `results/transcripts/`, every set of notes in
`results/notes/`, and the charts.

```
src/text.py    normalisation, WER, sentence splitting
src/asr.py     Whisper long-form transcription
src/notes.py   notes with Qwen2.5-3B (4-bit) + grounding and agreement checks
src/run.py     the evaluation
src/cli.py     your own recordings
```
