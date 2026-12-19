"""Long-form speech recognition with Whisper (Hugging Face transformers).

Audio longer than 30 seconds is cut into 30-second chunks with 5-second overlaps (the
transformers "chunked" algorithm), transcribed in batches on the GPU and stitched back together.
"""

import time

import numpy as np

MODELS = {
    "tiny.en": "openai/whisper-tiny.en",          # 39M parameters
    "base.en": "openai/whisper-base.en",          # 74M
    "small.en": "openai/whisper-small.en",        # 244M
    "large-v3-turbo": "openai/whisper-large-v3-turbo",  # 809M
}


def load_pipeline(name, device):
    import torch
    from transformers import pipeline
    return pipeline("automatic-speech-recognition", model=MODELS.get(name, name),
                    torch_dtype=torch.float16 if device == "cuda" else torch.float32, device=device)


def transcribe(pipe, audio: np.ndarray, sr: int = 16000, batch_size: int = 8):
    """Returns (text, seconds taken)."""
    t0 = time.time()
    english_only = str(pipe.model.name_or_path).endswith(".en")  # these reject a language option
    out = pipe({"raw": audio.astype(np.float32), "sampling_rate": sr},
               chunk_length_s=30, stride_length_s=5, batch_size=batch_size,
               generate_kwargs={} if english_only else {"language": "en", "task": "transcribe"})
    return out["text"].strip(), time.time() - t0


def load_audio_file(path, sr=16000):
    """Any format ffmpeg/libsndfile can read -> mono float32 at 16 kHz."""
    import librosa
    y, _ = librosa.load(path, sr=sr, mono=True)
    return y
