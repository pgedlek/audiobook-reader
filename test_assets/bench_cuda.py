"""Benchmark Piper CPU vs CUDA synthesis on the same Polish text."""

import time
from pathlib import Path

import onnxruntime as ort

# Load the CUDA/cuDNN libraries bundled in the venv's nvidia/* packages.
ort.preload_dlls()

from audiobook_reader.tts import PiperTTS, ensure_voice

print("onnxruntime:", ort.__version__)
print("providers  :", ort.get_available_providers())
print()

model = ensure_voice("pl_PL-bass-high", Path.home() / ".local/share/piper-voices")

# ~1.5k chars of Polish so the timing isn't dominated by startup.
para = (
    "To jest dłuższy fragment tekstu w języku polskim. "
    "Sprawdzamy, jak szybko działa synteza mowy na procesorze i na karcie graficznej. "
    "Każde zdanie jest osobno przetwarzane przez model neuronowy. "
    "Im dłuższy tekst, tym lepiej widać różnicę w wydajności. "
)
text = para * 6
print(f"text length: {len(text)} chars\n")


def run(use_cuda: bool) -> tuple[float, float]:
    tts = PiperTTS(model, use_cuda=use_cuda)
    # Confirm which provider Piper's session actually bound to.
    sess = getattr(tts.voice, "session", None) or getattr(tts.voice, "model", None)
    if sess is not None and hasattr(sess, "get_providers"):
        print(f"   -> session providers: {sess.get_providers()}")
    # warm-up (model load / first kernel compile) not counted
    list(tts.synthesize("Rozgrzewka."))
    start = time.perf_counter()
    total_samples = 0
    for chunk in tts.synthesize(text):
        total_samples += len(chunk.pcm) // 2
    elapsed = time.perf_counter() - start
    audio_secs = total_samples / 22050
    return elapsed, audio_secs


for label, cuda in [("CPU", False), ("CUDA (GPU)", True)]:
    try:
        elapsed, audio = run(cuda)
        rtf = audio / elapsed
        print(f"{label:12s}: {elapsed:5.2f}s wall  ->  {audio:5.1f}s audio  "
              f"({rtf:4.1f}x real-time, {len(text)/elapsed:6.0f} chars/s)")
    except Exception as e:
        print(f"{label:12s}: FAILED -> {type(e).__name__}: {e}")
