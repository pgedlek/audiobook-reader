"""OmniVoice inference process. Runs in OmniVoice's own virtualenv, not the app's.

Started by ``omnivoice.OmniVoiceTTS``. Must stay free of ``audiobook_reader``
imports, because the app's packages aren't installed in that virtualenv.

Protocol: one JSON string per line on stdin; for each, stdout gets a 4-byte
little-endian length followed by that many bytes of 16-bit mono PCM. A first
4-byte message carries the sample rate once the model has loaded.
"""

import argparse
import json
import os
import struct
import sys

# Python puts this script's folder first on the path, where our own omnivoice.py
# would hide the real omnivoice library.
sys.path.pop(0)

# Everything is already on disk: never contact Hugging Face or fetch compiled
# add-ons from it. Without this, starting fails whenever the site is unreachable.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["USE_HUB_KERNELS"] = "NO"

# Libraries print to stdout; keep the real one for audio and send the rest to stderr.
_audio_out = os.fdopen(os.dup(1), "wb")
os.dup2(2, 1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--ref-audio", required=True)
    parser.add_argument("--ref-text", required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--speed", type=float, default=None)
    args = parser.parse_args()

    import numpy as np
    import torch
    from omnivoice import OmniVoice

    model = OmniVoice.from_pretrained(args.model, device_map="cuda:0", dtype=torch.float16)
    voice = model.create_voice_clone_prompt(ref_audio=args.ref_audio, ref_text=args.ref_text)
    _audio_out.write(struct.pack("<I", model.sampling_rate))
    _audio_out.flush()

    for line in sys.stdin:
        torch.manual_seed(1)  # same seed each time keeps the narrator consistent
        audio = model.generate(
            text=json.loads(line),
            language="pl",
            voice_clone_prompt=voice,
            num_step=args.steps,
            speed=args.speed,
        )[0]
        pcm = (np.clip(audio, -1.0, 1.0) * 32767).astype("<i2").tobytes()
        _audio_out.write(struct.pack("<I", len(pcm)) + pcm)
        _audio_out.flush()


if __name__ == "__main__":
    main()
