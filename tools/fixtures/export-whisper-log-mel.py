"""Export a log-mel reference from Hugging Face `WhisperFeatureExtractor`.

The independent reference for `infer_model_input::audio`: a fixed synthetic signal is computed
in float64 and rounded to float32 (so the Rust test regenerates the same samples), then the
extractor of a package's `preprocessor_config.json` turns it into features. The output records
the signal definition and the extractor settings beside the features.
"""

import argparse
import json
import math

import numpy as np
from transformers import WhisperFeatureExtractor

SAMPLES = 4817
RATE = 16_000
# (amplitude, start Hz, end Hz): a linear chirp when the two frequencies differ.
TONES = [(0.5, 440.0, 440.0), (0.25, 200.0, 3200.0), (0.05, 5000.0, 5000.0)]


def signal() -> np.ndarray:
    n = np.arange(SAMPLES, dtype=np.float64)
    out = np.zeros(SAMPLES, dtype=np.float64)
    for amplitude, start, end in TONES:
        frequency = start + (end - start) * n / SAMPLES
        out += amplitude * np.sin(2.0 * math.pi * frequency * n / RATE)
    return out.astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--package", required=True, help="directory with preprocessor_config.json")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    extractor = WhisperFeatureExtractor.from_pretrained(args.package)
    features = extractor(
        signal(),
        sampling_rate=RATE,
        padding=True,
        truncation=False,
        return_attention_mask=True,
        return_tensors="np",
    )
    values = features["input_features"][0]
    reference = {
        "samples": SAMPLES,
        "sampling_rate": RATE,
        "tones": TONES,
        "feature_size": extractor.feature_size,
        "hop_length": extractor.hop_length,
        "n_fft": extractor.n_fft,
        "frames": int(values.shape[1]),
        "attention_frames": int(features["attention_mask"].sum()),
        # Row-major [feature_size, frames], as the extractor returns it.
        "features": [float(f"{v:.7g}") for v in values.reshape(-1).tolist()],
    }
    with open(args.out, "w") as handle:
        json.dump(reference, handle, separators=(",", ":"))


if __name__ == "__main__":
    main()
