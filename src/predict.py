"""predict_emotion(audio_path): arousal, valence and mood of a 5-15 s clip."""
from functools import lru_cache
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch

from features import log_mel, normalise
from models import MODELS

CHECKPOINT = Path(__file__).resolve().parent.parent / "checkpoints" / "classifier.pt"
MIN_SECONDS, MAX_SECONDS, TOLERANCE = 5, 15, 0.1   # mp3 files can be a few ms longer


@lru_cache(maxsize=1)
def load_classifier():
    """Load the model once, on the CPU, so it also runs on a normal PC."""
    if not CHECKPOINT.exists():
        raise FileNotFoundError(f"Classifier checkpoint not found: {CHECKPOINT}")
    saved = torch.load(CHECKPOINT, map_location="cpu")
    model = MODELS[saved["name"]]()
    model.load_state_dict(saved["model"])
    return model.eval(), saved["cfg"], saved["norm"]


def mood_name(arousal, valence):
    if arousal > 0:
        return "Happy/excited" if valence > 0 else "Tense/angry"
    return "Calm/peaceful" if valence > 0 else "Sad"


def predict_emotion(audio_path):
    """Return {"arousal", "valence", "mood"}. Raises ValueError for unusable clips."""
    model, cfg, norm = load_classifier()
    try:
        wave, sr = sf.read(str(audio_path), dtype="float32", always_2d=True)
    except Exception as e:
        raise ValueError(f"Could not read this file as audio: {e}") from e
    seconds = len(wave) / sr
    if not MIN_SECONDS - TOLERANCE <= seconds <= MAX_SECONDS + TOLERANCE:
        raise ValueError(f"The clip is {seconds:.1f} s long. Please use 5 to 15 s.")

    audio = librosa.resample(wave.mean(axis=1), orig_sr=sr, target_sr=cfg["sample_rate"])
    mel = normalise(log_mel(audio, cfg), norm).astype(np.float32)
    with torch.no_grad():   # the model averages over time, so any clip length works
        arousal, valence = model(torch.from_numpy(mel)[None, None])[0].tolist()
    return {"arousal": arousal, "valence": valence, "mood": mood_name(arousal, valence)}
