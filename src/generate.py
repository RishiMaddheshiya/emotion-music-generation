"""generate(arousal, valence, seed): a new ~5.9 s clip from the Conditional VAE.

Make the test clips:  python src/generate.py
"""
import csv
from functools import lru_cache
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch

from cvae import CVAE, LATENT
from features import denormalise
from predict import mood_name, predict_emotion

ROOT = Path(__file__).resolve().parent.parent
CHECKPOINT = ROOT / "checkpoints" / "cvae.pt"
MOODS = {"happy": (0.5, 0.5), "tense": (0.5, -0.4), "calm": (-0.4, 0.3), "sad": (-0.5, -0.4)}


@lru_cache(maxsize=1)
def load_generator():
    if not CHECKPOINT.exists():
        raise FileNotFoundError(f"Generator checkpoint not found: {CHECKPOINT}")
    saved = torch.load(CHECKPOINT, map_location="cpu")
    model = CVAE()
    model.load_state_dict(saved["model"])
    return model.eval(), saved["cfg"], saved["norm"]


def mel_to_audio(mel_db, cfg, seed=0):
    """Griffin-Lim: guess the phase that the spectrogram does not store."""
    power = librosa.db_to_power(mel_db)
    stft = librosa.feature.inverse.mel_to_stft(power, sr=cfg["sample_rate"], n_fft=cfg["n_fft"])
    return librosa.griffinlim(stft, n_iter=64, hop_length=cfg["hop_length"],
                              n_fft=cfg["n_fft"], random_state=seed)


def finish(audio, sr):
    """Peak-normalise and add 50 ms fades, so the clip neither clips nor clicks."""
    audio = 0.9 * audio / max(np.abs(audio).max(), 1e-8)
    n = int(0.05 * sr)
    audio[:n] *= np.linspace(0, 1, n)
    audio[-n:] *= np.linspace(1, 0, n)
    return audio.astype(np.float32)


def generate(arousal, valence, seed):
    """Return (audio, sample_rate, mel in dB). The same inputs give the same clip."""
    model, cfg, norm = load_generator()
    z = torch.randn(1, LATENT, generator=torch.Generator().manual_seed(seed))
    with torch.no_grad():
        mel = model.decode(z, torch.tensor([[arousal, valence]], dtype=torch.float32))
    mel_db = denormalise(mel[0, 0].numpy(), norm)
    audio = mel_to_audio(mel_db, cfg, seed)
    return finish(audio, cfg["sample_rate"]), cfg["sample_rate"], mel_db


if __name__ == "__main__":
    out = ROOT / "results" / "cvae_clips"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for mood, (arousal, valence) in MOODS.items():
        for seed in range(20):
            audio, sr, _ = generate(arousal, valence, seed)
            path = out / f"{mood}_{seed:02d}.wav"
            sf.write(path, audio, sr)
            p = predict_emotion(path)
            hit = p["mood"] == mood_name(arousal, valence)
            rows.append([path.name, mood, p["mood"], hit, p["arousal"], p["valence"]])
        r = rows[-20:]
        print(f"{mood:5s} target {arousal:+.1f} {valence:+.1f} | predicted mean "
              f"{np.mean([x[4] for x in r]):+.2f} {np.mean([x[5] for x in r]):+.2f} | "
              f"mood right {sum(x[3] for x in r)}/20", flush=True)
    print(f"total mood right: {sum(x[3] for x in rows)}/80 (chance is 20/80)")
    with open(out / "scores.csv", "w", newline="") as f:
        csv.writer(f).writerows([["file", "target", "predicted", "right", "arousal", "valence"], *rows])
