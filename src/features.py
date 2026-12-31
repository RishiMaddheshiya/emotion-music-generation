"""Audio -> log-Mel-spectrogram segments, segment labels and normalisation."""
import io

import librosa
import numpy as np
import soundfile as sf


def load_labelled_part(audio_bytes, cfg):
    """Decode one song, keep only the labelled seconds, return mono at sample_rate."""
    wave, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32", always_2d=True)
    start = cfg["label_start_seconds"]
    wave = wave[start * sr:(start + cfg["label_seconds"]) * sr].mean(axis=1)
    return librosa.resample(wave, orig_sr=sr, target_sr=cfg["sample_rate"])


def log_mel(audio, cfg):
    """Return a log-Mel-spectrogram in dB, shape (n_mels, frames)."""
    mel = librosa.feature.melspectrogram(
        y=audio, sr=cfg["sample_rate"], n_fft=cfg["n_fft"],
        hop_length=cfg["hop_length"], n_mels=cfg["n_mels"])
    # ref=1.0 is the same for every song, so loud songs stay louder than quiet ones.
    # amin=1e-8 sets the quietest possible value to -80 dB.
    return librosa.power_to_db(mel, ref=1.0, amin=1e-8, top_db=None)


def cut_segments(mel, arousal, valence, cfg):
    """Cut one song into segments. Each label is the mean over that segment's own time."""
    frames = cfg["segment_frames"]
    seconds = frames * cfg["hop_length"] / cfg["sample_rate"]
    label_times = np.arange(len(arousal)) / cfg["label_hz"]   # 0.0, 0.5, 1.0 ...
    mels, labels = [], []
    for i in range(mel.shape[1] // frames):
        inside = (label_times >= i * seconds) & (label_times < (i + 1) * seconds)
        mels.append(mel[:, i * frames:(i + 1) * frames])
        labels.append([np.mean(arousal[inside]), np.mean(valence[inside])])
    return np.array(mels, dtype=np.float16), np.array(labels, dtype=np.float32)


def fit_norm(train_mels):
    """Mean and std over every value in the TRAINING segments only."""
    total, total_sq, count = 0.0, 0.0, 0
    for segment in train_mels:
        segment = segment.astype(np.float64)
        total += segment.sum()
        total_sq += (segment ** 2).sum()
        count += segment.size
    mean = total / count
    return {"mean": float(mean), "std": float(np.sqrt(total_sq / count - mean ** 2))}


def normalise(mel, norm):
    return (mel - norm["mean"]) / norm["std"]


def denormalise(mel, norm):
    """Back to dB. The generator will need this later."""
    return mel * norm["std"] + norm["mean"]
