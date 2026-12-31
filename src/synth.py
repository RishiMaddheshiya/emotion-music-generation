"""A simple piano-like synthesiser in NumPy, so no extra program is needed on Windows."""
import numpy as np

SR = 22050


def play_note(pitch, seconds, velocity):
    """One struck string: harmonics that fade out, the high ones faster."""
    release = 0.25
    t = np.arange(int((seconds + release) * SR)) / SR
    f0 = 440 * 2 ** ((pitch - 69) / 12)
    loud = velocity / 127
    decay = 0.8 + 2.5 * max(pitch - 40, 0) / 48        # high keys die away sooner
    wave = np.zeros(len(t))
    for k in range(1, 11):
        f = f0 * k * np.sqrt(1 + 0.0004 * k * k)       # real strings are slightly out of tune
        if f > SR / 2.2:
            break
        level = (0.35 + 0.4 * loud) ** (k - 1) / k ** 0.3   # harder hits sound brighter
        wave += level * np.exp(-decay * (1 + 0.35 * (k - 1)) * t) * np.sin(2 * np.pi * f * t)
    wave *= np.minimum(1, t / 0.004)                   # 4 ms attack, no click
    wave *= np.clip((seconds + release - t) / release, 0, 1)
    return loud ** 1.5 * wave


def render(notes, seconds):
    """Turn (start, pitch, end, velocity) notes into a peak-normalised clip with fades."""
    audio = np.zeros(int(seconds * SR))
    for start, pitch, end, velocity in notes:
        if start >= seconds:
            continue
        wave = play_note(pitch, min(end, seconds) - start, velocity)
        i = int(start * SR)
        audio[i:i + len(wave)] += wave[:len(audio) - i]
    audio *= 0.9 / max(np.abs(audio).max(), 1e-8)
    n_in, n_out = int(0.01 * SR), int(0.4 * SR)
    audio[:n_in] *= np.linspace(0, 1, n_in)
    audio[-n_out:] *= np.linspace(1, 0, n_out)
    return audio.astype(np.float32)
