"""Make 20 clips per mood and check them in three ways.

1. DEAM classifier on the audio (with real EMOPIA clips as the control).
2. A small note-based judge fitted on real EMOPIA training clips.
3. Copy check: are long note runs lifted from the training clips?
Run:  python src/evaluate_music.py
"""
import csv

import numpy as np
import soundfile as sf
import torch

from generate_music import generate_notes, quadrant
from midi_data import MOODS, REPO_DIR, load_clips, tokens_to_notes
from predict import predict_emotion
from synth import SR, render

SECONDS, SEEDS, RUN = 10, range(20), 16
MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
device = "cuda" if torch.cuda.is_available() else "cpu"


def features(notes):
    """Notes per second, strength, middle key, note length, and major minus minor fit."""
    start, pitch, end, velocity = np.array(notes, float).T
    chroma = np.bincount(pitch.astype(int) % 12, weights=np.minimum(end - start, 1), minlength=12)
    fit = [max(np.corrcoef(np.roll(p, k), chroma)[0, 1] for k in range(12)) for p in (MAJOR, MINOR)]
    return [np.log(len(notes)), velocity.mean(), pitch.mean(), np.log((end - start).mean()),
            fit[0] - fit[1]]


def fit_judge(x, y):
    """Linear discriminant analysis: which mood's average is this clip closest to?"""
    means = np.array([x[y == k].mean(0) for k in range(4)])
    inverse = np.linalg.pinv(np.cov((x - means[y]).T))
    return lambda q: np.argmin([np.einsum("ij,jk,ik->i", q - m, inverse, q - m) for m in means], axis=0)


def intervals(pitches):
    """Every run of 16 notes as pitch steps, so a transposed copy is caught too."""
    d = np.diff(pitches).tolist()
    return {tuple(d[i:i + RUN - 1]) for i in range(len(d) - RUN + 2)}


def first_seconds(clip):
    return [n for n in tokens_to_notes(clip["tokens"]) if n[0] < SECONDS]


def audio_score(notes, path):
    sf.write(path, render(notes, SECONDS), SR)
    p = predict_emotion(path)
    return p["arousal"], p["valence"]


def report(name, y, av, note_pred):
    av = np.array(av)
    audio_pred = np.array([MOODS.index(quadrant(*p)) for p in av])
    print(f"\n{name}: DEAM classifier mood right {(audio_pred == y).sum()}/{len(y)}, "
          f"note judge right {(note_pred == y).sum()}/{len(y)}")
    for k, m in enumerate(MOODS):
        r = y == k
        print(f"  {m:5s} classifier arousal {av[r, 0].mean():+.2f} valence {av[r, 1].mean():+.2f}, "
              f"right {(audio_pred[r] == k).sum()}/{r.sum()} | note judge {(note_pred[r] == k).sum()}/{r.sum()}")
    high, low = av[np.isin(y, [0, 1]), 0], av[np.isin(y, [2, 3]), 0]
    print(f"  arousal: high moods {high.mean():+.2f}, low moods {low.mean():+.2f}")
    return audio_pred


if __name__ == "__main__":
    out = REPO_DIR / "results" / "music_clips"
    out.mkdir(parents=True, exist_ok=True)
    data = load_clips()
    keep = [c for c in data["train"] if len(first_seconds(c)) >= 8]
    judge = fit_judge(np.array([features(first_seconds(c)) for c in keep]),
                      np.array([c["mood"] for c in keep]))

    real = [c for c in data["val"] if len(first_seconds(c)) >= 8]
    y = np.array([c["mood"] for c in real])
    x_real = np.array([features(first_seconds(c)) for c in real])
    report("REAL EMOPIA validation clips (control)", y,
           [audio_score(first_seconds(c), out / "tmp.wav") for c in real], judge(x_real))
    (out / "tmp.wav").unlink()

    notes, y_new, av = [], [], []
    for k, mood in enumerate(MOODS):
        for seed in SEEDS:
            n = generate_notes(mood, seed, SECONDS, device)
            notes.append(n)
            y_new.append(k)
            av.append(audio_score(n, out / f"{mood}_{seed:02d}.wav"))
    y_new = np.array(y_new)
    x_new = np.array([features(n) for n in notes])
    note_pred = judge(x_new)
    audio_pred = report("GENERATED clips", y_new, av, note_pred)

    print("\nnotes per second / strength / major-minus-minor   real -> generated")
    for k, m in enumerate(MOODS):
        a, b = x_real[y == k].mean(0), x_new[y_new == k].mean(0)
        print(f"  {m:5s} {np.exp(a[0]) / SECONDS:4.1f} -> {np.exp(b[0]) / SECONDS:4.1f}   "
              f"{a[1]:3.0f} -> {b[1]:3.0f}   {a[4]:+.2f} -> {b[4]:+.2f}")

    seen = set().union(*(intervals([n[1] for n in tokens_to_notes(c["tokens"])]) for c in data["train"]))
    def copied(clips):
        return sum(bool(intervals([n[1] for n in c]) & seen) for c in clips)
    print(f"\nclips with a {RUN}-note run found in training: generated {copied(notes)}/{len(notes)}, "
          f"real validation {copied([first_seconds(c) for c in real])}/{len(real)}")

    with open(out / "scores.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "target", "classifier", "note_judge", "arousal", "valence"])
        for i, k in enumerate(y_new):
            w.writerow([f"{MOODS[k]}_{i % 20:02d}.wav", MOODS[k], MOODS[audio_pred[i]],
                        MOODS[note_pred[i]], round(av[i][0], 3), round(av[i][1], 3)])
