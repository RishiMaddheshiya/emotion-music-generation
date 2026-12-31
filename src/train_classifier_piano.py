"""Teach the classifier solo piano too, without forgetting full songs.

It continues from the DEAM classifier on DEAM segments plus rendered EMOPIA training clips.
Generated clips are never used for training or for choosing the model.
The new model replaces the old one only if, on VALIDATION data, full songs get at most
10% worse and piano gets better. The old model is kept as classifier_deam.pt.
Run:  python src/train_classifier_piano.py
"""
import csv
import json
import shutil
from multiprocessing import Pool

import numpy as np
import soundfile as sf
import torch
from torch import nn

from features import log_mel, normalise
from midi_data import MOODS, REPO_DIR, load_clips, tokens_to_notes
from models import MODELS
from preprocess import load_config
from synth import render
from train_classifier import CKPT, RESULTS, device, load_split_tensors, predict

SECONDS, CHUNK, LEVEL = 18, 100, 0.35       # EMOPIA has no numbers, so use +-0.35 per quadrant
TARGET = np.array([[1, 1], [1, -1], [-1, -1], [-1, 1]], np.float32) * LEVEL   # happy tense sad calm
EPOCHS, PATIENCE, LR, BATCH = 30, 6, 3e-4, 64
CACHE = REPO_DIR / "cache" / "piano"
cfg = load_config()


def clip_segments(tokens):
    """Render one MIDI clip and cut it into 256-frame spectrograms."""
    notes = [n for n in tokens_to_notes(tokens) if n[0] < SECONDS]
    seconds = min(SECONDS, max(6.0, notes[-1][0] + 1))
    mel = log_mel(render(notes, seconds), cfg)
    return np.array([mel[:, i:i + 256] for i in range(0, mel.shape[1] - 255, 256)], np.float16)


def piano_split(name, clips):
    """Return spectrograms, mood ids and clip numbers. Finished chunks are reused."""
    CACHE.mkdir(parents=True, exist_ok=True)
    parts = []
    with Pool() as pool:
        for start in range(0, len(clips), CHUNK):
            path = CACHE / f"{name}_{start:04d}.npz"
            if not path.exists():
                chunk = clips[start:start + CHUNK]
                mels = pool.map(clip_segments, [c["tokens"] for c in chunk])
                counts = [len(m) for m in mels]
                np.savez(path.with_name("tmp_" + path.name), mels=np.concatenate(mels),
                         mood=np.repeat([c["mood"] for c in chunk], counts),
                         clip=np.repeat(np.arange(start, start + len(chunk)), counts))
                path.with_name("tmp_" + path.name).replace(path)
                print("rendered", path.name, flush=True)
            with np.load(path) as z:
                parts.append((z["mels"], z["mood"], z["clip"]))
    return [np.concatenate(p) for p in zip(*parts)]


def quadrant_id(av):
    """Arousal, valence rows -> 0 happy, 1 tense, 2 sad, 3 calm."""
    high, positive = av[:, 0] > 0, av[:, 1] > 0
    return np.select([high & positive, high & ~positive, ~high & ~positive], [0, 1, 2], 3)


def load_model(path):
    saved = torch.load(path, map_location=device)
    model = MODELS[saved["name"]]().to(device)
    model.load_state_dict(saved["model"])
    return model, saved


def rmse(pred, y):
    return ((pred - y) ** 2).mean(0).sqrt().tolist()


def rescore_generated(model, norm):
    """Score the existing generated .wav files. The files themselves do not change."""
    folder = RESULTS / "music_clips"
    with open(folder / "scores.csv") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        audio, sr = sf.read(folder / row["file"], dtype="float32")
        x = normalise(log_mel(audio, cfg), norm).astype(np.float32)
        p = predict(model, torch.from_numpy(x)[None, None].to(device)).cpu().numpy()
        row["classifier"] = MOODS[quadrant_id(p)[0]]
        row["arousal"], row["valence"] = round(float(p[0, 0]), 3), round(float(p[0, 1]), 3)
    return rows


if __name__ == "__main__":
    data, norm = load_split_tensors(cfg)
    clips = load_clips()
    piano = {}
    for name in ("train", "val"):
        mels, mood, clip = piano_split(name, clips[name])
        x = torch.from_numpy(normalise(mels.astype(np.float32), norm).astype(np.float16))
        piano[name] = (x.unsqueeze(1).to(device), torch.from_numpy(TARGET[mood]).to(device), mood, clip)
        print(f"piano {name}: {len(mood)} segments from {len(np.unique(clip))} clips")

    old_path = CKPT / "classifier_deam.pt"
    if not old_path.exists():
        shutil.copy(CKPT / "classifier.pt", old_path)

    def validate(model):
        """DEAM validation MSE, piano validation MSE, and piano clips with the right mood."""
        deam = nn.functional.mse_loss(predict(model, data["val"][0]), data["val"][1]).item()
        px, py, mood, clip = piano["val"]
        p = predict(model, px)
        numbers = np.unique(clip)
        per_clip = np.array([p.cpu().numpy()[clip == c].mean(0) for c in numbers])
        truth = np.array([mood[clip == c][0] for c in numbers])
        return deam, nn.functional.mse_loss(p, py).item(), (quadrant_id(per_clip) == truth).mean()

    model, saved = load_model(old_path)
    old_scores = validate(model)
    print("before: DEAM val MSE {:.4f}, piano val MSE {:.4f}, piano mood right {:.0%}".format(*old_scores))

    x = torch.cat([data["train"][0], piano["train"][0]])
    y = torch.cat([data["train"][1], piano["train"][1]])
    torch.manual_seed(cfg["seed"])
    optimiser = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-2)
    best, bad, new_path = float("inf"), 0, CKPT / "classifier_piano.pt"
    for epoch in range(1, EPOCHS + 1):
        model.train()
        for rows in torch.randperm(len(x)).to(device).split(BATCH):
            loss = nn.functional.mse_loss(model(x[rows].float()), y[rows])
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
        s = validate(model)
        better = s[0] + s[1] < best           # both kinds of music count equally
        bad = 0 if better else bad + 1
        if better:
            best, new_scores = s[0] + s[1], s
            torch.save({**saved, "model": model.state_dict(), "epoch": epoch, "val_loss": s[0]}, new_path)
        print("epoch {:2d}  DEAM val {:.4f}  piano val {:.4f}  piano mood right {:.0%}{}".format(
            epoch, *s, "  *best" if better else ""), flush=True)
        if bad == PATIENCE:
            break

    accept = new_scores[0] <= 1.10 * old_scores[0] and new_scores[2] > old_scores[2]
    print(f"\nvalidation decision: {'ACCEPT' if accept else 'REJECT'} the new model")

    print("\nfinal comparison on data not used for the decision")
    summary = {"accepted": bool(accept), "piano_validation_mood_right": [old_scores[2], new_scores[2]]}
    for label, path in [("old", old_path), ("new", new_path)]:
        m, _ = load_model(path)
        a, v = rmse(predict(m, data["test"][0]), data["test"][1])
        rows = rescore_generated(m, norm)
        hits = {k: sum(r["classifier"] == k for r in rows if r["target"] == k) for k in MOODS}
        print(f"{label}: DEAM test RMSE arousal {a:.3f} valence {v:.3f} | "
              f"generated clips right {sum(hits.values())}/{len(rows)} {hits}")
        summary[label] = {"deam_test_rmse": [float(a), float(v)], "generated_right": hits}
    (RESULTS / "classifier_piano.json").write_text(json.dumps(summary, indent=2, default=float))
    if accept:
        shutil.copy(new_path, CKPT / "classifier.pt")
        with open(RESULTS / "music_clips" / "scores.csv", "w", newline="") as f:
            w = csv.DictWriter(f, rows[0].keys())
            w.writeheader()
            w.writerows(rows)
        print("classifier.pt is now the new model; the old one is classifier_deam.pt")
