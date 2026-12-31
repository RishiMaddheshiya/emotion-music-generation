"""Train the music Transformer with early stopping. Resumes after a disconnect.

Small test:  python src/train_music.py --limit 20
Full run:    python src/train_music.py
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

from midi_data import OFFSETS, REPO_DIR, load_clips
from music_transformer import CONTEXT, NO_MOOD, START, MusicTransformer

BATCH, LR, EVERY, MAX_STEPS, PATIENCE = 32, 3e-4, 200, 12000, 8
CKPT = REPO_DIR / "checkpoints"
device = "cuda" if torch.cuda.is_available() else "cpu"


def make_batch(clips, rng, augment):
    """Random crops that start on a note. Training crops are also moved up or down in pitch."""
    x = np.full((len(clips), CONTEXT + 1), START)
    target = np.full((len(clips), CONTEXT), -100)     # -100 is ignored by the loss
    for i, clip in enumerate(clips):
        notes = np.array(clip["tokens"]).reshape(-1, 4)
        first = rng.integers(0, max(1, len(notes) - CONTEXT // 4 + 1))
        notes = notes[first:first + CONTEXT // 4].copy()
        notes[0, 0] = 0
        if augment:
            keys = notes[:, 1] - OFFSETS[1]
            shift = rng.integers(max(-3, -keys.min()), min(3, 87 - keys.max()) + 1)
            notes[:, 1] += shift
        t = notes.ravel()
        x[i, 1:len(t) + 1] = t
        target[i, :len(t)] = t
    mood = np.array([c["mood"] for c in clips])
    if augment:                                       # sometimes hide the mood (for guidance)
        mood[rng.random(len(mood)) < 0.1] = NO_MOOD
    return [torch.from_numpy(a.astype(np.int64)).to(device) for a in (x[:, :-1], target, mood)]


def loss_of(model, batch):
    x, target, mood = batch
    return nn.functional.cross_entropy(model(x, mood).flatten(0, 1), target.flatten())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    limit = parser.parse_args().limit
    data = load_clips()
    train, val = data["train"], data["val"]
    if limit:      # can the model memorise a few clips? If not, there is a bug
        train = [train[i] for i in np.linspace(0, len(train) - 1, limit).astype(int)]
        MAX_STEPS = 1000
    val_rng = np.random.default_rng(0)
    val_batches = [make_batch(val[i:i + BATCH], val_rng, False)
                   for _ in range(3) for i in range(0, len(val), BATCH)]

    torch.manual_seed(42)
    model = MusicTransformer(dropout=0.0 if limit else 0.2).to(device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.05)
    state = {"step": 0, "best": float("inf"), "bad": 0, "log": []}
    last = CKPT / "music_last.pt"
    if last.exists() and not limit:
        saved = torch.load(last, map_location=device)
        model.load_state_dict(saved["model"])
        optimiser.load_state_dict(saved["optimiser"])
        state = saved["state"]
        print("resuming after step", state["step"])
    print(f"device {device}, {len(train)} train and {len(val)} val clips, "
          f"{sum(p.numel() for p in model.parameters()):,} parameters")

    while state["step"] < MAX_STEPS and state["bad"] < PATIENCE:
        rng = np.random.default_rng(42 + state["step"])
        model.train()
        total = 0.0
        for _ in range(EVERY):
            picks = rng.integers(0, len(train), BATCH)
            loss = loss_of(model, make_batch([train[i] for i in picks], rng, not limit))
            optimiser.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimiser.step()
            total += loss.item()
        state["step"] += EVERY
        model.eval()
        with torch.no_grad():
            val_loss = float(np.mean([loss_of(model, b).item() for b in val_batches]))
        state["log"].append([state["step"], total / EVERY, val_loss])
        better = val_loss < state["best"]
        state["bad"] = 0 if better or limit else state["bad"] + 1
        if better:
            state["best"] = val_loss
        if not limit:
            if better:
                torch.save({"model": model.state_dict(), "step": state["step"],
                            "val_loss": val_loss}, CKPT / "music.pt")
            torch.save({"model": model.state_dict(), "optimiser": optimiser.state_dict(),
                        "state": state}, last)
        print(f"step {state['step']:5d}  train {total / EVERY:.3f}  val {val_loss:.3f}"
              f"{'  *best' if better else ''}", flush=True)

    if limit:
        print("PASS" if total / EVERY < 1.0 else "FAIL", "- memorised", limit, "clips")
    else:
        steps, tr, va = zip(*state["log"])
        fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
        ax.plot(steps, tr, label="train")
        ax.plot(steps, va, label="validation")
        ax.set(xlabel="step", ylabel="cross-entropy", title="Music Transformer")
        ax.legend()
        fig.savefig(REPO_DIR / "results" / "music_losses.png", dpi=110)
        print(f"kept the model with validation loss {state['best']:.3f}")
