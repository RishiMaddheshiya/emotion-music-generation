"""Train the CNN and the CNN + LSTM with early stopping, then keep the better one.

Run:  python src/train_classifier.py
Run the same command again after a disconnect: it continues from the last epoch.
"""
import json
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

from features import normalise
from models import MODELS
from preprocess import REPO_DIR, load_config, load_segments

BATCH, LR, WEIGHT_DECAY = 64, 5e-4, 1e-2
MAX_EPOCHS, PATIENCE = 60, 8
CKPT, RESULTS = REPO_DIR / "checkpoints", REPO_DIR / "results"
device = "cuda" if torch.cuda.is_available() else "cpu"


def load_split_tensors(cfg):
    """Return {split: (x, y)} on the device, plus the normalisation statistics."""
    cache_dir = REPO_DIR / "cache" / "full"
    norm = json.loads((cache_dir / "norm.json").read_text())
    splits = json.loads((cache_dir / "splits.json").read_text())
    mels, labels, ids = load_segments(cache_dir, cfg)
    data = {}
    for name, songs in splits.items():
        rows = np.isin(ids, songs)
        x = torch.from_numpy(normalise(mels[rows].astype(np.float32), norm).astype(np.float16))
        data[name] = (x.unsqueeze(1).to(device), torch.from_numpy(labels[rows]).to(device))
    return data, norm


@torch.no_grad()
def predict(model, x):
    model.eval()
    return torch.cat([model(b.float()) for b in x.split(256)])


def train_one(name, data, cfg, norm):
    last_path, best_path = CKPT / f"{name}_last.pt", CKPT / f"{name}_best.pt"
    torch.manual_seed(cfg["seed"])
    model = MODELS[name]().to(device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    state = {"epoch": 0, "best": float("inf"), "bad": 0, "train": [], "val": []}
    if last_path.exists():
        saved = torch.load(last_path, map_location=device)
        model.load_state_dict(saved["model"])
        optimiser.load_state_dict(saved["optimiser"])
        state = saved["state"]
        print(f"{name}: resuming after epoch {state['epoch']}")

    x, y = data["train"]
    while state["epoch"] < MAX_EPOCHS and state["bad"] < PATIENCE:
        state["epoch"] += 1
        order = torch.randperm(len(x), generator=torch.Generator().manual_seed(
            cfg["seed"] + state["epoch"])).to(device)
        model.train()
        total = 0.0
        for rows in order.split(BATCH):
            loss = nn.functional.mse_loss(model(x[rows].float()), y[rows])
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            total += loss.item() * len(rows)
        val_loss = nn.functional.mse_loss(predict(model, data["val"][0]), data["val"][1]).item()
        state["train"].append(total / len(x))
        state["val"].append(val_loss)
        improved = val_loss < state["best"]
        state["bad"] = 0 if improved else state["bad"] + 1
        if improved:
            state["best"] = val_loss
            torch.save({"name": name, "model": model.state_dict(), "cfg": cfg, "norm": norm,
                        "epoch": state["epoch"], "val_loss": val_loss}, best_path)
        torch.save({"model": model.state_dict(), "optimiser": optimiser.state_dict(),
                    "state": state}, last_path)
        print(f"{name} epoch {state['epoch']:2d}  train {state['train'][-1]:.4f}  "
              f"val {val_loss:.4f}{'  *best' if improved else ''}", flush=True)
    return state


if __name__ == "__main__":
    cfg = load_config()
    data, norm = load_split_tensors(cfg)
    print("device:", device, {k: tuple(v[0].shape) for k, v in data.items()})
    base = nn.functional.mse_loss(data["train"][1].mean(0).expand_as(data["val"][1]), data["val"][1])
    print(f"validation MSE of the mean baseline: {base:.4f}\n")

    states = {name: train_one(name, data, cfg, norm) for name in MODELS}

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, layout="constrained")
    for ax, (name, s) in zip(axes, states.items()):
        epochs = range(1, len(s["train"]) + 1)
        ax.plot(epochs, s["train"], label="train")
        ax.plot(epochs, s["val"], label="validation")
        ax.axhline(base.item(), color="grey", ls="--", label="mean baseline")
        ax.set(title=name, xlabel="epoch")
        ax.legend()
    axes[0].set_ylabel("MSE")
    fig.savefig(RESULTS / "classifier_loss_curves.png", dpi=120)

    winner = min(states, key=lambda n: states[n]["best"])
    shutil.copy(CKPT / f"{winner}_best.pt", CKPT / "classifier.pt")
    print("\nbest validation MSE:", {n: round(s["best"], 4) for n, s in states.items()})
    print("kept:", winner)
