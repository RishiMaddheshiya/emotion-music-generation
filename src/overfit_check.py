"""Can each model memorise 32 segments? If not, the model or training code has a bug.

Run:  python src/overfit_check.py
"""
import json

import numpy as np
import torch
from torch import nn

from features import normalise
from models import MODELS
from preprocess import REPO_DIR, load_config, load_segments

N_SEGMENTS, STEPS = 32, 300

cfg = load_config()
device = "cuda" if torch.cuda.is_available() else "cpu"
cache_dir = REPO_DIR / "cache" / "full"
norm = json.loads((cache_dir / "norm.json").read_text())
splits = json.loads((cache_dir / "splits.json").read_text())

# One segment from each of 32 different training songs, so the labels vary.
mels, labels, ids = load_segments(cache_dir, cfg, limit=60)
songs, first_rows = np.unique(ids, return_index=True)
rows = first_rows[np.isin(songs, splits["train"])][:N_SEGMENTS]
x = torch.tensor(normalise(mels[rows].astype(np.float32), norm)).unsqueeze(1).to(device)
y = torch.tensor(labels[rows]).to(device)
print("device:", device, "| x:", tuple(x.shape), "| y:", tuple(y.shape))
print(f"MSE if we always guess the batch mean: {((y - y.mean(0)) ** 2).mean():.5f}")

for name, Model in MODELS.items():
    torch.manual_seed(cfg["seed"])
    model = Model(dropout=0.0).to(device)     # no dropout: here we WANT memorising
    optimiser = torch.optim.AdamW(model.parameters(), lr=1e-3)
    print(f"\n{name}: {sum(p.numel() for p in model.parameters()):,} parameters")
    model.train()
    for step in range(1, STEPS + 1):
        loss = nn.functional.mse_loss(model(x), y)
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        if step in (1, 10, 50, 100, 200, STEPS):
            print(f"  step {step:3d}  loss {loss.item():.5f}")
    print("  true vs predicted (arousal, valence):")
    with torch.no_grad():
        pred = model(x)
    for t, p in zip(y[:3].tolist(), pred[:3].tolist()):
        print(f"    {t[0]:+.2f} {t[1]:+.2f}   {p[0]:+.2f} {p[1]:+.2f}")
    shape_ok = all(model(x[..., :n]).shape == (N_SEGMENTS, 2) for n in (216, 256))
    print("  PASS" if loss.item() < 0.001 and shape_ok else "  FAIL", "- memorised the batch")
