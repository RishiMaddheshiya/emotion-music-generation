"""Score the kept classifier on the test set against a predict-the-training-mean baseline.

Run:  python src/evaluate_classifier.py
"""
import json

import numpy as np
import torch

from models import MODELS
from train_classifier import CKPT, RESULTS, device, load_split_tensors, predict


def scores(true, pred):
    error = true - pred
    constant = np.std(pred) < 1e-6
    return {"RMSE": float(np.sqrt(np.mean(error ** 2))),
            "R2": float(1 - np.sum(error ** 2) / np.sum((true - true.mean()) ** 2)),
            "Pearson": None if constant else float(np.corrcoef(true, pred)[0, 1])}


saved = torch.load(CKPT / "classifier.pt", map_location=device)
model = MODELS[saved["name"]]().to(device)
model.load_state_dict(saved["model"])
data, _ = load_split_tensors(saved["cfg"])
x, y = data["test"]
true, pred = y.cpu().numpy(), predict(model, x).cpu().numpy()
baseline = np.tile(data["train"][1].mean(0).cpu().numpy(), (len(true), 1))

results = {"model": saved["name"], "epoch": saved["epoch"], "test_segments": len(true)}
print(f"\nmodel: {saved['name']} (epoch {saved['epoch']}), {len(true)} test segments")
for i, dim in enumerate(["arousal", "valence"]):
    results[dim] = {"model": scores(true[:, i], pred[:, i]),
                    "baseline": scores(true[:, i], baseline[:, i])}
    for who, s in results[dim].items():
        r = "n/a" if s["Pearson"] is None else f"{s['Pearson']:.3f}"
        print(f"{dim} {who:8s}  RMSE {s['RMSE']:.3f}  R2 {s['R2']:+.3f}  Pearson {r}")
    better = results[dim]["model"]["RMSE"] < results[dim]["baseline"]["RMSE"]
    print("  PASS" if better else "  FAIL", f"- beats the baseline on {dim}")
(RESULTS / "classifier_test.json").write_text(json.dumps(results, indent=2))
