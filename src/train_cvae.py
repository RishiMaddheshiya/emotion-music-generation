"""Train the Conditional VAE with KL warm-up, logging both losses separately.

Run:  python src/train_cvae.py
Run the same command again after a disconnect: it continues from the last epoch.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from cvae import CVAE, LATENT, vae_losses
from features import denormalise
from preprocess import load_config
from train_classifier import CKPT, RESULTS, device, load_split_tensors

BATCH, LR = 64, 5e-4
WARMUP, MAX_EPOCHS, PATIENCE = 20, 100, 12
PIXELS = 128 * 256
MOODS = {"Happy": (0.5, 0.5), "Tense": (0.5, -0.4), "Calm": (-0.4, 0.3), "Sad": (-0.5, -0.4)}


def total_loss(mse, kl, beta):
    return mse + beta * kl / PIXELS


@torch.no_grad()
def validate(model, x, y):
    model.eval()
    torch.manual_seed(0)   # the same noise every epoch, so epochs are comparable
    mse = kl = 0.0
    for bx, by in zip(x.split(256), y.split(256)):
        recon, mu, logvar = model(bx.float(), by)
        m, k = vae_losses(recon, bx.float(), mu, logvar)
        mse += m.item() * len(bx)
        kl += k.item() * len(bx)
    return mse / len(x), kl / len(x)


if __name__ == "__main__":
    cfg = load_config()
    data, norm = load_split_tensors(cfg)
    x, y = data["train"]
    torch.manual_seed(cfg["seed"])
    model = CVAE().to(device)
    optimiser = torch.optim.Adam(model.parameters(), lr=LR)
    print(f"device: {device}, {sum(p.numel() for p in model.parameters()):,} parameters")

    last_path, best_path = CKPT / "cvae_last.pt", CKPT / "cvae.pt"
    state = {"epoch": 0, "best": float("inf"), "bad": 0, "log": []}
    if last_path.exists():
        saved = torch.load(last_path, map_location=device)
        model.load_state_dict(saved["model"])
        optimiser.load_state_dict(saved["optimiser"])
        state = saved["state"]
        print("resuming after epoch", state["epoch"])

    while state["epoch"] < MAX_EPOCHS and state["bad"] < PATIENCE:
        state["epoch"] += 1
        beta = min(1.0, state["epoch"] / WARMUP)
        torch.manual_seed(cfg["seed"] + state["epoch"])
        model.train()
        sums = [0.0, 0.0]
        for rows in torch.randperm(len(x)).to(device).split(BATCH):
            bx = x[rows].float()
            recon, mu, logvar = model(bx, y[rows])
            mse, kl = vae_losses(recon, bx, mu, logvar)
            optimiser.zero_grad()
            total_loss(mse, kl, beta).backward()
            optimiser.step()
            sums[0] += mse.item() * len(rows)
            sums[1] += kl.item() * len(rows)
        val_mse, val_kl = validate(model, *data["val"])
        state["log"].append([beta, sums[0] / len(x), sums[1] / len(x), val_mse, val_kl])
        # Epochs are only comparable once beta has reached 1.
        val_total, note = total_loss(val_mse, val_kl, 1.0), ""
        if beta == 1.0:
            state["bad"] += 1
            if val_total < state["best"]:
                state["best"], state["bad"], note = val_total, 0, " *best"
                torch.save({"model": model.state_dict(), "cfg": cfg, "norm": norm,
                            "epoch": state["epoch"]}, best_path)
        torch.save({"model": model.state_dict(), "optimiser": optimiser.state_dict(),
                    "state": state}, last_path)
        print(f"epoch {state['epoch']:3d} beta {beta:.2f} | train rec {sums[0] / len(x):.4f} "
              f"KL {sums[1] / len(x):6.1f} | val rec {val_mse:.4f} KL {val_kl:6.1f}{note}", flush=True)

    saved = torch.load(best_path, map_location=device)
    model.load_state_dict(saved["model"])
    model.eval()
    vx, vy = data["val"]
    base = ((vx.float() - x.float().mean(0)) ** 2).mean().item()
    print(f"\nkept epoch {saved['epoch']}. val rec {state['log'][saved['epoch'] - 1][3]:.4f}, "
          f"average-spectrogram baseline {base:.4f}")

    # Plot 1: the two losses
    log = list(zip(*state["log"]))
    fig, ax = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for a, title, tr, va in [(ax[0], "Reconstruction (MSE)", 1, 3), (ax[1], "KL", 2, 4)]:
        a.plot(range(1, len(log[tr]) + 1), log[tr], label="train")
        a.plot(range(1, len(log[va]) + 1), log[va], label="validation")
        a.set(title=title, xlabel="epoch")
        a.legend()
    fig.savefig(RESULTS / "cvae_losses.png", dpi=110)

    # Plot 2: real vs rebuilt, then one new spectrogram per mood from the SAME z
    with torch.no_grad():
        pick = [0, len(vx) // 3, 2 * len(vx) // 3, len(vx) - 1]
        real = vx[pick].float()
        rebuilt = model.decode(model.encode(real, vy[pick])[0], vy[pick])
        torch.manual_seed(cfg["seed"])
        z = torch.randn(1, LATENT, device=device).expand(4, -1)
        new = model.decode(z, torch.tensor(list(MOODS.values()), device=device))
    fig, ax = plt.subplots(3, 4, figsize=(12, 7), layout="constrained")
    for row, (name, images) in enumerate([("Real", real), ("Rebuilt", rebuilt), ("New", new)]):
        for col in range(4):
            ax[row, col].imshow(denormalise(images[col, 0].cpu().numpy(), norm), origin="lower",
                                aspect="auto", cmap="magma", vmin=-60, vmax=40)
            ax[row, col].set(xticks=[], yticks=[],
                             title=f"New: {list(MOODS)[col]}" if row == 2 else name)
    fig.savefig(RESULTS / "cvae_samples.png", dpi=110)
    for name, image in zip(MOODS, new):
        print(f"{name}: average level {denormalise(image.mean().item(), norm):.1f} dB")
