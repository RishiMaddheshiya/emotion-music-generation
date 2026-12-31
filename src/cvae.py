"""Convolutional Conditional VAE for log-Mel-spectrograms of shape (1, 128, 256)."""
import torch
from torch import nn

LATENT = 128
COND_SCALE = 3.0   # labels are mostly within +-0.5, so stretch them to a useful size


def down(c_in, c_out):
    return nn.Sequential(nn.Conv2d(c_in, c_out, 4, stride=2, padding=1),
                         nn.BatchNorm2d(c_out), nn.LeakyReLU(0.2))


def up(c_in, c_out):
    return nn.Sequential(nn.Upsample(scale_factor=2), nn.Conv2d(c_in, c_out, 3, padding=1),
                         nn.BatchNorm2d(c_out), nn.LeakyReLU(0.2))


class CVAE(nn.Module):
    def __init__(self):
        super().__init__()
        # The emotion enters the encoder as two extra constant "colour channels".
        self.encoder = nn.Sequential(down(3, 32), down(32, 64), down(64, 128),
                                     down(128, 256), down(256, 256), nn.Flatten())
        self.to_mu = nn.Linear(256 * 4 * 8, LATENT)
        self.to_logvar = nn.Linear(256 * 4 * 8, LATENT)
        # The emotion enters the decoder next to z.
        self.from_z = nn.Linear(LATENT + 2, 256 * 4 * 8)
        self.decoder = nn.Sequential(up(256, 256), up(256, 128), up(128, 64), up(64, 32),
                                     up(32, 32), nn.Conv2d(32, 1, 3, padding=1))

    def encode(self, x, emotion):
        maps = (emotion * COND_SCALE)[:, :, None, None].expand(-1, -1, *x.shape[2:])
        h = self.encoder(torch.cat([x, maps], dim=1))
        return self.to_mu(h), self.to_logvar(h).clamp(-10, 10)

    def decode(self, z, emotion):
        h = self.from_z(torch.cat([z, emotion * COND_SCALE], dim=1))
        return self.decoder(h.view(-1, 256, 4, 8))

    def forward(self, x, emotion):
        mu, logvar = self.encode(x, emotion)
        z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)   # reparameterisation
        return self.decode(z, emotion), mu, logvar


def vae_losses(recon, x, mu, logvar):
    """Return reconstruction MSE per pixel, and KL per spectrogram."""
    mse = nn.functional.mse_loss(recon, x)
    kl = -0.5 * (1 + logvar - mu ** 2 - logvar.exp()).sum(dim=1).mean()
    return mse, kl
