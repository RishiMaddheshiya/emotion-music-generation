"""A small GPT-style Transformer that predicts the next music token for a mood."""
import torch
from torch import nn

from midi_data import VOCAB

START, NO_MOOD = VOCAB, 4      # extra start token; mood id 4 means "mood hidden"
CONTEXT = 512                  # 128 notes


class MusicTransformer(nn.Module):
    def __init__(self, width=256, layers=4, heads=4, dropout=0.2):
        super().__init__()
        self.token = nn.Embedding(VOCAB + 1, width)
        self.position = nn.Embedding(CONTEXT, width)
        self.mood = nn.Embedding(5, width)       # added at every step, so it is never forgotten
        self.drop = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(width, heads, 4 * width, dropout, "gelu",
                                           batch_first=True, norm_first=True)
        self.layers = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, VOCAB))

    def forward(self, tokens, mood):
        n = tokens.shape[1]
        h = self.token(tokens) + self.position(torch.arange(n, device=tokens.device))
        h = self.drop(h + self.mood(mood)[:, None])
        # The mask stops each step from looking at future notes.
        mask = nn.Transformer.generate_square_subsequent_mask(n, device=tokens.device)
        return self.out(self.layers(h, mask=mask, is_causal=True))
