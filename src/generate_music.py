"""generate(arousal, valence, seed, seconds): a new piano clip for one of four moods."""
from functools import lru_cache

import torch

from midi_data import MOODS, OFFSETS, REPO_DIR, SIZES, STEPS_PER_SECOND, tokens_to_notes
from music_transformer import CONTEXT, NO_MOOD, START, MusicTransformer
from synth import SR, render

CHECKPOINT = REPO_DIR / "checkpoints" / "music.pt"
TEMPERATURE, TOP_P, GUIDANCE = 0.95, 0.92, 1.5     # guidance above 1 pushes the mood harder


@lru_cache(maxsize=1)
def load_generator(device="cpu"):
    if not CHECKPOINT.exists():
        raise FileNotFoundError(f"Generator checkpoint not found: {CHECKPOINT}")
    model = MusicTransformer().to(device)
    model.load_state_dict(torch.load(CHECKPOINT, map_location=device)["model"])
    return model.eval()


def quadrant(arousal, valence):
    """The sliders choose one of four moods, because EMOPIA only labels the quadrant."""
    if arousal > 0:
        return "happy" if valence > 0 else "tense"
    return "calm" if valence > 0 else "sad"


@torch.no_grad()
def generate_notes(mood, seed, seconds, device="cpu"):
    model = load_generator(device)
    rng = torch.Generator().manual_seed(seed)
    moods = torch.tensor([MOODS.index(mood), NO_MOOD], device=device)
    tokens, steps = [], 0
    while steps < seconds * STEPS_PER_SECOND and len(tokens) < 4 * 600:
        for group in range(4):                         # wait, key, hold, strength
            recent = tokens[-(len(tokens) % 4 + CONTEXT - 4):]
            x = torch.tensor([[START] + recent] * 2, device=device)
            with_mood, without = model(x, moods)[:, -1].float().cpu()
            logits = without + GUIDANCE * (with_mood - without)
            low = int(OFFSETS[group])
            logits = logits[low:low + SIZES[group]] / TEMPERATURE
            p, order = logits.softmax(0).sort(descending=True)
            p[p.cumsum(0) - p > TOP_P] = 0              # drop the unlikely tail
            choice = int(order[torch.multinomial(p, 1, generator=rng)])
            if group == 0:
                choice = 0 if not tokens else choice
                steps += choice
            tokens.append(low + choice)
    return [n for n in tokens_to_notes(tokens) if n[0] < seconds]


def generate(arousal, valence, seed, seconds=10):
    """Return (audio, sample_rate, notes). The same inputs give the same clip."""
    notes = generate_notes(quadrant(arousal, valence), seed, seconds)
    return render(notes, seconds), SR, notes
