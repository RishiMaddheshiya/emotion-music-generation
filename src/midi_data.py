"""EMOPIA MIDI files -> token sequences, split by song.

Every note becomes 4 tokens: how long to wait, which key, how long to hold, how hard.
Run:  python src/midi_data.py
"""
import json
from pathlib import Path

import numpy as np
import pretty_midi
from huggingface_hub import snapshot_download

REPO_DIR = Path(__file__).resolve().parent.parent
CACHE = REPO_DIR / "cache" / "emopia.json"
MOODS = ["happy", "tense", "sad", "calm"]        # quadrants Q1, Q2, Q3, Q4
STEPS_PER_SECOND, MAX_WAIT = 50, 100             # 20 ms steps, waits up to 2 s
HOLDS = np.geomspace(0.04, 4.0, 32)              # 32 note lengths in seconds
SIZES = [MAX_WAIT + 1, 88, len(HOLDS), 16]       # wait, key, hold, strength
OFFSETS = np.cumsum([0] + SIZES[:-1])            # where each token group starts
VOCAB = sum(SIZES)


def read_notes(path):
    """Return sorted (start, pitch, end, velocity), with the sustain pedal applied."""
    notes = []
    for inst in pretty_midi.PrettyMIDI(str(path)).instruments:
        pedal, down = [], None
        for cc in sorted((c for c in inst.control_changes if c.number == 64), key=lambda c: c.time):
            if cc.value >= 64 and down is None:
                down = cc.time
            elif cc.value < 64 and down is not None:
                pedal.append((down, cc.time))
                down = None
        for n in inst.notes:
            end = next((off for on, off in pedal if on <= n.end < off), n.end)
            if 21 <= n.pitch <= 108:
                notes.append((n.start, n.pitch, end, n.velocity))
    return sorted(notes)


def notes_to_tokens(notes):
    tokens, previous = [], None
    for start, pitch, end, velocity in notes:
        step = round(start * STEPS_PER_SECOND)
        wait = 0 if previous is None else min(step - previous, MAX_WAIT)
        hold = int(np.abs(np.log(HOLDS) - np.log(max(end - start, 0.04))).argmin())
        tokens += [wait, OFFSETS[1] + pitch - 21, OFFSETS[2] + hold, OFFSETS[3] + velocity // 8]
        previous = step
    return [int(t) for t in tokens]


def tokens_to_notes(tokens):
    notes, step = [], 0
    for wait, key, hold, strength in np.array(tokens).reshape(-1, 4) - OFFSETS:
        step += wait
        start = step / STEPS_PER_SECOND
        notes.append((start, int(key) + 21, start + HOLDS[hold], int(strength) * 8 + 4))
    return notes


def load_clips(seed=42):
    """Return {"train": [...], "val": [...]}; each clip has name, mood and tokens."""
    if CACHE.exists():
        return json.loads(CACHE.read_text())
    folder = Path(snapshot_download("30yu/emopia", repo_type="dataset",
                                    allow_patterns="midis/*.mid"))
    clips, skipped = [], 0
    for path in sorted(folder.glob("midis/*.mid")):
        try:
            tokens = notes_to_tokens(read_notes(path))
        except Exception as e:
            print("SKIPPED", path.name, type(e).__name__, e)
            tokens = []
        if len(tokens) < 4 * 20:      # fewer than 20 notes teaches nothing
            skipped += 1
            continue
        song = path.stem[3:].rsplit("_", 1)[0]
        clips.append({"name": path.stem, "song": song, "mood": int(path.stem[1]) - 1,
                      "tokens": tokens})
    songs = np.random.default_rng(seed).permutation(sorted({c["song"] for c in clips}))
    val = set(songs[:round(len(songs) * 0.1)])
    data = {"train": [c for c in clips if c["song"] not in val],
            "val": [c for c in clips if c["song"] in val], "skipped": skipped}
    CACHE.parent.mkdir(exist_ok=True)
    CACHE.write_text(json.dumps(data))
    return data


if __name__ == "__main__":
    data = load_clips()
    songs = {k: {c["song"] for c in data[k]} for k in ("train", "val")}
    print("skipped files:", data["skipped"])
    for k in ("train", "val"):
        print(f"{k}: {len(data[k])} clips, {len(songs[k])} songs, moods",
              {m: sum(c["mood"] == i for c in data[k]) for i, m in enumerate(MOODS)})
    print("songs shared between splits:", len(songs["train"] & songs["val"]))
    every = data["train"] + data["val"]
    print("notes per clip: median", int(np.median([len(c["tokens"]) // 4 for c in every])))
    print("largest token:", max(max(c["tokens"]) for c in every), "of", VOCAB)
    for i, m in enumerate(MOODS):
        t = [np.array(c["tokens"]).reshape(-1, 4) - OFFSETS for c in every if c["mood"] == i]
        rate = np.median([len(x) / max(x[:, 0].sum() / STEPS_PER_SECOND, 1) for x in t])
        print(f"{m:5s}: {rate:.1f} notes per second, strength {np.mean([x[:, 3].mean() * 8 for x in t]):.0f}, "
              f"middle key {np.mean([x[:, 1].mean() + 21 for x in t]):.0f}")
