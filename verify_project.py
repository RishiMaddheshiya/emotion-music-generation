"""Final acceptance check. Prints a table of requirement, evidence and PASS/FAIL.

Run where the data cache is (Colab):  python verify_project.py
Without the cache, the two data checks are reported as NOT RUN, never as PASS.
"""
import csv
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from generate_music import generate
from predict import predict_emotion

TARGETS = {"happy": (0.6, 0.6), "tense": (0.6, -0.6), "calm": (-0.6, 0.6), "sad": (-0.6, -0.6)}
rows = []


def record(number, requirement, status, evidence):
    status = status if isinstance(status, str) else ("PASS" if status else "FAIL")
    rows.append((number, requirement, evidence, status))
    print(f"{number:>3} {status:8s} {requirement}: {evidence}", flush=True)


def check(number, requirement, needed, function):
    """Run one check. A missing input is NOT RUN; any error is a FAIL."""
    absent = [str(p.relative_to(ROOT)) for p in needed if not p.exists()]
    if absent:
        return record(number, requirement, "NOT RUN", "missing " + ", ".join(absent))
    try:
        record(number, requirement, *function())
    except Exception as e:
        record(number, requirement, False, f"{type(e).__name__}: {e}")


cache, results = ROOT / "cache" / "full", ROOT / "results"


def preprocessing():
    n, songs = 0, set()
    ok = True
    for path in sorted(cache.glob("shard_*.npz")):
        with np.load(path) as z:
            m, y = z["mels"], z["labels"]
            ok &= m.shape[1:] == (128, 256) and y.shape == (len(m), 2) and bool(np.isfinite(y).all())
            ok &= len(y) == 0 or np.abs(y).max() <= 1
            n += len(m)
            songs |= set(z["ids"].tolist())
    return ok and n > 0, f"{n} spectrograms from {len(songs)} songs, each with arousal and valence"


def splits():
    s = {k: set(v) for k, v in json.loads((cache / "splits.json").read_text()).items()}
    shared = len(s["train"] & s["val"]) + len(s["train"] & s["test"]) + len(s["val"] & s["test"])
    return shared == 0, f"{shared} shared songs; " + ", ".join(f"{k} {len(v)}" for k, v in s.items())


def classifier():
    r = json.loads((results / "classifier_test.json").read_text())
    text = [f"{d} RMSE {r[d]['model']['RMSE']:.3f} vs {r[d]['baseline']['RMSE']:.3f}"
            for d in ("arousal", "valence")]
    return all(r[d]["model"]["RMSE"] < r[d]["baseline"]["RMSE"] for d in ("arousal", "valence")), "; ".join(text)


def lengths():
    out = []
    with tempfile.TemporaryDirectory() as tmp:
        for seconds in (5, 10, 15):
            audio, sr, _ = generate(0.6, 0.6, 1, seconds)
            sf.write(Path(tmp) / "x.wav", audio, sr)
            p = predict_emotion(Path(tmp) / "x.wav")
            out.append(np.isfinite([p["arousal"], p["valence"]]).all())
    return all(out), "returned arousal, valence and mood for 5, 10 and 15 s clips"


def wav_files():
    files = sorted((results / "music_clips").glob("*.wav")) + sorted((ROOT / "samples").glob("*.wav"))
    bad = []
    for path in files:
        x, sr = sf.read(path)
        if not (5 <= len(x) / sr <= 15 and np.sqrt(np.mean(x ** 2)) > 0.005
                and np.abs(x).max() < 0.99 and np.isfinite(x).all()):
            bad.append(path.name)
    return bool(files) and not bad, f"{len(files) - len(bad)}/{len(files)} files valid" + (f", bad: {bad[:5]}" if bad else "")


def seeds():
    ok = True
    for a, v in TARGETS.values():
        one, again, other = [generate(a, v, s, 5)[0] for s in (1, 1, 2)]
        ok &= np.array_equal(one, again) and not np.array_equal(one, other)
    return ok, "4 moods: same seed gives the same clip, another seed gives a different one"


def scores():
    with open(results / "music_clips" / "scores.csv") as f:
        return list(csv.DictReader(f))


def right(column):
    r = scores()
    n = sum(x[column] == x["target"] for x in r)
    return n / len(r) > 0.25, f"{n}/{len(r)} right ({100 * n / len(r):.0f}%), chance is 25%"


def arousal_order():
    r = scores()
    high = np.mean([float(x["arousal"]) for x in r if x["target"] in ("happy", "tense")])
    low = np.mean([float(x["arousal"]) for x in r if x["target"] in ("calm", "sad")])
    return high > low, f"high-arousal requests {high:+.2f}, low-arousal requests {low:+.2f}"


def blind_test():
    """results/blind_test.csv has the columns listener, clip, answer."""
    key = json.loads((results / "answer_key_music.json").read_text())
    with open(results / "blind_test.csv") as f:
        r = list(csv.DictReader(f))
    n = sum(key[x["clip"]].split("_")[0] == x["answer"].strip().lower() for x in r)
    people = len({x["listener"] for x in r})
    return n / len(r) > 0.25, f"{n}/{len(r)} right from {people} listener(s), chance is 25%"


clips = results / "music_clips" / "scores.csv"
check("1", "Audio becomes labelled spectrograms", [cache / "splits.json"], preprocessing)
check("2", "No song in two splits", [cache / "splits.json"], splits)
check("3", "Classifier beats the mean baseline", [results / "classifier_test.json"], classifier)
check("4", "predict_emotion on 5, 10, 15 s", [], lengths)
check("5", "Generated .wav files are valid", [clips], wav_files)
check("6", "Four moods, seeds differ", [], seeds)
check("7a", "Mood right above chance, our classifier", [clips], lambda: right("classifier"))
check("7b", "High arousal scores above low arousal", [clips], arousal_order)
check("7c", "Mood right above chance, note judge", [clips], lambda: right("note_judge"))
check("8", "Listeners recognise moods", [results / "blind_test.csv", results / "answer_key_music.json"], blind_test)
record("9", "Both Streamlit tabs work", "MANUAL", "check on the PC")
record("10", "GitHub repo with samples and video link", "MANUAL", "check on GitHub")

table = ["| # | Requirement | Evidence | Status |", "|---|---|---|---|"]
table += [f"| {n} | {r} | {e} | {s} |" for n, r, e, s in rows]
results.mkdir(exist_ok=True)
(results / "verification.md").write_text("\n".join(table) + "\n")
print("\nsaved results/verification.md")
