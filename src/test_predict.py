"""Try predict_emotion on 5, 10 and 15 s clips cut from TEST songs, and on bad files.

Run:  python src/test_predict.py
"""
import io
import json
import tempfile
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from huggingface_hub import hf_hub_download

from predict import mood_name, predict_emotion
from preprocess import REPO_DIR, load_config

SHARDS, START = [5, 30, 55, 80], 15   # clips start at 15 s, where the labels start
cfg = load_config()
test_songs = set(json.loads((REPO_DIR / "cache" / "full" / "splits.json").read_text())["test"])
rows = {5: [], 10: [], 15: []}

with tempfile.TemporaryDirectory() as tmp:
    clip = Path(tmp) / "clip.wav"
    for shard in SHARDS:
        path = hf_hub_download(cfg["dataset"], f"data/train-{shard:05d}-of-00100.parquet",
                               repo_type="dataset", local_dir=tmp)
        for batch in pq.ParquetFile(path).iter_batches(batch_size=1):
            song = batch.to_pylist()[0]
            if song["song_id"] not in test_songs:
                continue
            wave, sr = sf.read(io.BytesIO(song["audio"]["bytes"]), always_2d=True)
            for seconds in rows:
                sf.write(clip, wave[START * sr:(START + seconds) * sr], sr)
                p = predict_emotion(clip)
                n = seconds * cfg["label_hz"]
                a = np.mean(song["arousal_annotations"][:n])
                v = np.mean(song["valence_annotations"][:n])
                rows[seconds].append((a, v, p["arousal"], p["valence"]))
                if seconds == 10:
                    print(f"song {song['song_id']:4d}  true {a:+.2f} {v:+.2f} {mood_name(a, v):13s}"
                          f"  pred {p['arousal']:+.2f} {p['valence']:+.2f} {p['mood']}")

    print()
    for seconds, r in rows.items():
        a, v, pa, pv = np.array(r).T
        same = sum(mood_name(*t[:2]) == mood_name(*t[2:]) for t in r)
        print(f"{seconds:2d} s clips: arousal RMSE {np.sqrt(np.mean((a - pa) ** 2)):.3f}, "
              f"valence RMSE {np.sqrt(np.mean((v - pv) ** 2)):.3f}, mood right {same}/{len(r)}")

    sf.write(Path(tmp) / "short.wav", np.zeros(3 * 22050), 22050)
    sf.write(Path(tmp) / "long.wav", np.zeros(20 * 22050), 22050)
    (Path(tmp) / "fake.wav").write_text("not audio")
    for name in ["short.wav", "long.wav", "fake.wav"]:
        try:
            predict_emotion(Path(tmp) / name)
            print("FAIL -", name, "was accepted")
        except ValueError as e:
            print("PASS -", name, "rejected:", str(e)[:60])
