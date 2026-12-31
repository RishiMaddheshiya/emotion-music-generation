"""Hugging Face shards -> cached segments -> song-level splits -> checks.

Test run:  python src/preprocess.py --limit 20
Full run:  python src/preprocess.py
Run the same command again after a disconnect: finished shards are reused.
"""
import argparse
import json
import tempfile
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import yaml
from huggingface_hub import hf_hub_download

from features import cut_segments, fit_norm, load_labelled_part, log_mel, normalise

REPO_DIR = Path(__file__).resolve().parent.parent
N_SHARDS = 100


def load_config():
    return yaml.safe_load((REPO_DIR / "config.yaml").read_text())


def build_shard(shard, out_path, cfg, max_songs):
    """Download one shard, save its segments, then delete the raw audio."""
    mels, labels, ids = [], [], []
    with tempfile.TemporaryDirectory() as tmp:
        path = hf_hub_download(cfg["dataset"], f"data/train-{shard:05d}-of-00100.parquet",
                               repo_type="dataset", local_dir=tmp)
        songs = 0
        for batch in pq.ParquetFile(path).iter_batches(batch_size=1):
            row = batch.to_pylist()[0]
            if row["song_id"] > cfg["max_song_id"] or songs == max_songs:
                continue
            audio = load_labelled_part(row["audio"]["bytes"], cfg)
            m, y = cut_segments(log_mel(audio, cfg), np.array(row["arousal_annotations"]),
                                np.array(row["valence_annotations"]), cfg)
            if len(m) == 0:
                print(f"  SKIPPED song {row['song_id']}: too short")
                continue
            mels.append(m)
            labels.append(y)
            ids += [row["song_id"]] * len(m)
            songs += 1
    shape = (0, cfg["n_mels"], cfg["segment_frames"])
    # Write under a temporary name first, so a disconnect cannot leave half a file.
    tmp_path = out_path.with_name("tmp_" + out_path.name)
    np.savez(tmp_path, mels=np.concatenate(mels) if mels else np.empty(shape, np.float16),
             labels=np.concatenate(labels) if labels else np.empty((0, 2), np.float32),
             ids=np.array(ids, dtype=int), settings=json.dumps(cfg))
    tmp_path.replace(out_path)


def load_segments(cache_dir, cfg, limit=None):
    """Return mels, labels and song ids of every segment, building missing shards."""
    parts, n_songs = [], 0
    for shard in range(N_SHARDS):
        if limit and n_songs >= limit:
            break
        path = cache_dir / f"shard_{shard:03d}.npz"
        if path.exists():
            with np.load(path) as z:
                if str(z["settings"]) != json.dumps(cfg):
                    raise SystemExit(f"{path} was made with other settings. Delete {cache_dir}.")
        else:
            t0 = time.time()
            build_shard(shard, path, cfg, limit - n_songs if limit else None)
            print(f"built {path.name} in {time.time() - t0:.0f} s", flush=True)
        with np.load(path) as z:
            parts.append((z["mels"], z["labels"], z["ids"]))
        n_songs += len(np.unique(parts[-1][2]))
    return [np.concatenate(p) for p in zip(*parts)]


def split_songs(song_ids, cfg):
    """Shuffle SONGS, not segments, so no song can be in two splits."""
    ids = np.random.default_rng(cfg["seed"]).permutation(np.unique(song_ids))
    n_val = round(len(ids) * cfg["val_fraction"])
    n_test = round(len(ids) * cfg["test_fraction"])
    return {"train": ids[n_val + n_test:].tolist(),
            "val": ids[:n_val].tolist(),
            "test": ids[n_val:n_val + n_test].tolist()}


def run_checks(mels, labels, ids, splits, norm, cfg):
    def check(name, ok):
        print("PASS" if ok else "FAIL", "-", name)
        failed.append(name) if not ok else None

    failed = []
    print("\n===== CHECKS =====")
    check("shapes", mels.shape[1:] == (cfg["n_mels"], cfg["segment_frames"])
          and labels.shape == (len(mels), 2) and len(ids) == len(mels))
    check("no missing values", all(np.isfinite(m).all() for m in mels) and np.isfinite(labels).all())
    check("labels inside [-1, 1]", np.abs(labels).max() <= 1)
    s = {name: set(songs) for name, songs in splits.items()}
    check("no song in two splits", not (s["train"] & s["val"] or s["train"] & s["test"]
                                        or s["val"] & s["test"]))
    check("every song is in a split", s["train"] | s["val"] | s["test"] == set(ids.tolist()))
    silent = [int(i) for i, m in zip(ids, mels) if m.max() <= -79]
    check("no silent segments", not silent)
    if silent:
        print("  silent segments in songs:", sorted(set(silent)))
    for name, songs in splits.items():
        rows = np.flatnonzero(np.isin(ids, songs))
        means = [normalise(mels[r].astype(np.float32), norm).mean() for r in rows]
        a, v = labels[rows].T
        print(f"{name}: {len(songs)} songs, {len(rows)} segments, normalised mean {np.mean(means):.3f}")
        print(f"   arousal {a.min():.2f} to {a.max():.2f}, avg {a.mean():.2f}")
        print(f"   valence {v.min():.2f} to {v.max():.2f}, avg {v.mean():.2f}")
        if name == "train":
            check("train normalised mean is 0", abs(np.mean(means)) < 0.01)
    counts = np.unique(np.unique(ids, return_counts=True)[1], return_counts=True)
    print("segments per song:", dict(zip(counts[0].tolist(), counts[1].tolist())))
    print("norm:", {k: round(x, 2) for k, x in norm.items()})
    print("RESULT:", "ALL PASSED" if not failed else f"FAILED {failed}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="use only this many songs")
    args = parser.parse_args()
    cfg = load_config()
    cache_dir = REPO_DIR / "cache" / (f"test_{args.limit}" if args.limit else "full")
    cache_dir.mkdir(parents=True, exist_ok=True)

    mels, labels, ids = load_segments(cache_dir, cfg, args.limit)
    splits = split_songs(ids, cfg)
    norm = fit_norm(mels[np.isin(ids, splits["train"])])
    (cache_dir / "splits.json").write_text(json.dumps(splits))
    (cache_dir / "norm.json").write_text(json.dumps(norm))
    run_checks(mels, labels, ids, splits, norm, cfg)
