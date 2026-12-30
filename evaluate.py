"""Measure accuracy on Labeled Faces in the Wild.

python evaluate.py        2,200 pairs: same person or not? (about 25 minutes)
python evaluate.py names  127 people, 4 photos each: who is this? (about a minute)
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as parquet

from faces.dataset import Dataset
from faces.detect import decode
from faces.engine import Engine
from make_samples import LFW, download

ROOT = Path(__file__).parent


def names(photos, each=4):
    """Name each photo using all the others, as the app does with saved people."""
    engine, dataset, people = Engine(people=object()), Dataset(), {}
    for path in sorted(photos):
        people.setdefault(path.rsplit("_", 1)[0], []).append(path)
    for person, paths in people.items():
        for path in paths[:each] if len(paths) >= each else ():
            dataset.add(path, person, False, engine.read(photos[path]))
    review = dataset.review()
    scores = review["scores"]
    return {"people": len({p["name"] for p in review["photos"]}), "photos": len(review["photos"]),
            "set_aside": [p["file"] for p in review["photos"] if p["state"] != "good"],
            "tested": scores["tested"], "strangers_tested": scores["strangers"],
            "at": [c for c in scores["curve"] if round(c["threshold"] * 100) % 5 == 0]}


def main():
    if not LFW.exists():
        download()
    rows = parquet.read_table(LFW).to_pylist()
    photos = {row[k]["path"]: row[k]["bytes"] for row in rows for k in ("img_0", "img_1")}
    saved = json.loads((ROOT / "evaluation.json").read_text()) if (ROOT / "evaluation.json").exists() else {}
    if sys.argv[1:] == ["names"]:
        saved["naming"] = names(photos)
        (ROOT / "evaluation.json").write_text(json.dumps(saved, indent=1))
        return print(json.dumps(saved["naming"], indent=1))
    engine = Engine(people=object())
    vectors = {"yunet": {}, "haar": {}}
    stats = {m: {"found": 0, "other": 0, "ms": []} for m in vectors}
    embed_ms = []
    for n, (path, data) in enumerate(photos.items(), 1):
        image = decode(data)
        cy, cx = image.shape[0] / 2, image.shape[1] / 2
        for method in vectors:
            start = time.perf_counter()
            faces = engine.detector.find(image, method)
            stats[method]["ms"].append((time.perf_counter() - start) * 1000)
            # In this dataset the named person covers the centre of the photo.
            hits = [f for f in faces if f["box"][0] < cx < f["box"][0] + f["box"][2]
                    and f["box"][1] < cy < f["box"][1] + f["box"][3]]
            stats[method]["other"] += len(faces) - len(hits)
            if hits:
                stats[method]["found"] += 1
                face = max(hits, key=lambda f: f["box"][2] * f["box"][3])
                start = time.perf_counter()
                vectors[method][path] = engine.embed(image, face)
                embed_ms.append((time.perf_counter() - start) * 1000)
        if n % 500 == 0:
            print(f"{n} of {len(photos)} photos", flush=True)

    report = {"photos": len(photos), "pairs": len(rows), "embed_ms": round(float(np.median(embed_ms)), 1),
              **({"naming": saved["naming"]} if "naming" in saved else {})}
    grid = np.arange(-0.2, 0.9, 0.005)
    fold = np.random.default_rng(0).permutation(len(rows)) % 10
    # The pair label, checked against the names in the file names.
    person = lambda photo: photo["path"].rsplit("_", 1)[0]
    same = np.array([row["pair"] == 1 for row in rows])
    assert all(s == (person(r["img_0"]) == person(r["img_1"])) for s, r in zip(same, rows))
    for method, vec in vectors.items():
        # A face that was not found counts as "different", so missed detections hurt accuracy.
        score = np.array([float(vec[r["img_0"]["path"]] @ vec[r["img_1"]["path"]])
                          if r["img_0"]["path"] in vec and r["img_1"]["path"] in vec else -1 for r in rows])
        right = np.array([(score >= t) == same for t in grid])
        # 10-fold: choose the threshold on nine parts, score on the tenth.
        folds, picks = [], []
        for k in range(10):
            accuracy = right[:, fold != k].mean(axis=1)
            best = np.flatnonzero(accuracy == accuracy.max())
            pick = best[len(best) // 2]
            picks.append(round(float(grid[pick]), 3))
            folds.append(right[pick, fold == k].mean())
        s = stats[method]
        report[method] = {
            "detection_rate": s["found"] / len(photos), "other_detections": s["other"],
            "detect_ms": round(float(np.median(s["ms"])), 1), "accuracy_10_fold": float(np.mean(folds)),
            "thresholds_chosen": [min(picks), max(picks)],
            "at": {f"{t:.2f}": {"accuracy": float(((score >= t) == same).mean()),
                                "false_accepts": int((score[~same] >= t).sum()),
                                "false_rejects": int((score[same] < t).sum())}
                   for t in (0.2, 0.25, 0.3, 0.35, 0.4)},
            "pairs_of_each_kind": int(same.sum()),
            "same_mean": float(score[same & (score > -1)].mean()),
            "different_mean": float(score[~same & (score > -1)].mean()),
            "different_max": float(score[~same].max())}
    (ROOT / "evaluation.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
