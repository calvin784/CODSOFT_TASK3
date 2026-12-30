"""The saved people. Stored outside the project so that face data is not synced or shared with it.

Each person has samples: a face vector, a small aligned face picture (112 x 112) and its quality.
"""
import json
import os
import threading
import time
import uuid
from pathlib import Path

import numpy as np

from .recognise import similarity

HOME = Path(os.environ.get("LOCALAPPDATA") or Path.home() / ".local" / "share") / "face-recognition-task3"
MAX_SAMPLES = 40


def clean(name):
    name = " ".join(name.split()) if isinstance(name, str) else ""
    if not 1 <= len(name) <= 60:
        raise ValueError("Enter a name of up to 60 characters.")
    return name


class People:
    def __init__(self, path=HOME / "people.json"):
        self.path, self.lock = Path(path), threading.RLock()
        self.items = json.loads(self.path.read_text("utf-8")) if self.path.exists() else []
        for item in self.items:
            if "vectors" in item:  # saved by the first version, which kept vectors only
                item["samples"] = [{"vector": v, "thumb": None, "quality": None, "added": None} for v in item.pop("vectors")]
            for sample in item["samples"]:
                sample["vector"] = np.array(sample["vector"], np.float32)

    def _save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        data = [{**i, "samples": [{**s, "vector": [round(float(n), 6) for n in s["vector"]]} for s in i["samples"]]}
                for i in self.items]
        new = self.path.with_suffix(".tmp")
        new.write_text(json.dumps(data), "utf-8")
        new.replace(self.path)

    def _find(self, person_id):
        item = next((i for i in self.items if i["id"] == person_id), None)
        if item is None:
            raise ValueError("That person is not saved.")
        return item

    @staticmethod
    def _summary(item):
        samples = item["samples"]
        vectors = np.array([s["vector"] for s in samples])
        pairs = (vectors @ vectors.T)[np.triu_indices(len(vectors), 1)]
        best = max(samples, key=lambda s: (s["thumb"] is not None, (s["quality"] or {}).get("score", 0)))
        return {"id": item["id"], "name": item["name"], "photos": len(samples), "thumb": best["thumb"],
                "consistency": round(float(np.mean(pairs)), 3) if len(pairs) else None, "added": item.get("added")}

    def list(self):
        with self.lock:
            return [self._summary(i) for i in sorted(self.items, key=lambda i: i["name"].casefold())]

    def get(self, person_id):
        with self.lock:
            item = self._find(person_id)
            centre = np.mean([s["vector"] for s in item["samples"]], axis=0)
            centre /= np.linalg.norm(centre)
            return {**self._summary(item), "samples": [
                {"thumb": s["thumb"], "quality": s["quality"], "added": s["added"],
                 "fit": round(similarity(s["vector"], centre), 3)} for s in item["samples"]]}

    def add(self, name, vector, thumb=None, quality=None):
        """Add a face to a person, creating them if needed. Returns (name, whether it was new)."""
        with self.lock:
            counts = self.add_many({name: [{"vector": vector, "thumb": thumb, "quality": quality}]})
            name = self._named(clean(name))["name"]
            if counts["full"]:
                raise ValueError(f"{name} already has {MAX_SAMPLES} photos. Remove some first.")
            return name, counts["photos"] == 1

    def _named(self, name):
        return next((i for i in self.items if i["name"].casefold() == name.casefold()), None)

    def add_many(self, groups, batch=None):
        """Add {name: [faces]} and save once. `batch` marks them so that undo() can take them back."""
        counts = {"people": 0, "photos": 0, "already": 0, "full": 0}
        groups = {clean(name): faces for name, faces in groups.items() if faces}
        with self.lock:
            for name, faces in groups.items():
                item = self._named(name)
                if item is None:
                    item = {"id": uuid.uuid4().hex, "name": name, "samples": [], "added": time.time()}
                    self.items.append(item)
                    counts["people"] += 1
                for face in faces:
                    vector = np.asarray(face["vector"], np.float32)
                    if any(similarity(s["vector"], vector) > 0.9999 for s in item["samples"]):  # the same photo again
                        counts["already"] += 1
                    elif len(item["samples"]) >= MAX_SAMPLES:
                        counts["full"] += 1
                    else:
                        item["samples"].append({"vector": vector, "thumb": face["thumb"], "quality": face["quality"],
                                                "added": time.time(), **({"batch": batch} if batch else {})})
                        counts["photos"] += 1
            if counts["photos"]:
                self._save()
        return counts

    def undo(self, batch):
        """Take back everything one add_many() saved. Returns how many photos were removed."""
        with self.lock:
            removed = 0
            for item in list(self.items):
                kept = [s for s in item["samples"] if not batch or s.get("batch") != batch]
                removed += len(item["samples"]) - len(kept)
                item["samples"] = kept
                if not kept:
                    self.items.remove(item)
            if not removed:
                raise ValueError("There is nothing left to undo.")
            self._save()
            return removed

    def rename(self, person_id, name):
        name = clean(name)
        with self.lock:
            item = self._find(person_id)
            other = next((i for i in self.items if i is not item and i["name"].casefold() == name.casefold()), None)
            if other:  # renaming to an existing name merges the two
                other["samples"] += item["samples"][:MAX_SAMPLES - len(other["samples"])]
                self.items.remove(item)
            else:
                item["name"] = name
            self._save()

    def remove(self, person_id):
        with self.lock:
            self.items.remove(self._find(person_id))
            self._save()

    def remove_sample(self, person_id, index):
        with self.lock:
            item = self._find(person_id)
            if type(index) is not int or not 0 <= index < len(item["samples"]):
                raise ValueError("That photo is not saved.")
            del item["samples"][index]
            if not item["samples"]:
                self.items.remove(item)
            self._save()

    def ranked(self, vector, count=3):
        """Saved people, most similar first: [(name, best similarity, id)]."""
        with self.lock:
            scored = [(float((np.array([s["vector"] for s in i["samples"]]) @ vector).max()), i["name"], i["id"])
                      for i in self.items]
        return [(name, score, pid) for score, name, pid in sorted(scored, reverse=True)[:count]]

    def closest(self, vector):
        best = self.ranked(vector, 1)
        return (best[0][0], best[0][1]) if best else (None, None)

    def vectors(self):
        """Every saved vector with its person's name, for the face map."""
        with self.lock:
            return [(i["name"], s["vector"]) for i in self.items for s in i["samples"]]
