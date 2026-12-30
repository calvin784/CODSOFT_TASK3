"""Learning many people at once from a labelled data set.

Real data sets have wrong labels, and photos with bystanders. So the photos of one person are first
compared with each other: the face they share is the person, and photos that disagree are set aside
for someone to look at. The same comparison then measures how well recognition works on this data.
"""
import re
import threading
from pathlib import PurePosixPath

import numpy as np

from .recognise import SAME

IMAGES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".pgm", ".ppm", ".tif", ".tiff"}
TEST = {"test", "testing", "val", "valid", "validation"}
NOT_A_NAME = {"test", "testing", "train", "training", "validation", "image", "images", "img", "photo", "photos", "pic",
              "pics", "picture", "pictures", "face", "faces", "data", "dataset", "sample", "samples", "unlabelled",
              "unlabeled", "unknown", "unsorted", "mixed", "misc", "group", "groups", "dsc", "dscn", "pxl", "vid",
              "screenshot", "scan", "untitled", "download", "whatsapp image", "camera", "new folder"}
THRESHOLDS = [n / 100 for n in range(10, 71)]
SAME_PERSON = 0.5  # two folders whose average faces are this alike are probably one person
AUTO, OUT = "auto", "out"


# Reading names from paths ------------------------------------------------------------------------
def tidy(text):
    """'Tom_Hanks' -> 'Tom Hanks'. None if it is a general word such as 'images' rather than a name."""
    text = re.sub(r"[_\s]+", " ", text).strip(" -.")
    text = re.sub(r"^pins ", "", text)  # a well-known Kaggle face data set names its folders this way
    return text[:60].strip() if text and text.casefold() not in NOT_A_NAME else None


def name_from_file(stem):
    """'Tom_Hanks_0001' -> 'Tom Hanks', 'IMG_2041' -> None."""
    text = re.sub(r"[\s_\-.]*\(?\d+\)?$", "", stem)
    return tidy(text) if sum(ch.isalpha() for ch in text) >= 2 else None


def plan(paths, by=AUTO, limit=20):
    """Decide who each photo shows, from its folder (Tom Hanks/1.jpg) or its file name (Tom_Hanks_1.jpg).

    At most `limit` photos of a person are used, spread evenly through the folder for variety.
    Photos under a test or validation folder are only used to measure accuracy.
    """
    if not isinstance(paths, list) or not 1 <= len(paths) <= 100_000 or not all(isinstance(p, str) for p in paths):
        raise ValueError("Choose a folder of photos.")
    if by not in (AUTO, "folder", "file") or type(limit) is not int or not 1 <= limit <= 40:
        raise ValueError("Bad request.")
    photos = []
    for index, text in enumerate(paths):
        path = PurePosixPath(text.replace("\\", "/"))
        if path.suffix.lower() in IMAGES and not path.name.startswith(".") and "__MACOSX" not in path.parts:
            photos.append((index, path))
    if not photos:
        raise ValueError("There are no photos in there.")

    holders = {parent for _, path in photos for parent in path.parent.parents}  # folders of folders
    in_folder = [None if path.parent in holders or not path.parent.name else tidy(path.parent.name) for _, path in photos]
    loose = [path.parent.name.casefold() in ("unlabelled", "unlabeled", "unknown", "unsorted") for _, path in photos]
    in_name = [None if skip else name_from_file(path.stem) for (_, path), skip in zip(photos, loose)]
    if by == AUTO:
        folders, files = ({n.casefold() for n in names if n} for names in (in_folder, in_name))
        by = "folder" if len(folders) > 1 or len(files) < 2 else "file"
    names = in_folder if by == "folder" else in_name

    spelling, result = {}, []
    for (index, path), name in zip(photos, names):
        name = spelling.setdefault(name.casefold(), name) if name else None
        test = any(part.casefold() in TEST for part in path.parts[:-2] if path.parts[:-2])
        result.append({"index": index, "name": name, "test": bool(name and test), "use": False})
    if all(p["test"] for p in result if p["name"]):  # only the test half was chosen: learn from it
        for photo in result:
            photo["test"] = False

    groups = {}
    for photo in result:
        if photo["name"]:
            groups.setdefault((photo["name"], photo["test"]), []).append(photo)
    for group in groups.values():
        for n in {round(n) for n in np.linspace(0, len(group) - 1, min(limit, len(group)))}:
            group[n]["use"] = True
    people = [{"name": name, "photos": sum(p["name"] == name for p in result)} for name in spelling.values()]
    return {"by": by, "photos": result, "people": sorted(people, key=lambda p: p["name"].casefold()),
            "unlabelled": sum(not p["name"] for p in result), "ignored": len(paths) - len(photos)}


# Checking the labels -----------------------------------------------------------------------------
def unit(vector):
    return vector / max(float(np.linalg.norm(vector)), 1e-9)


class Dataset:
    MOST, MOST_EACH = 3000, 100

    def __init__(self):
        self.photos, self.lock = [], threading.RLock()

    def add(self, file, name, test, faces):
        """`faces` come largest first, each with a vector, thumb and quality. Returns the photo's number."""
        if not isinstance(name, str) or not tidy(name) or not isinstance(file, str) or len(file) > 1000:
            raise ValueError("Bad request.")
        with self.lock:
            if len(self.photos) >= self.MOST:
                raise ValueError(f"A data set can have up to {self.MOST:,} photos at a time.")
            if sum(p["name"] == name for p in self.photos) >= self.MOST_EACH:
                raise ValueError(f"{name} already has {self.MOST_EACH} photos in this data set.")
            self.photos.append({"file": file, "name": name, "test": test is True, "faces": faces, "choice": AUTO})
            return len(self.photos) - 1

    def choose(self, number, choice, name=None):
        """A person's decision about a photo: a face number, 'out' to leave it out, or 'auto'.
        `name` moves the photo to someone else, to correct a wrong label."""
        with self.lock:
            if type(number) is not int or not 0 <= number < len(self.photos):
                raise ValueError("That photo is not in the data set.")
            count = len(self.photos[number]["faces"])
            if choice not in (AUTO, OUT) and not (type(choice) is int and 0 <= choice < count):
                raise ValueError("That face is not in the photo.")
            if name is not None:
                name = tidy(name) if isinstance(name, str) else None
                if not name:
                    raise ValueError("Enter a name.")
                self.photos[number]["name"] = self._spelling(name)
            self.photos[number]["choice"] = choice

    def rename(self, old, new):
        """Rename a person. Using another person's name joins the two."""
        new = tidy(new) if isinstance(new, str) else None
        if not new:
            raise ValueError("Enter a name.")
        with self.lock:
            new = self._spelling(new, other_than=old)
            for photo in self.photos:
                if photo["name"] == old:
                    photo["name"] = new

    def _spelling(self, name, other_than=None):
        """The name as already written in this data set, so that 'tom hanks' joins 'Tom Hanks'."""
        return next((p["name"] for p in self.photos if p["name"].casefold() == name.casefold() and p["name"] != other_than), name)

    @staticmethod
    def _person(photos):
        """Find the face these photos share. Returns (average face, whether most of the photos agree)."""
        picked = [p["faces"][p["choice"]]["vector"] for p in photos if type(p["choice"]) is int]
        if picked:  # someone pointed at this person, so trust that
            return unit(np.mean(picked, axis=0)), True
        voters = [p for p in photos if p["faces"] and p["choice"] != OUT]
        if not voters or (len(voters) == 1 and len(voters[0]["faces"]) > 1):
            return None, False
        vectors = np.array([f["vector"] for p in voters for f in p["faces"]])
        owner = np.array([n for n, p in enumerate(voters) for _ in p["faces"]])
        alike = vectors @ vectors.T
        # For every face, how well its best match in each other photo agrees with it.
        best = np.stack([alike[:, owner == n].max(axis=1) for n in range(len(voters))], axis=1)
        best[np.arange(len(owner)), owner] = 0
        support = (best >= SAME).sum(axis=1)
        anchor = max(range(len(owner)), key=lambda n: (support[n], best[n].sum()))
        votes = [n for n in range(len(voters)) if n == owner[anchor] or best[anchor, n] >= SAME]
        faces = [vectors[owner == n][np.argmax(alike[anchor][owner == n])] for n in votes]
        return unit(np.mean(faces, axis=0)), len(votes) * 2 > len(voters)

    def review(self, people=None):
        """Every photo with its verdict, people who may be the same, and how well recognition works."""
        with self.lock:
            groups = {}
            for number, photo in enumerate(self.photos):
                groups.setdefault(photo["name"], []).append((number, photo))
            rows, centres = [None] * len(self.photos), {}
            for name, numbered in groups.items():
                centre, agree = self._person([p for _, p in numbered if not p["test"]])
                if centre is not None and agree:
                    centres[name] = centre
                for number, photo in numbered:
                    rows[number] = self._judge(photo, centre, agree)

            twins = self._twins(centres)
            pairs = {frozenset(t["names"]) for t in twins}
            scores = self._scores(rows)
            for row in rows:  # a photo closer to someone else's photos than to this person's
                rival = row["rival"]
                if row["state"] == "good" and row["choice"] == AUTO and rival and row["other"] >= SAME \
                        and row["other"] > (row["own"] or 0) and frozenset((row["name"], rival)) not in pairs:
                    row.update(state="check", why=f"Looks more like {rival}")
            saved = []
            for name, centre in centres.items():
                close = people.ranked(centre, 1) if people else []
                if close and close[0][1] >= SAME_PERSON and close[0][0].casefold() != name.casefold():
                    saved.append({"name": name, "saved": close[0][0]})
            return {"photos": rows, "twins": twins, "saved": saved, "scores": scores, "same": SAME}

    @staticmethod
    def _judge(photo, centre, agree):
        """Which face in this photo is the person, and can it be trusted?"""
        faces, choice, row = photo["faces"], photo["choice"], {k: photo[k] for k in ("file", "name", "test", "choice")}
        fits = [float(f["vector"] @ centre) for f in faces] if centre is not None else []
        if not faces:
            face, state, why = None, "none", "No clear face found"
        elif photo["test"]:  # a test photo must not be helped by its label: take the largest face
            face, state, why = choice if type(choice) is int else 0, "out" if choice == OUT else "good", None
        elif type(choice) is int:
            face, state, why = choice, "good", "Chosen by you"
        elif not fits:
            face, state, why = None, "check", f"{len(faces)} faces, and no other photo to tell who is {photo['name']}"
        else:
            face, state, why = int(np.argmax(fits)), "good", None
            if not agree:
                state, why = "check", f"The photos of {photo['name']} do not agree with each other"
            elif fits[face] < SAME:
                state, why = "check", f"Does not look like the other photos of {photo['name']}"
        if choice == OUT:
            state, why = "out", "Left out by you"
        return {**row, "face": face, "state": state, "why": why, "own": None, "other": None, "rival": None, "tested": False,
                "fit": round(fits[face], 3) if fits and face is not None else None,
                "quality": faces[face]["quality"]["score"] if face is not None else None}

    @staticmethod
    def _twins(centres):
        names = list(centres)
        if len(names) < 2:
            return []
        alike = np.array(list(centres.values())) @ np.array(list(centres.values())).T
        return [{"names": [names[a], names[b]], "score": round(float(alike[a, b]), 3)}
                for a, b in zip(*np.triu_indices(len(names), 1)) if alike[a, b] >= SAME_PERSON]

    def _scores(self, rows):
        """Name every photo using only the other photos, as if seeing it for the first time.

        If the data set has a test folder, only those photos are named. Photos waiting for a decision
        are included, so an unsettled label counts against the result. Also asks: if this person had
        never been saved, would they be taken for somebody else?
        """
        def vector(n):
            return self.photos[n]["faces"][rows[n]["face"]]["vector"]
        known = [n for n, r in enumerate(rows) if r["state"] == "good" and not r["test"]]
        split = any(r["test"] for r in rows)
        asked = [n for n, r in enumerate(rows) if r["face"] is not None and r["state"] != "out"]
        if known and asked:
            alike = np.array([vector(n) for n in asked]) @ np.array([vector(n) for n in known]).T
            names = np.array([rows[n]["name"] for n in known])
            numbers = np.array(known)
            for line, n in zip(alike, asked):
                same = (names == rows[n]["name"]) & (numbers != n)
                other = names != rows[n]["name"]
                if same.any():
                    rows[n]["own"] = round(float(line[same].max()), 4)
                if other.any():
                    best = int(np.argmax(np.where(other, line, -2)))
                    rows[n].update(other=round(float(line[best]), 4), rival=str(names[best]))
                rows[n]["tested"] = rows[n]["test"] == split
        tested = [r for r in rows if r["tested"] and r["own"] is not None]
        strangers = [r for r in rows if r["tested"] and r["other"] is not None]
        curve = []
        for t in THRESHOLDS:
            results = [outcome(r, t) for r in tested]
            curve.append({"threshold": t, "right": results.count("right"), "wrong": results.count("wrong"),
                          "unknown": results.count("unknown"), "strangers": sum(r["other"] >= t for r in strangers)})
        return {"tested": len(tested), "strangers": len(strangers), "split": split, "curve": curve}

    def samples(self, skip=()):
        """The faces worth saving, best first: {name: [{vector, thumb, quality}]}."""
        with self.lock:
            chosen = {}
            for photo, row in zip(self.photos, self.review()["photos"]):
                if row["state"] == "good" and not row["test"] and row["name"] not in skip:
                    chosen.setdefault(row["name"], []).append((row["fit"] or 0, photo["faces"][row["face"]]))
            return {name: [face for _, face in sorted(found, key=lambda f: -f[0])] for name, found in chosen.items()}


def outcome(row, threshold):
    """What the app would say about a photo: the right name, a wrong name, or unknown."""
    own, other = row["own"], row["other"] if row["other"] is not None else -1
    return "unknown" if max(own, other) < threshold else "right" if own >= other else "wrong"
