"""Joins detection, recognition, face analysis, tracking, grouping and the face map."""
import base64
import threading
import time
import uuid
from collections import OrderedDict

import cv2
import numpy as np

from .analysis import Attributes, pose, quality
from .detect import DETECTORS, Detector, decode
from .people import People
from .recognise import SAME, THRESHOLD, Recogniser, align, similarity


def overlap(a, b):
    """Intersection over union of two boxes: 1 is identical, 0 is apart."""
    w = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    h = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    both = max(0, w) * max(0, h)
    return both / (a[2] * a[3] + b[2] * b[3] - both) if both else 0.0


class Recent(OrderedDict):
    """A dictionary that forgets its oldest entries."""

    def __init__(self, size):
        super().__init__()
        self.size = size

    def put(self, key, value):
        self[key] = value
        self.move_to_end(key)
        while len(self) > self.size:
            self.popitem(last=False)


class Tracker:
    """Follows faces between video frames so the slow models need not run on every frame."""

    EVERY = 8
    KEEP = ("track", "seen", "id", "vector", "thumb", "quality", "attributes")

    def __init__(self):
        self.faces, self.next, self.frame = [], 1, 0

    def update(self, faces, study):
        """`study(face)` fills in the slow parts. It runs for new faces and every EVERY frames."""
        self.frame += 1
        pairs = sorted(((overlap(old["box"], new["box"]), i, j) for i, old in enumerate(self.faces)
                        for j, new in enumerate(faces)), reverse=True)
        used_old, used_new = set(), set()
        for score, i, j in pairs:
            if score >= 0.3 and i not in used_old and j not in used_new:
                used_old.add(i)
                used_new.add(j)
                faces[j].update({k: self.faces[i][k] for k in self.KEEP if k in self.faces[i]})
        for face in faces:
            if "track" not in face:
                face.update(track=self.next, seen=self.frame)
                self.next += 1
                study(face)
            elif self.frame - face["seen"] >= self.EVERY:
                face["seen"] = self.frame
                study(face)
        self.faces = [dict(f) for f in faces]


def picture(image):
    return base64.b64encode(cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 88])[1]).decode()


class Engine:
    def __init__(self, people=None):
        self.detector, self.recogniser, self.attributes = Detector(), Recogniser(), Attributes()
        self.people = People() if people is None else people
        self.lock = threading.Lock()  # YuNet keeps the image size inside it, so one at a time
        self.faces = Recent(3000)     # recent faces by id: vector, picture, quality
        self.images = Recent(6)       # recent photos by id, for drawing a face by hand

    # The parts -----------------------------------------------------------------------------------
    def embed(self, image, face):
        if face["points"] is None:
            face = {**face, "points": self.detector.landmarks(image, face["box"])}
        return self.recogniser.embed(align(image, face))

    def study(self, image, face, attributes=True, image_id=None):
        """Landmarks, pose, aligned picture, quality, vector and (optionally) expression, age, gender."""
        if face["points"] is None:
            face["points"] = self.detector.landmarks(image, face["box"])
        face["pose"] = pose(face["points"])
        aligned = align(image, face)
        face["vector"] = self.recogniser.embed(aligned)
        face["thumb"] = picture(aligned)
        face["quality"] = quality(aligned, face)
        face["attributes"] = self.attributes.predict(image, face) if attributes else None
        face["id"] = uuid.uuid4().hex[:16]
        self.faces.put(face["id"], {**{k: face[k] for k in ("vector", "thumb", "quality", "box")},
                                    "image_id": image_id, "attributes": face["attributes"]})

    def name(self, face, threshold):
        """Turn the vector into a name, keeping the three closest people as candidates."""
        vector = face.pop("vector", None)
        ranked = self.people.ranked(vector) if vector is not None else []
        face["candidates"] = [{"name": n, "score": round(s, 4)} for n, s, _ in ranked]
        face["closest"], face["score"] = (ranked[0][0], ranked[0][1]) if ranked else (None, None)
        face["name"] = face["closest"] if face["score"] is not None and face["score"] >= threshold else None
        for key in ("seen",):
            face.pop(key, None)
        return face

    # What the app asks for -----------------------------------------------------------------------
    def analyse(self, image, method="yunet", threshold=THRESHOLD, recognise=True, tracker=None, attributes=False):
        if method not in DETECTORS:
            raise ValueError("Unknown detector.")
        image_id = uuid.uuid4().hex[:16]
        with self.lock:
            start = time.perf_counter()
            faces = self.detector.find(image, method)
            detected = time.perf_counter()
            if recognise and tracker is not None:
                tracker.update(faces, lambda f: self.study(image, f, attributes, image_id))
            elif recognise:
                for face in faces:
                    self.study(image, face, attributes, image_id)
            end = time.perf_counter()
            self.images.put(image_id, image)
        for face in faces:
            face["manual"] = False
            self.name(face, threshold)
        faces.sort(key=lambda f: f["box"][0])
        return {"image_id": image_id, "faces": faces, "width": image.shape[1], "height": image.shape[0],
                "detect_ms": (detected - start) * 1000, "recognise_ms": (end - detected) * 1000}

    def manual(self, image_id, box, threshold=THRESHOLD, attributes=False):
        """A face the person marked by hand, because the detector missed it."""
        image = self.images.get(image_id)
        if image is None:
            raise ValueError("That photo is no longer open. Load it again.")
        if not (isinstance(box, list) and len(box) == 4 and all(type(n) in (int, float) for n in box)):
            raise ValueError("Invalid box.")
        x, y, w, h = box
        height, width = image.shape[:2]
        x, y = max(0.0, x), max(0.0, y)
        w, h = min(w, width - x), min(h, height - y)
        if w < 12 or h < 12:
            raise ValueError("Draw a larger box around the face.")
        face = {"box": [x, y, w, h], "points": None, "confidence": None, "manual": True}
        with self.lock:
            self.study(image, face, attributes, image_id)
        return self.name(face, threshold)

    def describe(self, face_id):
        """Expression, age range and gender of a face already found. Done on request, as it is slow."""
        entry = self.faces.get(face_id) if isinstance(face_id, str) else None
        if entry is None:
            raise ValueError("That face is no longer open.")
        if entry["attributes"] is None:
            image = self.images.get(entry["image_id"])
            if image is None:
                raise ValueError("That picture is no longer open.")
            with self.lock:
                entry["attributes"] = self.attributes.predict(image, {"box": entry["box"]})
        return entry["attributes"]

    def only_face(self, image, label="The photo"):
        """The single face in a photo, studied. Used where a mix-up would matter."""
        with self.lock:
            faces = self.detector.find(image)
            if not faces:
                raise ValueError(f"{label} has no face that could be found. Try a clearer, front-facing one.")
            if len(faces) > 1:
                raise ValueError(f"{label} has {len(faces)} faces. Use one with a single person in it.")
            if min(faces[0]["box"][2:]) < 40:
                raise ValueError(f"{label} shows the face too small. Use a closer one.")
            self.study(image, faces[0], attributes=False)
            return faces[0]

    def enrol(self, name, data):
        face = self.only_face(decode(data))
        return self.people.add(name, face["vector"], face["thumb"], face["quality"])[0]

    def enrol_faces(self, name, face_ids):
        """Save faces already seen in this session (fix a name, a hand-drawn face, a group)."""
        if not isinstance(face_ids, list) or not 1 <= len(face_ids) <= 200:
            raise ValueError("Choose at least one face.")
        found = [self.faces.get(i) for i in face_ids if isinstance(i, str)]
        if not found or None in found:
            raise ValueError("Some of those faces are no longer open. Analyse the photo again.")
        added = 0
        for face in found:
            name, new = self.people.add(name, face["vector"], face["thumb"], face["quality"])
            added += new
        return {"name": name, "added": added}

    def read(self, data, most=8):
        """The larger faces in a data set photo, largest first."""
        image = decode(data)
        with self.lock:
            faces = [f for f in self.detector.find(image) if min(f["box"][2:]) >= 40]
            faces = sorted(faces, key=lambda f: -f["box"][2] * f["box"][3])[:most]
            for face in faces:
                self.study(image, face, attributes=False)
        return [{k: f[k] for k in ("vector", "thumb", "quality")} for f in faces]

    def learn(self, dataset, skip=()):
        """Save the people of a checked data set. The batch id allows it to be undone."""
        batch = uuid.uuid4().hex[:16]
        groups = dataset.samples(skip)
        if not groups:
            raise ValueError("There is nothing to save yet.")
        return {**self.people.add_many(groups, batch), "names": sorted(groups, key=str.casefold), "batch": batch}

    def compare(self, first, second, threshold=SAME):
        """Siamese comparison: both photos go through the same network, then the outputs are compared."""
        a, b = self.only_face(decode(first), "Photo 1"), self.only_face(decode(second), "Photo 2")
        score = similarity(a["vector"], b["vector"])
        # How much each part of the face agrees: compare vectors with one region of both faces hidden.
        regions = {}
        for region, (top, bottom) in {"eyes": (30, 66), "nose": (58, 84), "mouth": (78, 106)}.items():
            # Hide it on one face at a time; the drop in similarity is what that region contributed.
            drop = [score - similarity(self._without(a["thumb"], top, bottom), b["vector"]),
                    score - similarity(a["vector"], self._without(b["thumb"], top, bottom))]
            regions[region] = round(float(np.mean(drop)), 4)
        return {"score": score, "same": score >= threshold, "threshold": threshold, "faces": [
            {"thumb": f["thumb"], "quality": f["quality"], "pose": f["pose"]} for f in (a, b)], "regions": regions}

    def _without(self, thumb, top, bottom):
        aligned = cv2.imdecode(np.frombuffer(base64.b64decode(thumb), np.uint8), cv2.IMREAD_COLOR)
        aligned[top:bottom] = aligned[top:bottom].mean(axis=(0, 1))
        return self.recogniser.embed(aligned)

    def cluster(self, face_ids, threshold=THRESHOLD):
        """Group faces that look like the same person (average-linkage clustering)."""
        from scipy.cluster.hierarchy import fcluster, linkage
        if not isinstance(face_ids, list) or not face_ids or len(face_ids) > 2000:
            raise ValueError("Choose some faces.")
        known = [i for i in dict.fromkeys(face_ids) if isinstance(i, str) and i in self.faces]
        if not known:
            raise ValueError("Those faces are no longer open. Analyse the photos again.")
        if len(known) == 1:
            return {"groups": [known]}
        vectors = np.array([self.faces[i]["vector"] for i in known])
        distance = np.clip(1 - vectors @ vectors.T, 0, 2)[np.triu_indices(len(known), 1)]
        labels = fcluster(linkage(distance, "average"), 1 - threshold, "distance")
        groups = {}
        for face_id, label in zip(known, labels):
            groups.setdefault(label, []).append(face_id)
        return {"groups": sorted(groups.values(), key=len, reverse=True)}

    def space(self, face_ids=()):
        """A 2-D map of faces (PCA of the vectors): people close together look alike."""
        saved = self.people.vectors()
        extra = [(i, self.faces[i]["vector"]) for i in face_ids if isinstance(i, str) and i in self.faces][:300]
        vectors = np.array([v for _, v in saved] + [v for _, v in extra])
        if len(vectors) < 2:
            return {"points": []}
        centred = vectors - vectors.mean(axis=0)
        flat = centred @ np.linalg.svd(centred, full_matrices=False)[2][:2].T
        flat /= np.abs(flat).max(axis=0).clip(1e-6)
        points = [{"kind": "saved", "name": n, "x": float(x), "y": float(y)} for (n, _), (x, y) in zip(saved, flat)]
        points += [{"kind": "face", "id": i, "x": float(x), "y": float(y)} for (i, _), (x, y) in zip(extra, flat[len(saved):])]
        return {"points": points}
