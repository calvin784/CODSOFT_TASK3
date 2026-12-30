"""Build the sample photos, video and practice data set from the LFW research dataset.

The dataset (58 MB) is downloaded to data/lfw/pairs.parquet the first time.

The people saved come from one photo each; the group uses different photos of them, plus two strangers.
"""
import hashlib
import random
import urllib.request
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as parquet

from cli import save
from faces.detect import decode
from faces.engine import Engine

ROOT = Path(__file__).parent
LFW = ROOT / "data/lfw/pairs.parquet"
URL = ("https://huggingface.co/datasets/logasja/lfw/resolve/0ee47979927a48dadf11083cb53b51439fa92dc9/"
       "pairs/test-00000-of-00001.parquet")
SHA256 = "a56fda63b446976abc20a68d56c70c4e53b1ac1f813fe33092ba2c18749d30a8"
KNOWN = ["Venus_Williams", "Tom_Hanks", "Halle_Berry", "Tiger_Woods"]
STRANGERS = ["Keanu_Reeves", "Diana_Krall"]
CLASS = ["Angelina_Jolie", "Catherine_Zeta-Jones", "Colin_Powell", "David_Beckham", "George_Clooney", "Hans_Blix",
         "Jennifer_Garner", "Jennifer_Lopez", "John_Snow", "Ricardo_Lagos", "Venus_Williams", "Zhu_Rongji"]
NOTE = """Practice data set for FaceLab Studio, made from Labeled Faces in the Wild (research use; do not republish).

One folder per person, 5 photos each. One photo in "Hans Blix" really shows John Snow. It was put
there on purpose, to show that wrong labels are caught. "unlabelled" holds other photos of the same
people, mixed with 4 people who are in no folder.
"""


def download(url=URL):
    """Fetch the research photos. They show real people, so they are not kept in the repository."""
    print("Downloading Labeled Faces in the Wild pairs (58 MB)...")
    LFW.parent.mkdir(parents=True, exist_ok=True)
    part, digest = LFW.with_suffix(".part"), hashlib.sha256()
    with urllib.request.urlopen(url, timeout=60) as reply, open(part, "wb") as file:
        while block := reply.read(1 << 20):
            file.write(block)
            digest.update(block)
    if digest.hexdigest() != SHA256:
        part.unlink()
        raise SystemExit("The download is incomplete or has changed. Try again.")
    part.replace(LFW)


def dataset(photos):
    def paths(name):
        return [p for p in sorted(photos) if p.rsplit("_", 1)[0] == name]
    loose = [p for name in STRANGERS + ["Tom_Hanks", "Halle_Berry"] for p in paths(name)[:1]]
    with zipfile.ZipFile(ROOT / "samples/dataset.zip", "w") as file:
        file.writestr("practice-dataset/ABOUT.txt", NOTE)
        for name in CLASS:
            for path in paths(name)[:5]:
                file.writestr(f"practice-dataset/{name}/{path}", photos[path])
            loose += paths(name)[5:]
        wrong = loose.pop(loose.index(paths("John_Snow")[-1]))
        file.writestr("practice-dataset/Hans_Blix/Hans_Blix_0099.jpg", photos[wrong])
        random.Random(7).shuffle(loose)
        for n, path in enumerate(loose, 1):
            file.writestr(f"practice-dataset/unlabelled/photo_{n:02}.jpg", photos[path])


def main():
    if not LFW.exists():
        download()
    print("Building samples/ ...")
    rows = parquet.read_table(LFW).to_pylist()
    photos = {row[k]["path"]: row[k]["bytes"] for row in rows for k in ("img_0", "img_1")}
    (ROOT / "samples/known").mkdir(parents=True, exist_ok=True)
    dataset(photos)
    engine = Engine(people=object())

    def pick(name, count):
        """The first photos of a person that have no bystanders."""
        options = [decode(photos[p]) for p in sorted(photos) if p.rsplit("_", 1)[0] == name]
        return [image for image in options if len(engine.detector.find(image)) == 1][:count]

    tiles = []
    for name in KNOWN:
        first, second = pick(name, 2)
        save(ROOT / "samples/known" / (name.replace("_", " ") + ".jpg"), first)
        tiles.append(second)
    tiles += [pick(name, 1)[0] for name in STRANGERS]
    tiles = [tiles[i] for i in (0, 4, 1, 2, 5, 3)]
    group = np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:])])
    save(ROOT / "samples/group.jpg", group)

    # A camera slowly panning across all six people.
    strip = np.hstack(tiles)
    writer = cv2.VideoWriter(str(ROOT / "samples/video.webm"), cv2.VideoWriter_fourcc(*"VP80"), 20, (500, 250))
    for x in np.linspace(0, strip.shape[1] - 500, 200):
        writer.write(strip[:, int(x):int(x) + 500].copy())
    writer.release()
    print("Done. The sample buttons and the tests now work.")


if __name__ == "__main__":
    main()
