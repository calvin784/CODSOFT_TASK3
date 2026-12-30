"""Command line: python cli.py photo|video|group|learn|add|people|remove|compare ...  (--help for details)"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from faces.dataset import IMAGES, Dataset, plan
from faces.detect import DETECTORS, decode, shrink
from faces.engine import Engine, Tracker
from faces.recognise import SAME, THRESHOLD


def blur(image, faces, mode):
    """Pixelate faces: every face, or only those without a name."""
    image = image.copy()
    for face in faces:
        if mode == "all" or (mode == "unknown" and not face.get("name")):
            x, y, w, h = (int(round(n)) for n in face["box"])
            x, y = max(0, x), max(0, y)
            part = image[y:y + h, x:x + w]
            if part.size:
                small = cv2.resize(part, (9, max(1, round(9 * part.shape[0] / part.shape[1]))), interpolation=cv2.INTER_AREA)
                image[y:y + h, x:x + w] = cv2.resize(small, part.shape[1::-1], interpolation=cv2.INTER_NEAREST)
    return image


def draw(image, faces, recognise=True, privacy="off"):
    """Draw boxes and names. Pillow is used because OpenCV cannot write Telugu, Hindi and so on."""
    picture = Image.fromarray(cv2.cvtColor(blur(image, faces, privacy), cv2.COLOR_BGR2RGB))
    pen = ImageDraw.Draw(picture)
    size = max(14, round(max(picture.size) / 60))
    try:
        font = ImageFont.truetype("Nirmala.ttc", size)
    except OSError:
        font = ImageFont.load_default(size)
    for face in faces:
        x, y, w, h = face["box"]
        colour = "#0b7a4b" if face["name"] else "#b5421f" if recognise else "#1f5fa8"
        pen.rectangle((x, y, x + w, y + h), outline=colour, width=max(2, size // 8))
        if recognise:
            text = f"{face['name']} {face['score']:.2f}" if face["name"] else "Unknown"
            top = y - size * 1.5 if y > size * 1.5 else y + h
            pen.rectangle((x, top, x + pen.textlength(text, font=font) + 8, top + size * 1.5), fill=colour)
            pen.text((x + 4, top), text, fill="white", font=font)
    return cv2.cvtColor(np.array(picture), cv2.COLOR_RGB2BGR)


def save(path, image):
    ok, data = cv2.imencode(Path(path).suffix or ".jpg", image)
    if not ok:
        raise ValueError("The output could not be written.")
    Path(path).write_bytes(data.tobytes())


def describe(face):
    if face["name"]:
        return f"{face['name']} (similarity {face['score']:.2f})"
    return "Unknown" + (f" (closest is {face['closest']}, {face['score']:.2f})" if face["closest"] else "")


def video(engine, args):
    source = cv2.VideoCapture(args.file)
    if not source.isOpened():
        raise ValueError("That video could not be opened.")
    fps = source.get(cv2.CAP_PROP_FPS)
    fps = fps if 1 <= fps <= 240 else 25
    tracker, writer, frames, seen, tracks = Tracker(), None, 0, {}, set()
    try:
        while True:
            ok, frame = source.read()
            if not ok:
                break
            frame = shrink(frame, 1280)[0]
            height, width = (n // 2 * 2 for n in frame.shape[:2])  # video needs even sizes
            frame = frame[:height, :width]
            if writer is None:
                code = "VP80" if args.out.lower().endswith(".webm") else "mp4v"
                writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*code), fps, (width, height))
                if not writer.isOpened():
                    raise ValueError("The output video could not be created. Use a name ending in .mp4 or .webm.")
            result = engine.analyse(frame, args.detector, args.threshold, tracker=tracker)
            writer.write(draw(frame, result["faces"], privacy=args.blur))
            frames += 1
            for face in result["faces"]:
                tracks.add(face["track"])
                if face["name"]:
                    seen[face["name"]] = seen.get(face["name"], 0) + 1
            if frames % 50 == 0:
                print(f"{frames} frames done", flush=True)
    finally:
        source.release()
        if writer:
            writer.release()
    if not frames:
        raise ValueError("That video has no frames that could be read.")
    print(f"{frames} frames, {len(tracks)} face tracks. Saved {args.out}")
    for name, count in sorted(seen.items()):
        print(f"  {name}: {count / fps:.1f} seconds")


def group(engine, args):
    files = sorted(p for p in Path(args.folder).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp", ".bmp"))
    if not files:
        raise ValueError("That folder has no photos.")
    where = {}
    for file in files:
        try:
            faces = engine.analyse(decode(file.read_bytes()), args.detector, args.threshold)["faces"]
        except ValueError as error:
            print(f"  skipped {file.name}: {error}")
            continue
        for face in faces:
            where[face["id"]] = (file.name, face["name"])
    if not where:
        raise ValueError("No faces were found in those photos.")
    groups = engine.cluster(list(where), args.threshold)["groups"]
    print(f"{len(where)} faces in {len(files)} photos, {len(groups)} different people:")
    for n, ids in enumerate(groups, 1):
        names = {where[i][1] for i in ids} - {None}
        label = ", ".join(sorted(names)) if names else f"Unknown person {n}"
        print(f"  {label}: " + ", ".join(sorted({where[i][0] for i in ids})))


def learn(engine, args):
    """Save everyone in a labelled folder of photos, and say how well they can be told apart."""
    folder = Path(args.folder)
    files = sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMAGES)
    layout = plan([f.relative_to(folder.parent).as_posix() for f in files], args.names, args.limit)
    if not layout["people"]:
        raise ValueError("No names were found. Use one folder per person, or files such as Tom_Hanks_1.jpg.")
    chosen = [p for p in layout["photos"] if p["use"]]
    print(f"{len(layout['people'])} people, {len(chosen)} photos to read (names from {layout['by']} names), "
          f"{layout['unlabelled']} without a name")
    dataset = Dataset()
    for n, item in enumerate(chosen, 1):
        file = files[item["index"]]
        try:
            faces = engine.read(file.read_bytes())
        except ValueError as error:
            print(f"  could not read {file.name}: {error}")
            continue
        dataset.add(file.name, item["name"], item["test"], faces)
        if n % 50 == 0:
            print(f"  {n} of {len(chosen)} read", flush=True)
    review = dataset.review(engine.people)
    for row in review["photos"]:
        if row["state"] in ("check", "none"):
            print(f"  left out {row['name']} / {row['file']}: {row['why']}")
    for twin in review["twins"]:
        print(f"  {' and '.join(twin['names'])} look like the same person ({twin['score']:.2f})")
    scores = review["scores"]
    point = min(scores["curve"], key=lambda p: abs(p["threshold"] - args.threshold))
    if scores["tested"]:
        print(f"Test at {point['threshold']:.2f}: {point['right']} of {scores['tested']} photos named correctly, "
              f"{point['wrong']} wrongly, {point['unknown']} left unknown")
    if args.check:
        return print("Nothing was saved (--check).")
    saved = engine.learn(dataset)
    print(f"Saved {saved['photos']} photos of {len(saved['names'])} people ({saved['people']} new)")


def main():
    parser = argparse.ArgumentParser(description="Detect and recognise faces.")
    commands = parser.add_subparsers(dest="command", required=True)

    def command(name, help, *names):
        sub = commands.add_parser(name, help=help)
        for n in names:
            sub.add_argument(n)
        sub.add_argument("--detector", choices=DETECTORS, default="yunet")
        sub.add_argument("--threshold", type=float, default=THRESHOLD)
        return sub

    photo = command("photo", "find and name faces in a photo", "file")
    photo.add_argument("--out", default="result.jpg")
    photo.add_argument("--details", action="store_true", help="also show quality, pose, expression, age and gender")
    clip = command("video", "find and name faces in a video", "file")
    clip.add_argument("--out", default="result.mp4")
    for sub in (photo, clip):
        sub.add_argument("--blur", choices=("off", "unknown", "all"), default="off", help="pixelate faces for privacy")
    command("group", "group the faces in a folder of photos by person", "folder").set_defaults(threshold=0.35)
    data = command("learn", "save everyone in a labelled folder of photos (one folder per person)", "folder")
    data.add_argument("--names", choices=("auto", "folder", "file"), default="auto", help="where the names come from")
    data.add_argument("--limit", type=int, default=20, help="most photos to use for each person (up to 40)")
    data.add_argument("--check", action="store_true", help="only report, save nothing")
    command("add", "save a person from a photo", "name", "file")
    command("people", "list saved people")
    command("remove", "delete a saved person", "name")
    command("compare", "are two photos the same person?", "first", "second").set_defaults(threshold=SAME)
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    engine = Engine()
    if args.command == "photo":
        image = decode(Path(args.file).read_bytes())
        result = engine.analyse(image, args.detector, args.threshold)
        print(f"{len(result['faces'])} face(s), left to right:")
        for n, face in enumerate(result["faces"], 1):
            print(f"  {n}. " + describe(face))
            if args.details and face.get("id"):
                q, p, a = face["quality"], face["pose"], engine.describe(face["id"])
                mood = max(a["emotion"], key=a["emotion"].get) if "emotion" in a else "-"
                print(f"     quality {q['score']}/100 {', '.join(q['issues'])}".rstrip()
                      + (f" | turned {p['yaw']:+.0f}, up/down {p['pitch']:+.0f}, tilt {p['roll']:+.0f} degrees" if p else ""))
                print(f"     expression {mood}" + (f" | age {a['age']['range']}" if "age" in a else "")
                      + (f" | gender guess {a['gender']['label']}" if "gender" in a else ""))
        save(args.out, draw(image, result["faces"], privacy=args.blur))
        print(f"Saved {args.out}")
    elif args.command == "video":
        video(engine, args)
    elif args.command == "group":
        group(engine, args)
    elif args.command == "learn":
        learn(engine, args)
    elif args.command == "add":
        print("Saved " + engine.enrol(args.name, Path(args.file).read_bytes()))
    elif args.command == "people":
        for item in engine.people.list():
            print(f"{item['name']} ({item['photos']} photo(s))")
    elif args.command == "remove":
        found = [i for i in engine.people.list() if i["name"].casefold() == args.name.casefold()]
        engine.people.remove(found[0]["id"] if found else None)
        print("Removed " + found[0]["name"])
    else:
        result = engine.compare(Path(args.first).read_bytes(), Path(args.second).read_bytes(), args.threshold)
        print(f"{'Same person' if result['same'] else 'Different people'} (similarity {result['score']:.2f})")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as error:
        sys.exit(f"Error: {error}")
