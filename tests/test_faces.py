"""Run: python tests/test_faces.py   (needs the models, and samples/ from make_samples.py)"""
import base64
import http.client
import json
import sys
import tempfile
import threading
import unittest
import zipfile
from http.server import ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np

from app import Api, make_handler
from cli import draw
from faces.detect import decode
from faces.analysis import pose
from faces.dataset import Dataset, name_from_file, plan
from faces.engine import Engine, Tracker, overlap
from faces.people import People
from faces.recognise import similarity

if not (ROOT / "samples/video.webm").exists():
    sys.exit("The tests need the sample photos. Create them first with: python make_samples.py")
GROUP = (ROOT / "samples/group.jpg").read_bytes()
KNOWN = {p.stem: p.read_bytes() for p in sorted((ROOT / "samples/known").glob("*.jpg"))}
ENGINE = Engine(people=object())


def unit(*numbers):
    v = np.zeros(512, np.float32)
    v[:len(numbers)] = numbers
    return v / np.linalg.norm(v)


class Base(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.path = Path(self.folder.name) / "people.json"
        ENGINE.people = People(self.path)


class Detection(Base):
    def test_yunet_finds_everyone_with_landmarks_inside_the_box(self):
        faces = ENGINE.detector.find(decode(GROUP))
        self.assertEqual(len(faces), 6)
        for face in faces:
            x, y, w, h = face["box"]
            for px, py in face["points"]:
                self.assertTrue(x < px < x + w and y < py < y + h)

    def test_haar_finds_everyone(self):
        self.assertGreaterEqual(len(ENGINE.detector.find(decode(GROUP), "haar")), 6)

    def test_boxes_match_the_original_size_of_a_large_photo(self):
        import cv2
        image = decode(GROUP)
        real = ENGINE.detector.find(image)  # Haar's own list can include false faces
        for method in ("yunet", "haar"):
            large = ENGINE.detector.find(cv2.resize(image, None, fx=4, fy=4), method)
            for face in real:
                box = [n * 4 for n in face["box"]]
                self.assertGreater(max(overlap(box, f["box"]) for f in large), 0.4)

    def test_close_up_is_found(self):
        import cv2
        face = ENGINE.detector.find(decode(KNOWN["Tom Hanks"]))[0]
        x, y, w, h = (int(n) for n in face["box"])
        image = decode(KNOWN["Tom Hanks"])[max(0, y - 10):y + h + 10, max(0, x - 10):x + w + 10]
        self.assertEqual(len(ENGINE.detector.find(cv2.resize(image, (1200, 1400)))), 1)

    def test_nothing_in_empty_noise_or_tiny_images(self):
        noise = np.random.default_rng(1).integers(0, 256, (300, 300, 3), np.uint8)
        for image in (np.zeros((300, 300, 3), np.uint8), noise, np.zeros((1, 1, 3), np.uint8), np.zeros((2, 900, 3), np.uint8)):
            for method in ("yunet", "haar"):
                self.assertEqual(ENGINE.analyse(image, method)["faces"], [])

    def test_not_an_image(self):
        for data in (b"", b"hello", GROUP[:20]):
            with self.assertRaises(ValueError):
                decode(data)


class Recognition(Base):
    def names(self, **options):
        return sorted(f["name"] for f in ENGINE.analyse(decode(GROUP), **options)["faces"] if f["name"])

    def test_known_people_are_named_and_strangers_are_not(self):
        for name, data in KNOWN.items():
            ENGINE.enrol(name, data)
        self.assertEqual(self.names(), sorted(KNOWN))
        self.assertEqual(self.names(method="haar"), sorted(KNOWN))
        self.assertEqual(self.names(threshold=1), [])

    def test_nobody_saved(self):
        self.assertEqual(self.names(), [])

    def test_without_recognition(self):
        self.assertTrue(all(f["score"] is None for f in ENGINE.analyse(decode(GROUP), recognise=False)["faces"]))

    def test_alignment_makes_rotation_harmless(self):
        import cv2
        image = decode(KNOWN["Tom Hanks"])
        turned = cv2.warpAffine(image, cv2.getRotationMatrix2D((125, 125), 20, 1), (250, 250))
        self.assertGreater(similarity(ENGINE.only_face(image)["vector"], ENGINE.only_face(turned)["vector"]), 0.8)

    def test_compare(self):
        photos = list(KNOWN.values())
        self.assertTrue(ENGINE.compare(photos[0], photos[0])["same"])
        self.assertFalse(ENGINE.compare(photos[0], photos[1])["same"])

    def test_enrolment_refuses_group_and_faceless_photos(self):
        import cv2
        blank = cv2.imencode(".png", np.zeros((200, 200, 3), np.uint8))[1].tobytes()
        for data in (GROUP, blank):
            with self.assertRaises(ValueError):
                ENGINE.enrol("Someone", data)
        self.assertEqual(ENGINE.people.list(), [])

    def test_labels_can_be_drawn_in_telugu(self):
        image = np.zeros((300, 300, 3), np.uint8)
        face = {"box": [50, 50, 100, 100], "name": "రవి", "score": 0.9}
        self.assertTrue(draw(image, [face]).any())


class Saved(Base):
    def test_survives_restart_and_keeps_only_a_small_face(self):
        ENGINE.enrol("రవి", KNOWN["Tom Hanks"])
        again = People(self.path)
        self.assertEqual([p["name"] for p in again.list()], ["రవి"])
        self.assertGreater(again.closest(ENGINE.only_face(decode(KNOWN["Tom Hanks"]))["vector"])[1], 0.999)
        saved = json.loads(self.path.read_text("utf-8"))[0]
        self.assertEqual(set(saved), {"id", "name", "samples", "added"})
        # Only a 112 x 112 face picture is kept, never the photo.
        thumb = decode(base64.b64decode(saved["samples"][0]["thumb"]))
        self.assertEqual(thumb.shape[:2], (112, 112))

    def test_same_name_gathers_photos_and_ignores_repeats(self):
        for name, v in (("Ann", unit(1)), ("ann ", unit(0, 1)), ("ANN", unit(1))):
            ENGINE.people.add(name, v)
        self.assertEqual([(p["name"], p["photos"]) for p in ENGINE.people.list()], [("Ann", 2)])

    def test_closest_uses_the_best_photo(self):
        ENGINE.people.add("Ann", unit(1))
        ENGINE.people.add("Bob", unit(0, 1))
        ENGINE.people.add("Bob", unit(1, 3))
        self.assertEqual(ENGINE.people.closest(unit(1, 2.9))[0], "Bob")

    def test_remove(self):
        ENGINE.people.add("Ann", unit(1))
        ENGINE.people.remove(ENGINE.people.list()[0]["id"])
        self.assertEqual(People(self.path).list(), [])
        with self.assertRaises(ValueError):
            ENGINE.people.remove("nope")

    def test_bad_names(self):
        for name in ("", "   ", "x" * 61, None, 5):
            with self.assertRaises(ValueError):
                ENGINE.people.add(name, unit(1))


class Analysis(Base):
    def test_pose_from_landmarks(self):
        from faces.recognise import TEMPLATE
        straight = pose(TEMPLATE.tolist())
        self.assertTrue(all(abs(v) < 3 for v in straight.values()), straight)
        turned = TEMPLATE.copy()
        turned[2, 0] += 14  # nose towards one eye: head turned
        self.assertGreater(abs(pose(turned.tolist())["yaw"]), 25)
        tilted = pose([[x, y + x * 0.3] for x, y in TEMPLATE.tolist()])
        self.assertAlmostEqual(tilted["roll"], 16.7, delta=1)
        self.assertIsNone(pose(None))

    def test_quality_drops_for_blur_dark_and_small(self):
        import cv2
        image = decode(KNOWN["Tom Hanks"])
        good = ENGINE.only_face(image)["quality"]
        blurry = ENGINE.only_face(cv2.GaussianBlur(image, (0, 0), 4))["quality"]
        dark = ENGINE.only_face((image * 0.2).astype(np.uint8))["quality"]
        self.assertGreater(good["score"], 85)
        self.assertIn("blurry", blurry["issues"])
        self.assertIn("too dark", dark["issues"])
        self.assertLess(max(blurry["score"], dark["score"]), good["score"] - 20)

    def test_expression_age_gender(self):
        result = ENGINE.analyse(decode(GROUP))
        found = {f["id"]: ENGINE.describe(f["id"]) for f in result["faces"]}
        for face in result["faces"]:
            parts = found[face["id"]]
            self.assertAlmostEqual(sum(parts["emotion"].values()), 1, places=2)
            self.assertIn(parts["gender"]["label"], ("Male", "Female"))
            self.assertIn(parts["age"]["range"], ("15-20", "25-32", "38-43", "48-53"))
        # Expression of the two people who smile broadly in the sample.
        happy = sorted(max(found[f["id"]]["emotion"], key=found[f["id"]]["emotion"].get) for f in result["faces"])
        self.assertGreaterEqual(happy.count("Happy"), 2)
        with self.assertRaises(ValueError):
            ENGINE.describe("missing")


class ByHand(Base):
    def test_drawn_box_is_measured_and_named(self):
        ENGINE.enrol("Tom Hanks", KNOWN["Tom Hanks"])
        result = ENGINE.analyse(decode(GROUP))
        tom = next(f for f in result["faces"] if f["name"] == "Tom Hanks")
        x, y, w, h = tom["box"]
        drawn = ENGINE.manual(result["image_id"], [x - 15, y - 20, w + 30, h + 35])
        self.assertTrue(drawn["manual"])
        self.assertEqual(drawn["name"], "Tom Hanks")
        self.assertIsNotNone(drawn["points"])  # landmarks found inside the box
        for box in ([0, 0, 5, 5], [1, 2], "x", [0, 0, "a", 9]):
            with self.assertRaises(ValueError):
                ENGINE.manual(result["image_id"], box)
        with self.assertRaises(ValueError):
            ENGINE.manual("gone", [0, 0, 50, 50])

    def test_box_past_the_edge_is_trimmed(self):
        result = ENGINE.analyse(decode(GROUP))
        face = ENGINE.manual(result["image_id"], [700, 450, 300, 300])
        self.assertEqual(face["box"][:2], [700, 450])
        self.assertLessEqual(face["box"][0] + face["box"][2], 750)

    def test_correcting_a_name_teaches_the_app(self):
        result = ENGINE.analyse(decode(GROUP))
        stranger = result["faces"][1]
        self.assertIsNone(stranger["name"])
        reply = ENGINE.enrol_faces("Keanu", [stranger["id"]])
        self.assertEqual((reply["name"], reply["added"]), ("Keanu", 1))
        self.assertEqual(ENGINE.enrol_faces("keanu", [stranger["id"]])["added"], 0)  # already saved
        names = [f["name"] for f in ENGINE.analyse(decode(GROUP))["faces"]]
        self.assertEqual(names.count("Keanu"), 1)
        for bad in ([], "x", ["nope"], [5]):
            with self.assertRaises(ValueError):
                ENGINE.enrol_faces("Keanu", bad)


class Grouping(Base):
    def test_same_people_group_together(self):
        import cv2
        image = decode(GROUP)
        ids = [f["id"] for f in ENGINE.analyse(image)["faces"]]
        ids += [f["id"] for f in ENGINE.analyse(cv2.flip(image, 1))["faces"]]  # the same six, mirrored
        groups = ENGINE.cluster(ids)["groups"]
        self.assertEqual(sorted(len(g) for g in groups), [2] * 6)
        self.assertEqual(ENGINE.cluster(ids[:1])["groups"], [ids[:1]])
        for bad in ([], None, ["nope"]):
            with self.assertRaises(ValueError):
                ENGINE.cluster(bad)

    def test_face_map(self):
        for name, data in KNOWN.items():
            ENGINE.enrol(name, data)
        ids = [f["id"] for f in ENGINE.analyse(decode(GROUP))["faces"]]
        points = ENGINE.space(ids)["points"]
        self.assertEqual(len(points), 10)
        self.assertTrue(all(-1 <= p["x"] <= 1 and -1 <= p["y"] <= 1 for p in points))
        self.assertEqual(ENGINE.space([])["points"][0]["kind"], "saved")
        ENGINE.people = People(self.path.with_name("empty.json"))
        self.assertEqual(ENGINE.space([])["points"], [])

    def test_compare_explains_regions(self):
        photos = list(KNOWN.values())
        same = ENGINE.compare(photos[0], photos[0])
        other = ENGINE.compare(photos[0], photos[1])
        self.assertEqual(set(same["regions"]), {"eyes", "nose", "mouth"})
        self.assertGreater(sum(same["regions"].values()), sum(other["regions"].values()))
        self.assertEqual(len(same["faces"]), 2)


class Upgrade(Base):
    def test_people_saved_by_the_first_version_still_load(self):
        self.path.write_text(json.dumps([{"id": "a1", "name": "Ann", "vectors": [unit(1).tolist()]}]), "utf-8")
        people = People(self.path)
        self.assertEqual(people.list()[0]["photos"], 1)
        self.assertEqual(people.closest(unit(1))[0], "Ann")
        people.add("Ann", unit(0, 1))
        self.assertEqual(People(self.path).list()[0]["photos"], 2)

    def test_rename_merge_and_remove_photo(self):
        people = ENGINE.people
        people.add("Ann", unit(1))
        people.add("Bob", unit(0, 1))
        ann, bob = (p["id"] for p in people.list())
        people.rename(ann, "Anne")
        self.assertEqual([p["name"] for p in people.list()], ["Anne", "Bob"])
        people.rename(bob, "anne")  # an existing name merges the two
        self.assertEqual([(p["name"], p["photos"]) for p in people.list()], [("Anne", 2)])
        people.remove_sample(ann, 0)
        self.assertEqual(people.list()[0]["photos"], 1)
        people.remove_sample(ann, 0)  # the last photo removes the person
        self.assertEqual(people.list(), [])
        with self.assertRaises(ValueError):
            people.remove_sample(ann, 0)


def face(*numbers, score=80):
    return {"vector": unit(*numbers), "thumb": "", "quality": {"score": score, "issues": []}}


class Naming(unittest.TestCase):
    """Reading people's names from the folders and files of a data set."""

    def people(self, *paths, **options):
        result = plan(list(paths), **options)
        return result["by"], {p["name"]: p["photos"] for p in result["people"]}, result["unlabelled"]

    def test_one_folder_per_person(self):
        self.assertEqual(self.people("set/Tom_Hanks/1.jpg", "set/Tom_Hanks/2.PNG", "set/Halle Berry/a.jpg", "set/loose_1.jpg",
                                     "set/unlabelled/Someone_1.jpg"), ("folder", {"Tom Hanks": 2, "Halle Berry": 1}, 2))
        self.assertEqual(self.people("Dad/1.jpg", "Dad/2.jpg"), ("folder", {"Dad": 2}, 0))
        self.assertEqual(self.people("d/pins_Tom Cruise/1.jpg", "d/pins_Zoe/1.jpg")[1], {"Tom Cruise": 1, "Zoe": 1})

    def test_names_in_file_names(self):
        self.assertEqual(self.people("Faces/Faces/Robert Downey Jr_87.jpg", "Faces/Faces/Robert Downey Jr_3.jpg", "Faces/Faces/Zoe (2).jpg"),
                         ("file", {"Robert Downey Jr": 2, "Zoe": 1}, 0))
        self.assertEqual(self.people("set/A/Tom_1.jpg", "set/B/Zoe_1.jpg", by="file")[1], {"Tom": 1, "Zoe": 1})
        for stem, name in {"IMG_2041": None, "1": None, "photo-3": None, "Jean-David_Levitte_0006": "Jean-David Levitte", "రవి_2": "రవి"}.items():
            self.assertEqual(name_from_file(stem), name)

    def test_test_folders_and_the_limit(self):
        paths = [f"s/{part}/{name}/{n}.jpg" for part in ("train", "test") for name in ("Ann", "Bob") for n in range(9)]
        photos = plan(paths, limit=4)["photos"]
        self.assertEqual(sum(p["use"] for p in photos), 16)
        self.assertEqual([p["test"] for p in photos], [False] * 18 + [True] * 18)
        self.assertEqual([p["index"] for p in photos[:9] if p["use"]], [0, 3, 5, 8])  # spread through the folder
        self.assertFalse(any(p["test"] for p in plan(paths[18:])["photos"]))  # only the test half was chosen

    def test_nothing_useful(self):
        self.assertEqual(self.people("x/IMG_1.jpg", "IMG_2.jpg")[1], {"x": 1})
        for bad in ([], None, ["notes.txt"], [5], ["__MACOSX/a/1.jpg"]):
            with self.assertRaises(ValueError):
                plan(bad)


class Learning(Base):
    """Checking the labels of a data set, by the app and by hand."""

    def build(self, **people):
        data = Dataset()
        for name, photos in people.items():
            for n, faces in enumerate(photos):
                data.add(f"{n}.jpg", name, False, faces)
        return data

    @staticmethod
    def states(data):
        return [(p["name"], p["state"], p["face"]) for p in data.review()["photos"]]

    def test_bystanders_are_ignored(self):
        # Ann is not the largest face in the last photo.
        data = self.build(Ann=[[face(1)], [face(1, .1), face(0, 1)], [face(0, 0, 1), face(1, .2)]])
        self.assertEqual(self.states(data), [("Ann", "good", 0), ("Ann", "good", 0), ("Ann", "good", 1)])

    def test_wrong_label_is_caught_and_can_be_moved(self):
        data = self.build(Ann=[[face(1)], [face(1, .1)], [face(0, 1)]], Bob=[[face(0, 1, .1)], [face(0, 1, .2)]])
        row = data.review()["photos"][2]
        self.assertEqual((row["state"], row["rival"]), ("check", "Bob"))
        self.assertEqual(len(data.samples()["Ann"]), 2)
        data.choose(2, 0, "bob")
        self.assertEqual({n: len(s) for n, s in data.samples().items()}, {"Ann": 2, "Bob": 3})

    def test_no_majority_means_ask(self):
        data = self.build(Ann=[[face(1)], [face(0, 1)]], Bob=[[face(0, 0, 1), face(0, 0, 0, 1)]])
        self.assertEqual([s[1] for s in self.states(data)], ["check"] * 3)
        self.assertEqual(data.samples(), {})
        data.choose(1, 0)  # pointing at Ann settles both of her photos
        data.choose(2, 1)
        self.assertEqual(self.states(data), [("Ann", "check", 0), ("Ann", "good", 0), ("Bob", "good", 1)])
        data.choose(1, "out")
        self.assertEqual([s[1] for s in self.states(data)][:2], ["good", "out"])

    def test_one_person_in_two_folders(self):
        data = self.build(Ann=[[face(1)], [face(1, .1)]], Annie=[[face(1, .2)], [face(1, .1, .1)]], Bob=[[face(0, 0, 0, 1)]])
        self.assertEqual([t["names"] for t in data.review()["twins"]], [["Ann", "Annie"]])
        self.assertTrue(all(s[1] == "good" for s in self.states(data)))
        data.rename("Annie", "ann")
        self.assertEqual({n: len(s) for n, s in data.samples().items()}, {"Ann": 4, "Bob": 1})

    def test_scores(self):
        data = self.build(Ann=[[face(1)], [face(1, .1)]], Bob=[[face(.5, 1)], [face(.5, 1, .1)]], Cy=[[face(0, 0, 1)]], Di=[[]])
        scores = data.review()["scores"]
        low, high = scores["curve"][0], scores["curve"][-1]
        self.assertEqual((scores["tested"], scores["strangers"]), (4, 5))  # Cy has one photo, Di has no face
        self.assertEqual((low["right"], low["wrong"], high["strangers"]), (4, 0, 0))
        self.assertGreaterEqual(low["strangers"], 4)
        self.assertEqual(Dataset().review()["scores"]["tested"], 0)

    def test_test_photos_are_named_but_not_saved(self):
        data = self.build(Ann=[[face(1)], [face(1, .1)]], Bob=[[face(0, 1)]])
        data.add("t.jpg", "Ann", True, [face(0, 1, .1), face(1)])  # the largest face is Bob: a mistake, not hidden
        review = data.review()
        self.assertEqual((review["scores"]["split"], review["scores"]["tested"], review["scores"]["curve"][30]["wrong"]), (True, 1, 1))
        self.assertEqual(len(data.samples()["Ann"]), 2)
        data.add("wrong.jpg", "Ann", False, [face(0, 1, .2)])  # learning photos still get a suggestion
        review = data.review()
        self.assertEqual((review["photos"][-1]["state"], review["photos"][-1]["rival"], review["scores"]["tested"]), ("check", "Bob", 1))

    def test_save_skip_and_undo(self):
        ENGINE.people.add("Ann", unit(0, 0, 0, 0, 1), "", None)
        data = self.build(ann=[[face(1)], [face(1, .1)]], Bob=[[face(0, 1)]], Cy=[[face(0, 0, 1)]])
        result = ENGINE.learn(data, skip=["Cy"])
        self.assertEqual((result["people"], result["photos"], result["names"]), (1, 3, ["ann", "Bob"]))
        self.assertEqual({p["name"]: p["photos"] for p in People(self.path).list()}, {"Ann": 3, "Bob": 1})
        self.assertEqual(ENGINE.learn(data, skip=["Cy"])["already"], 3)
        self.assertEqual(ENGINE.people.undo(result["batch"]), 3)
        self.assertEqual({p["name"]: p["photos"] for p in People(self.path).list()}, {"Ann": 1})
        for batch in (result["batch"], None, ""):
            with self.assertRaises(ValueError):
                ENGINE.people.undo(batch)

    def test_a_person_can_only_have_forty_photos(self):
        many = [[{**face(1), "vector": unit(1, *(0.3 if n == i else 0 for n in range(60)))}] for i in range(45)]
        self.assertEqual({k: ENGINE.learn(self.build(Ann=many))[k] for k in ("photos", "full")}, {"photos": 40, "full": 5})

    def test_bad_decisions(self):
        data = self.build(Ann=[[face(1)]])
        for args in ((5, 0), (0, 3), (0, "x"), (0, True), (0, 0, ""), (None, 0)):
            with self.assertRaises(ValueError):
                data.choose(*args)


class Tracking(unittest.TestCase):
    def test_overlap(self):
        self.assertEqual(overlap([0, 0, 10, 10], [0, 0, 10, 10]), 1)
        self.assertEqual(overlap([0, 0, 10, 10], [20, 0, 10, 10]), 0)
        self.assertAlmostEqual(overlap([0, 0, 10, 10], [5, 0, 10, 10]), 1 / 3)

    def test_moving_faces_keep_identity_and_embed_rarely(self):
        tracker, calls = Tracker(), []
        for n in range(17):
            faces = [{"box": [n * 2, 0, 50, 50]}, {"box": [300 - n * 2, 0, 50, 50]}]
            tracker.update(faces, lambda f: calls.append(1))
            self.assertEqual([f["track"] for f in faces], [1, 2])
        self.assertEqual(len(calls), 6)  # two faces, on frames 1, 9 and 17

    def test_new_face_gets_a_new_track(self):
        tracker = Tracker()
        tracker.update([{"box": [0, 0, 50, 50]}], lambda f: None)
        faces = [{"box": [400, 0, 50, 50]}]
        tracker.update(faces, lambda f: None)
        self.assertEqual(faces[0]["track"], 2)


class Server(Base):
    def setUp(self):
        super().setUp()
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), None)
        self.port = self.server.server_address[1]
        self.server.RequestHandlerClass = make_handler(Api(ENGINE), self.port)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)

    def ask(self, method, path, body=None, **headers):
        link = http.client.HTTPConnection("127.0.0.1", self.port, timeout=300)
        headers = {"Content-Type": "application/json", "Host": f"localhost:{self.port}",
                   **{k.replace("_", "-"): v for k, v in headers.items()}}
        link.request(method, path, json.dumps(body) if body is not None else None, headers)
        reply = link.getresponse()
        data = reply.read()
        link.close()
        return reply.status, data

    def test_pages(self):
        for path in ("/", "/js/main.js", "/css/app.css", "/samples/group.jpg", "/?x=1"):
            self.assertEqual(self.ask("GET", path)[0], 200, path)
        for path in ("/app.py", "/../app.py", "/js/../../app.py", "/%2e%2e/app.py", "/models/x", "/js",
                     "/samples/known/Tom%20Hanks.jpg", "/web/index.html"):
            self.assertEqual(self.ask("GET", path)[0], 404, path)

    def test_new_actions(self):
        post = lambda path, body: json.loads(self.ask("POST", path, body)[1])
        image = base64.b64encode(GROUP).decode()
        result = post("/api/analyse", {"image": image})
        face = result["faces"][1]
        self.assertIsNone(face["attributes"])  # slow, so only on request
        self.assertIn("emotion", post("/api/attributes", {"id": face["id"]})["attributes"])
        drawn = post("/api/manual", {"image_id": result["image_id"], "box": face["box"]})["face"]
        self.assertTrue(drawn["manual"])
        reply = post("/api/people/add-faces", {"name": "Keanu", "face_ids": [face["id"], drawn["id"]]})
        self.assertEqual((reply["added"], len(reply["people"])), (2, 1))
        person = post("/api/people/get", {"id": reply["people"][0]["id"]})
        self.assertEqual(len(person["samples"]), 2)
        self.assertEqual(len(post("/api/cluster", {"face_ids": [f["id"] for f in result["faces"]]})["groups"]), 6)
        self.assertEqual(len(post("/api/space", {"face_ids": [face["id"]]})["points"]), 3)
        status, _ = self.ask("POST", "/api/people/remove-sample", {"id": person["id"], "index": 9})
        self.assertEqual(status, 400)

    def test_whole_flow(self):
        image = base64.b64encode(GROUP).decode()
        status, data = self.ask("POST", "/api/people/samples", {})
        people = json.loads(data)["people"]
        self.assertEqual((status, len(people)), (200, 4))
        for stream in (None, "camera-1"):
            faces = json.loads(self.ask("POST", "/api/analyse", {"image": image, "stream": stream})[1])["faces"]
            self.assertEqual(sum(bool(f["name"]) for f in faces), 4)
        self.assertEqual(self.ask("POST", "/api/people/remove", {"id": people[0]["id"]})[0], 200)
        self.assertEqual(len(ENGINE.people.list()), 3)

    def test_learning_a_data_set(self):
        """The practice data set, cut down to two people: one photo of John Snow is filed under Hans Blix."""
        post = lambda path, body: json.loads(self.ask("POST", path, body)[1])
        with zipfile.ZipFile(ROOT / "samples/dataset.zip") as file:
            photos = {n: file.read(n) for n in file.namelist() if "Blix" in n or "Snow" in n or n.endswith("photo_01.jpg")}
        files = list(photos)
        layout = post("/api/dataset/plan", {"paths": files})
        self.assertEqual(([p["name"] for p in layout["people"]], layout["unlabelled"]), (["Hans Blix", "John Snow"], 1))
        for item in layout["photos"]:
            if item["use"]:
                reply = post("/api/dataset/add", {"dataset": "d", "file": files[item["index"]], "name": item["name"], "test": item["test"],
                                                  "image": base64.b64encode(photos[files[item["index"]]]).decode()})
                self.assertTrue(reply["faces"])
        review = post("/api/dataset/review", {"dataset": "d"})
        wrong = [n for n, p in enumerate(review["photos"]) if p["state"] == "check"]
        self.assertEqual([review["photos"][n]["file"][-8:] for n in wrong], ["0099.jpg"])
        self.assertEqual(review["photos"][wrong[0]]["rival"], "John Snow")
        review = post("/api/dataset/choose", {"dataset": "d", "photo": wrong[0], "choice": 0, "name": "John Snow"})
        self.assertEqual((review["scores"]["tested"], review["scores"]["curve"][30]["right"]), (11, 11))
        result = post("/api/dataset/save", {"dataset": "d"})["result"]
        self.assertEqual((result["people"], result["photos"]), (2, 11))
        self.assertEqual(post("/api/people/undo", {"batch": result["batch"]})["people"], [])
        for action, body in (("review", {"dataset": "gone"}), ("review", {}), ("nothing", {"dataset": "d"}), ("save", {"dataset": "d", "skip": 5}),
                             ("add", {"dataset": "e", "file": "a", "name": "", "image": base64.b64encode(GROUP).decode()})):
            self.assertEqual(self.ask("POST", "/api/dataset/" + action, body)[0], 400, action)

    def test_bad_requests(self):
        image = base64.b64encode(GROUP).decode()
        for body in ([], {}, {"image": 5}, {"image": "!!"}, {"image": "aGk="}, {"image": image, "detector": "x"},
                     {"image": image, "detector": []}, {"image": image, "threshold": "a"},
                     {"image": image, "threshold": True}, {"image": image, "stream": 4}):
            self.assertEqual(self.ask("POST", "/api/analyse", body)[0], 400, str(body)[:50])
        self.assertEqual(self.ask("POST", "/api/nothing", {})[0], 400)

    def test_other_websites_are_refused(self):
        self.assertEqual(self.ask("POST", "/api/people", {}, Host="evil.example")[0], 400)
        self.assertEqual(self.ask("POST", "/api/people", {}, Content_Type="text/plain")[0], 400)
        self.assertEqual(self.ask("GET", "/", Host="evil.example")[0], 404)


if __name__ == "__main__":
    unittest.main()
