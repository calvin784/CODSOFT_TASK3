# FaceLab Studio: Face Detection and Recognition

CodSoft Artificial Intelligence internship: *Face Detection and Recognition*.

Finds faces in photos, videos and a live camera, and names the people you have saved. It also
judges photo quality and head pose, reads expression, guesses age range and gender, and groups
unknown faces. It learns people in two ways: **automatically**, from a whole data set, and **by
hand**, from your own photos. Everything runs on this computer.

## Run it

Tested with Python 3.14 on Windows. The first set-up downloads about 150 MB of libraries.

| What | Command |
|---|---|
| Set up (once, if `.venv` is missing) | `python -m venv .venv` then `.venv\Scripts\pip install -r requirements.txt` |
| Get the sample photos (once) | `.venv\Scripts\python make_samples.py` |
| Web version | `.venv\Scripts\python app.py`, then open http://localhost:8002 |
| Terminal version | `.venv\Scripts\python cli.py --help` |
| Tests (51, about a minute) | `.venv\Scripts\python tests/test_faces.py` |
| Measure naming accuracy (about a minute) | `.venv\Scripts\python evaluate.py names` |
| Measure pair accuracy (about 25 minutes) | `.venv\Scripts\python evaluate.py` |

**The sample photos are not in this repository.** They come from Labeled Faces in the Wild, a research data set
of real people, so they are not republished here. `make_samples.py` downloads the data (58 MB) to your computer
and builds the samples. The tests, the *sample* and *practice* buttons and the accuracy commands need it.
Everything else works with your own photos, videos and camera.

To try it quickly: **Data set** > **Try the practice data set**, follow the steps, then **Recognise
the 24 unlabelled photos**.

## The seven studios

| Studio | What it does |
|---|---|
| **Photo** | Boxes, names and landmarks on every face. Click a face for its details. Draw a face the detector missed. Blur unknown or all faces. Save the marked image. |
| **Video** | Plays a video and names faces as it goes, tracking each face between frames. A timeline shows who appears when; click it to jump there. |
| **Camera** | Live recognition with an attendance log (first seen, last seen, time seen), exportable as CSV. Freeze a frame to inspect it or draw on it. |
| **Compare** | Two photos, one verdict: same person or not. An animated dial shows the similarity, and a breakdown shows how much the eyes, nose and mouth agree. |
| **Organise** | Drop in many photos. Known people are found; unknown faces are grouped by likeness so a whole group can be named at once. Filter photos by person, and see every face on a 2-D face map. |
| **Data set** | Learn many people at once from a labelled folder or ZIP. Wrong labels are caught, accuracy is measured, and a save can be undone. |
| **People** | Saved people with their photos, a consistency score and a fit score for each photo. Rename, merge, remove photos, delete. Add a person from photos or a guided camera session, with a quality check on each shot. |

### Automatic: learning from a data set

1. **Choose** a folder or ZIP, or drop it on the page.
2. **Names** are read from folders (`Tom Hanks/1.jpg`) or file names (`Tom_Hanks_0001.jpg`). The app
   picks one and shows what it understood; you can switch. Folders called `test` or `val` are only
   used to measure accuracy, and photos without a name are kept to be recognised afterwards.
3. **Read.** Every photo is turned into face numbers, up to 40 photos for each person.
4. **Review.** The photos of a person are compared with each other. The face they share is the
   person, so bystanders are ignored. The app sets aside photos that do not match, folders whose
   photos disagree, and two folders that look like one person, and you settle each with a click:
   *It is John Snow*, *Leave out*, or pick another face.
5. **How well it works.** Each photo is hidden in turn and named using only the others. Move the
   threshold to see correct, unknown and wrong names, and how many strangers would be mistaken for
   someone saved.
6. **Save.** Nothing is stored before this, and **Undo** takes it all back.

`samples/dataset.zip` is a practice data set of 12 people, with one photo filed under the wrong name
on purpose. In the terminal: `cli.py learn FOLDER` (add `--check` to save nothing).

**Your own data set** needs only one folder per person with 3 or more clear photos each. For a public
one, scikit-learn's `fetch_lfw_people` downloads Labeled Faces in the Wild. Most public face data sets
are for research only, so read their terms.

### By hand: adding and fixing faces

- **Draw a missed face.** Press **Draw face** (or `D`) and drag a box. Landmarks are found inside
  the box, so the face is aligned and recognised like any other.
- **Fix a wrong name.** Click a face, type the right name, save. That face is added to the person,
  so they are recognised better next time. A warning appears if the face strongly matches someone
  else or is poor quality, because either could teach the app the wrong face.
- **Add a person.** Name, then photos or the camera, which prompts for different angles. Each shot
  gets a quality score. For a group photo every face is shown and you click the right one. Faces that
  look like someone else are left out unless you include them.

### Face details (click any face)

- **Closest saved people:** the top three, with the match threshold marked.
- **Photo quality (0 to 100):** sharpness, lighting, face size and how much the face is turned away.
- **Head pose:** turned, up or down, and tilted, estimated from the five landmarks.
- **Expression:** eight expressions from the FER+ model.
- **Age range and gender:** guesses from the Adience models. They are often wrong, and appearance
  says nothing about how a person identifies, so the app labels them as estimates.

Keyboard: `1` to `7` studios, `D` draw, `B` blur, `L` landmarks, arrows next face, `Space` play
or take a photo, `Esc` stop, `?` all shortcuts.

## How it works

1. **Detect.** The Haar cascade slides a window over the image and tests patterns of light and
   dark. YuNet, a small neural network, also gives five landmarks: eyes, nose and mouth corners.
2. **Align.** The face is rotated and scaled so its landmarks sit at fixed points in a 112 x 112
   image. Haar faces, and boxes drawn by hand, get their landmarks from YuNet run inside the box.
3. **Embed.** ArcFace (ResNet-100) turns the aligned face into 512 numbers.
4. **Match.** Cosine similarity against every saved photo of every person. The best person is named
   if the similarity is at least 0.40; otherwise the face is "Unknown". Comparing just two photos uses
   0.30 (see the results below for why).
5. **Track (video).** Faces are matched between frames by box overlap, so ArcFace runs once every 8
   frames per face rather than every frame.
6. **Group.** Unknown faces are clustered with average-linkage hierarchical clustering on cosine
   distance (`scipy`).
7. **Map.** Principal component analysis squeezes the 512 numbers into two for the face map.

Compare works like a **Siamese network**: both photos go through the same network with the same
weights, and the two outputs are compared. The region breakdown hides the eyes, nose or mouth on
one photo at a time and measures how much the similarity falls.

Expression, age and gender are slower, so the app asks for them one face at a time after the
names appear, and in video only for the face you select.

## Measured results

### Same person or not? (Compare)

2,200 pairs of photos (1,100 same person, 1,100 different) from Labeled Faces in the Wild, 3,443
photos in all. Full output: `evaluation.json`.

| | YuNet + ArcFace | Haar + ArcFace |
|---|---|---|
| Main face found | 100% | 98.1% |
| Verification accuracy, 10-fold | 99.8% | 98.0% |
| At 0.30: different people matched | 0 of 1,100 | 0 of 1,100 |
| At 0.30: same person missed | 5 of 1,100 | 43 of 1,100 |

A face that was not found counts as a miss, which is why Haar scores lower. The pairs are LFW's
development set, not its 6,000-pair benchmark. The 0.30 rows use the same data that the threshold
was checked on; the 10-fold figure does not.

### Who is this? (naming)

508 photos of 127 people from the same data set, 4 each. Every photo is named using the other 507.

| Threshold | Named correctly | Wrong name | Unknown | Strangers mistaken for someone saved |
|---|---|---|---|---|
| 0.30 | 506 | 0 | 2 | 56 of 508 |
| 0.35 | 506 | 0 | 2 | 11 of 508 |
| **0.40 (used)** | 506 | 0 | 2 | 6 of 508 |
| 0.45 | 505 | 0 | 3 | 0 of 508 |

"Strangers" asks what would happen if that person had not been saved. The first version named faces at
0.30, the best value for pairs. With many people saved, each one is another chance of a false match, so
naming now uses 0.40. The threshold was picked on these same photos, so expect slightly worse results on
others. One of the two misses is a photo that does not match the other photos under its name.

### Gender

The gender model was right for 161 of 171 photos (94%) of 28 well-known people in that dataset. Age
and expression were checked by eye only.

## Files

```
app.py               web server and its API
cli.py               terminal version: photo, video, group, learn, add, people, remove, compare
evaluate.py          accuracy measurement
make_samples.py      downloads the dataset and builds samples/
faces/detect.py      Haar and YuNet
faces/recognise.py   alignment and ArcFace
faces/analysis.py    quality, head pose, expression, age, gender
faces/dataset.py     learning from a data set: names, label checks, accuracy
faces/people.py      saved people
faces/engine.py      joins the parts; tracking, manual faces, grouping, face map
web/                 the web app: index.html, css/app.css, js/ (one module per studio)
tests/               automated tests
models/              the neural networks
data/  samples/      made by make_samples.py; not in the repository
```

## Sources

| File | From | Licence |
|---|---|---|
| Haar cascade | included in OpenCV 4 (OpenCV 5 drops it) | Apache 2.0 |
| `face_detection_yunet_2023mar.onnx` | OpenCV Zoo | MIT |
| `arcfaceresnet100-11-int8.onnx` | ONNX Model Zoo | Apache 2.0 |
| `emotion-ferplus-8.onnx` | ONNX Model Zoo | MIT |
| `age_googlenet.onnx`, `gender_googlenet.onnx` | ONNX Model Zoo (Levi and Hassner, Adience) | Apache 2.0 |
| `data/lfw/pairs.parquet` (and `samples/`) | Hugging Face `logasja/lfw` | research dataset; do not republish the photos |

## Privacy

Saved people are kept in `%LOCALAPPDATA%\face-recognition-task3`, outside the project and OneDrive:
names, face numbers, and a 112 x 112 face picture per saved photo. Photos from Organise are not
saved, and a data set is only kept once you press Save. The privacy blur pixelates faces in the view and in saved images. Ask people before saving
their face.

## Limits

- A data set can have up to 3,000 photos at a time. Names in a separate label file (CSV) are not read.
- If most photos in a folder show the wrong person, the app will take that person as the right one.
- LFW photos are mostly well-lit public figures. Expect lower accuracy on profiles, masks, poor
  light, children, and groups the training data under-represents.
- Age and gender estimates are unreliable; do not use them to make decisions about people.
- It cannot tell a live person from a photo of them, so do not use it for security.
- On a busy computer, recognition takes up to about half a second per face.
- The web server is for local use, not public hosting.
