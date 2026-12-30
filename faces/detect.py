"""Face detection: Haar cascade (classic) and YuNet (deep learning)."""
import os
from pathlib import Path

os.environ.setdefault("OPENCV_IO_MAX_IMAGE_PIXELS", str(50_000_000))
import cv2
import numpy as np

MODELS = Path(__file__).resolve().parent.parent / "models"
DETECTORS = ("yunet", "haar")


def decode(data):
    """Turn the bytes of a photo into an image. Photo rotation (EXIF) is applied."""
    try:
        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    except cv2.error:
        image = None
    if image is None:
        raise ValueError("That file is not an image this app can read.")
    return image


def shrink(image, longest):
    """Make the longest side at most `longest` pixels. Returns the image and the scale used."""
    scale = min(1.0, longest / max(image.shape[:2]))
    if scale == 1.0:
        return image, 1.0
    size = [max(1, round(n * scale)) for n in image.shape[1::-1]]
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA), scale


class Detector:
    """Each face found is {"box": [x, y, w, h], "points": 5 landmarks or None, "confidence"}."""

    def __init__(self):
        self.haar = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        # Read the bytes ourselves so that any folder name works.
        model = np.frombuffer((MODELS / "face_detection_yunet_2023mar.onnx").read_bytes(), np.uint8)
        self.net = cv2.FaceDetectorYN.create("onnx", model, np.empty(0, np.uint8), (320, 320), 0.7, 0.3, 5000)

    def find(self, image, method="yunet"):
        if method == "haar":
            return self._haar(image)
        # YuNet can miss faces that fill the photo, so look again at a smaller size.
        for longest in (1280, 320):
            faces = self._yunet(image, longest)
            if faces:
                return faces
        return []

    def _haar(self, image):
        small, scale = shrink(image, 1280)
        grey = cv2.equalizeHist(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
        boxes = self.haar.detectMultiScale(grey, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
        return [{"box": [float(n) / scale for n in box], "points": None, "confidence": None} for box in boxes]

    def _yunet(self, image, longest):
        small, scale = shrink(image, longest)
        height, width = small.shape[:2]
        if min(height, width) < 64:  # YuNet gives nonsense on images only a few pixels wide
            small = cv2.copyMakeBorder(small, 0, max(0, 64 - height), 0, max(0, 64 - width), cv2.BORDER_CONSTANT)
        self.net.setInputSize(small.shape[1::-1])
        rows = self.net.detect(small)[1]
        rows = [] if rows is None else [r for r in rows if np.isfinite(r).all() and r[2] >= 1 and r[3] >= 1
                                        and 0 <= r[0] + r[2] / 2 <= width and 0 <= r[1] + r[3] / 2 <= height]
        return [{"box": (row[:4] / scale).tolist(), "points": (row[4:14] / scale).reshape(5, 2).tolist(),
                 "confidence": float(row[14])} for row in rows]

    def landmarks(self, image, box):
        """Find eyes, nose and mouth corners for a face that Haar found."""
        x, y, w, h = box
        pad = 0.4 * max(w, h)
        left, top = max(0, int(x - pad)), max(0, int(y - pad))
        crop = image[top:int(y + h + pad), left:int(x + w + pad)]
        found = self._yunet(crop, 320) if crop.size else []
        centre = np.array([x + w / 2 - left, y + h / 2 - top])
        off = lambda f: np.linalg.norm(np.array(f["box"][:2]) + np.array(f["box"][2:]) / 2 - centre)
        best = min(found, key=off, default=None)
        if best is None or off(best) > 0.5 * max(w, h):
            return None
        return (np.array(best["points"]) + [left, top]).tolist()
