"""Extra facts about a face: photo quality, head pose, expression, age range and gender."""
import math

import cv2
import numpy as np

from .detect import MODELS
from .recognise import session

EMOTIONS = ["Neutral", "Happy", "Surprised", "Sad", "Angry", "Disgusted", "Afraid", "Contempt"]
AGES = ["0-2", "4-6", "8-12", "15-20", "25-32", "38-43", "48-53", "60+"]
GENDERS = ["Male", "Female"]


def pose(points):
    """Rough head angles in degrees from the five landmarks. Yaw: turned left or right;
    pitch: up or down; roll: tilted. Good to about 10 degrees, enough to warn about side views."""
    if points is None:
        return None
    p = np.array(points, np.float32)
    eye_r, eye_l, nose, mouth_r, mouth_l = p
    roll = math.degrees(math.atan2(eye_l[1] - eye_r[1], eye_l[0] - eye_r[0]))
    # Undo the tilt so the eyes are level, then measure where the nose sits.
    turn = cv2.getRotationMatrix2D(tuple(map(float, (eye_r + eye_l) / 2)), roll, 1.0)
    q = np.hstack([p, np.ones((5, 1), np.float32)]) @ turn.T
    eyes, mouth = (q[0] + q[1]) / 2, (q[3] + q[4]) / 2
    span = max(1e-3, np.linalg.norm(q[1] - q[0]))
    yaw = float(np.clip((q[2][0] - eyes[0]) / (span / 2), -1, 1)) * 60
    height = max(1e-3, mouth[1] - eyes[1])
    pitch = float(np.clip(((q[2][1] - eyes[1]) / height - 0.5) * 150, -60, 60))
    return {"yaw": round(yaw, 1), "pitch": round(pitch, 1), "roll": round(roll, 1)}


def quality(aligned, face):
    """0 to 100, with the reasons a face is hard to recognise."""
    grey = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)
    sharp = float(cv2.Laplacian(grey[16:100, 16:96], cv2.CV_64F).var())
    light = float(grey[16:100, 16:96].mean())
    size = float(min(face["box"][2:]))
    angles = face.get("pose")
    parts = {
        "sharpness": min(1.0, sharp / 120),
        "lighting": max(0.0, 1 - max(0.0, abs(light - 128) - 45) / 70),
        "size": min(1.0, max(0.0, (size - 24) / 76)),
        "pose": 1.0 if angles is None else max(0.0, 1 - max(0.0, max(abs(angles["yaw"]), abs(angles["pitch"])) - 15) / 35),
    }
    issues = [text for key, text in (("sharpness", "blurry"), ("lighting", "too dark" if light < 128 else "too bright"),
                                     ("size", "small"), ("pose", "turned away")) if parts[key] < 0.6]
    score = 100 * parts["sharpness"] ** 0.3 * parts["lighting"] ** 0.4 * parts["size"] ** 0.3 * parts["pose"] ** 0.5
    return {"score": round(score), "issues": issues, **{k: round(v, 2) for k, v in parts.items()},
            "pixels": round(size), "brightness": round(light)}


def softmax(values):
    values = np.exp(values - values.max())
    return values / values.sum()


class Attributes:
    """Expression (FER+), age range and gender (Adience). Each part is skipped if its model is missing."""

    def __init__(self):
        def load(name):
            path = MODELS / name
            return session(path) if path.exists() else None
        self.emotion, self.age, self.gender = (load(n) for n in (
            "emotion-ferplus-8.onnx", "age_googlenet.onnx", "gender_googlenet.onnx"))

    @property
    def available(self):
        return {"emotion": self.emotion is not None, "age": self.age is not None, "gender": self.gender is not None}

    @staticmethod
    def square(image, box, margin, size):
        """A square crop centred on the face, repeating edge pixels where it runs off the photo."""
        x, y, w, h = box
        side = max(w, h) * (1 + margin)
        scale = size / max(side, 1)
        matrix = np.float32([[scale, 0, size / 2 - (x + w / 2) * scale], [0, scale, size / 2 - (y + h / 2) * scale]])
        return cv2.warpAffine(image, matrix, (size, size), borderMode=cv2.BORDER_REPLICATE)

    def predict(self, image, face):
        found = {}
        if self.emotion is not None:
            grey = cv2.cvtColor(self.square(image, face["box"], 0.0, 64), cv2.COLOR_BGR2GRAY).astype(np.float32)
            odds = softmax(self.emotion.run(None, {"Input3": grey[None, None]})[0][0])
            found["emotion"] = {EMOTIONS[i]: round(float(p), 3) for i, p in enumerate(odds)}
        if self.age is not None or self.gender is not None:
            crop = self.square(image, face["box"], 0.3, 224).astype(np.float32) - np.float32([104, 117, 123])
            tensor = np.ascontiguousarray(crop.transpose(2, 0, 1)[None])
            if self.age is not None:
                odds = self.age.run(None, {"input": tensor})[0][0]
                found["age"] = {"range": AGES[int(odds.argmax())], "confidence": round(float(odds.max()), 3)}
            if self.gender is not None:
                odds = self.gender.run(None, {"input": tensor})[0][0]
                found["gender"] = {"label": GENDERS[int(odds.argmax())], "confidence": round(float(odds.max()), 3)}
        return found
