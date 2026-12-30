"""Face recognition: ArcFace turns a face into 512 numbers; similar faces get similar numbers."""
import os

import cv2
import numpy as np
import onnxruntime

from .detect import MODELS

# Cosine similarity needed to call two faces the same person. Measured by evaluate.py.
SAME = 0.30       # two photos: the same person? Best on 2,200 pairs.
THRESHOLD = 0.40  # naming a face: stricter, as every saved person is another chance of a false match

# Where ArcFace expects the eyes, nose and mouth corners in its 112 x 112 input.
TEMPLATE = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                     [41.5493, 92.3655], [70.7299, 92.2041]], np.float32)


def align(image, face):
    """Rotate, scale and move the face so its landmarks sit on the template."""
    if face["points"] is not None:
        matrix, _ = cv2.estimateAffinePartial2D(np.array(face["points"], np.float32), TEMPLATE, method=cv2.LMEDS)
        if matrix is not None:
            return cv2.warpAffine(image, matrix, (112, 112))
    x, y, w, h = (int(n) for n in face["box"])
    crop = image[max(0, y):max(0, y + h), max(0, x):max(0, x + w)]
    if not crop.size:
        raise ValueError("The face is outside the image.")
    return cv2.resize(crop, (112, 112))


def session(path):
    """Load an ONNX model. Using every core is much slower on CPUs that mix fast and slow cores."""
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = max(1, min(8, (os.cpu_count() or 2) // 2))
    return onnxruntime.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


class Recogniser:
    def __init__(self):
        self.net = session(MODELS / "arcfaceresnet100-11-int8.onnx")

    def embed(self, aligned):
        rgb = cv2.cvtColor(aligned, cv2.COLOR_BGR2RGB).astype(np.float32)
        vector = self.net.run(None, {"data": rgb.transpose(2, 0, 1)[None]})[0][0]
        return vector / np.linalg.norm(vector)


def similarity(a, b):
    """Cosine similarity of two unit vectors: 1 is identical, near 0 is unrelated."""
    return float(np.dot(a, b))
