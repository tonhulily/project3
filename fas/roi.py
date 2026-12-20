"""Face detection (YuNet, 5 landmarks), alignment and cropping of the 4 ROIs."""
import os
import urllib.request

import cv2
import numpy as np

YUNET_URL = ("https://github.com/opencv/opencv_zoo/raw/main/models/"
             "face_detection_yunet/face_detection_yunet_2023mar.onnx")

# right eye, left eye, nose tip, right mouth corner, left mouth corner (112x112 template)
TEMPLATE = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                     [41.5493, 92.3655], [70.7299, 92.2041]], np.float32)

# name -> ((x0, y0, x1, y1) in template space, (out_w, out_h)); sides are multiples of 14
ROIS = {
    "face":  ((-10, -14, 122, 118), (448, 448)),
    "eyes":  ((4, 26, 108, 78), (448, 224)),
    "mouth": ((24, 64, 88, 128), (224, 224)),
    "jaw":   ((4, 96, 108, 148), (448, 224)),
}
ROI_NAMES = tuple(ROIS)

MIN_SCORE = 0.7
MIN_EYE_DIST = 30
DETECT_MAX_SIDE = 640


def load_detector(cache_dir="."):
    path = os.path.join(cache_dir, os.path.basename(YUNET_URL))
    if not os.path.exists(path):
        urllib.request.urlretrieve(YUNET_URL, path)
    return cv2.FaceDetectorYN.create(path, "", (320, 320), MIN_SCORE, 0.3, 50)


def detect_faces(detector, img):
    h, w = img.shape[:2]
    scale = min(1.0, DETECT_MAX_SIDE / max(h, w))
    small = cv2.resize(img, (round(w * scale), round(h * scale))) if scale < 1 else img
    detector.setInputSize((small.shape[1], small.shape[0]))
    _, faces = detector.detect(small)
    if faces is None:
        return []
    faces = sorted(faces, key=lambda f: -f[2] * f[3])
    return [(f[:4] / scale, (f[4:14].reshape(5, 2) / scale).astype(np.float32), float(f[14])) for f in faces]


def detect_largest_face(detector, img):
    faces = detect_faces(detector, img)
    return faces[0] if faces else None


def large_enough(landmarks):
    return np.linalg.norm(landmarks[0] - landmarks[1]) >= MIN_EYE_DIST


def detect_landmarks(detector, img):
    face = detect_largest_face(detector, img)
    if face is None or not large_enough(face[1]):
        return None
    return face[1]


def template_landmarks(img):
    h, w = img.shape[:2]
    return TEMPLATE * np.array([w / 112.0, h / 112.0], np.float32)


def crop_rois(img, landmarks):
    m, _ = cv2.estimateAffinePartial2D(landmarks, TEMPLATE, method=cv2.LMEDS)
    if m is None:
        return None
    m = np.vstack([m, [0, 0, 1]])
    out = {}
    for name, ((x0, y0, x1, y1), (ow, oh)) in ROIS.items():
        sx, sy = ow / (x1 - x0), oh / (y1 - y0)
        s = np.array([[sx, 0, -x0 * sx], [0, sy, -y0 * sy], [0, 0, 1]])
        out[name] = cv2.warpAffine(img, (s @ m)[:2], (ow, oh), flags=cv2.INTER_LINEAR,
                                   borderMode=cv2.BORDER_CONSTANT)
    return out


def sample_video_frames(path, k):
    cap = cv2.VideoCapture(path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if n <= 0:
        while cap.grab():
            n += 1
        cap.release()
        cap = cv2.VideoCapture(path)
    if n <= 0:
        return []
    wanted = set(np.linspace(0.05 * n, 0.95 * n - 1, min(k, n)).astype(int).tolist())
    frames, last = [], max(wanted)
    for i in range(last + 1):
        if not cap.grab():
            break
        if i in wanted:
            ok, f = cap.retrieve()
            if ok:
                frames.append(f)
    cap.release()
    return frames
