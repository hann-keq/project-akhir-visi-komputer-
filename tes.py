import os
import threading
import time
import cv2
import numpy as np
import tensorflow as tf
from deepface import DeepFace

# ================== KONFIG ==================
DB_PATH = "G:/tugaskuliah/VisiKomputerProjectAkhir/dataset"
MODEL_NAME = "Facenet512"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

PROTO = os.path.join(BASE_DIR, "models", "deploy.prototxt")
MODEL = os.path.join(BASE_DIR, "models", "res10_300x300_ssd_iter_140000.caffemodel")

FACE_CONFIDENCE = 0.6
DIST_THRESHOLD = 0.15   # makin kecil = makin ketat

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
tf.keras.mixed_precision.set_global_policy("mixed_float16")

# ================== GPU CHECK ==================
gpus = tf.config.list_physical_devices("GPU")
print("Num GPUs Available:", len(gpus))
if gpus:
    tf.config.experimental.set_memory_growth(gpus[0], True)

# ================== FACE DETECTOR ==================
face_net = cv2.dnn.readNetFromCaffe(PROTO, MODEL)

# ================== THREAD CLASS ==================
class FaceRecognizer:
    def __init__(self):
        self.frame = None
        self.results = []
        self.lock = threading.Lock()
        self.latency = 0
        self.running = True

    def run(self):
        while self.running:
            if self.frame is None:
                time.sleep(0.005)
                continue

            frame = self.frame.copy()
            self.frame = None

            h, w = frame.shape[:2]
            blob = cv2.dnn.blobFromImage(
                cv2.resize(frame, (300, 300)),
                1.0,
                (300, 300),
                (104.0, 177.0, 123.0)
            )

            face_net.setInput(blob)
            detections = face_net.forward()

            start = time.time()
            temp_results = []

            for i in range(detections.shape[2]):
                conf = detections[0, 0, i, 2]
                if conf < FACE_CONFIDENCE:
                    continue

                box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
                x1, y1, x2, y2 = box.astype(int)

                face = frame[y1:y2, x1:x2]
                if face.size == 0:
                    continue

                try:
                    res = DeepFace.find(
                        img_path=face,
                        db_path=DB_PATH,
                        model_name=MODEL_NAME,
                        detector_backend="skip",
                        enforce_detection=False,
                        silent=True
                    )

                    if len(res) > 0 and not res[0].empty:
                        best = res[0].iloc[0]
                        if best["distance"] < DIST_THRESHOLD:
                            temp_results.append((x1, y1, x2, y2, best))

                except:
                    pass

            self.latency = (time.time() - start) * 1000
            with self.lock:
                self.results = temp_results


# ================== START ==================
recognizer = FaceRecognizer()
threading.Thread(target=recognizer.run, daemon=True).start()

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

print("START CAMERA")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    if recognizer.frame is None:
        recognizer.frame = frame.copy()

    with recognizer.lock:
        for x1, y1, x2, y2, best in recognizer.results:
            name = os.path.basename(best["identity"]).split(".")[0]
            name = "".join([c for c in name if not c.isdigit()])
            score = round((1 - best["distance"]) * 100)

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                frame,
                f"{name} {score}%",
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

    cv2.putText(
        frame,
        f"Latency: {round(recognizer.latency)} ms",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 255),
        2
    )

    cv2.imshow("Stable Face Recognition", frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
