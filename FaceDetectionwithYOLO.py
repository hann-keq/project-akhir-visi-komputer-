import os
import time

import cv2
import tensorflow as tf
from deepface import DeepFace
from ultralytics import YOLO

# --- 0. GPU OPTIMIZATION ---
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
gpus = tf.config.experimental.list_physical_devices("GPU")
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
    except RuntimeError as e:
        print(f"GPU Config Error: {e}")

# --- 1. CONFIGURATION ---
DATASET_PATH = "G:\\tugaskuliah\\VisiKomputerProjectAkhir\\dataset"
YOLO_MODEL_PATH = "G:\\tugaskuliah\\VisiKomputerProjectAkhir\\yolov8n-face.pt"

print("Menyiapkan YOLOv8-Face...")
detector = YOLO(YOLO_MODEL_PATH).to("cuda")

# --- 2. CAMERA SETUP ---
cap = cv2.VideoCapture(1, cv2.CAP_DSHOW)  # Tambahkan CAP_DSHOW agar stabil
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

absensi_tercatat = {}
print("\n" + "=" * 50)
print("SISTEM PRESENSI AKTIF")
print("=" * 50)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # Deteksi Multi-Face dengan Tracking
    results = detector.track(
        frame, persist=True, device=0, imgsz=640, conf=0.4, verbose=False
    )

    if results[0].boxes.id is not None:
        boxes = results[0].boxes.xyxy.cpu().numpy()
        ids = results[0].boxes.id.cpu().numpy().astype(int)

        # LOG: Jumlah Deteksi
        print(f"DEBUG: Terdeteksi {len(ids)} wajah di kamera.")

        for box, track_id in zip(boxes, ids):
            x1, y1, x2, y2 = map(int, box)

            if track_id not in absensi_tercatat:
                face_crop = frame[max(0, y1) : y2, max(0, x1) : x2]

                if face_crop.size > 0:
                    try:
                        start_time = time.time()

                        # PERBAIKAN: detector_backend='skip' karena sudah di-crop YOLO
                        dfs = DeepFace.find(
                            img_path=face_crop,
                            db_path=DATASET_PATH,
                            model_name="Facenet",
                            distance_metric="cosine",
                            detector_backend="skip",  # JANGAN 'false'
                            enforce_detection=False,
                            silent=True,
                        )

                        calc_time = (time.time() - start_time) * 1000  # dalam ms

                        if len(dfs) > 0 and not dfs[0].empty:
                            res = dfs[0].iloc[0]
                            dist = res[
                                "distance"
                            ]  # Skor jarak (semakin kecil semakin mirip)
                            full_path = res["identity"]
                            nama_mhs = os.path.basename(os.path.dirname(full_path))

                            # Threshold Cosine biasanya 0.40
                            if dist < 0.40:
                                absensi_tercatat[track_id] = nama_mhs
                                print(
                                    f"✅ MATCH: {nama_mhs} | Distance: {dist:.4f} | Speed: {calc_time:.2f}ms"
                                )
                            else:
                                print(
                                    f"⚠️ LOW CONFIDENCE: Mirip {nama_mhs} tapi Jarak {dist:.4f} > 0.40"
                                )
                        else:
                            print(
                                f"❌ UNKNOWN: Wajah tidak terdaftar di dataset. | Speed: {calc_time:.2f}ms"
                            )
                            absensi_tercatat[track_id] = "Unknown"

                    except Exception as e:
                        print(f"Error Recognition: {e}")
                        continue

            # Visualisasi di Window
            label = absensi_tercatat.get(track_id, "Scanning...")
            color = (0, 255, 0) if label != "Unknown" else (0, 0, 255)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                frame,
                f"ID:{track_id} {label}",
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                2,
            )

    cv2.imshow("Sistem Presensi Kampus", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
