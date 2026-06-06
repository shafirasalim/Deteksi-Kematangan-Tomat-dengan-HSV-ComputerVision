import cv2
import os
import numpy as np
import json

TRAIN_DIR = "dataset/train"
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

print("Memulai ekstraksi fitur HSV dari dataset training...\n")
training_data = {}

for cls in os.listdir(TRAIN_DIR):
    cls_path = os.path.join(TRAIN_DIR, cls)
    if not os.path.isdir(cls_path):
        continue

    hsv_vectors = []
    files = [f for f in os.listdir(cls_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    
    if not files:
        print(f"Folder '{cls}' kosong, dilewati.")
        continue

    print(f"Kelas '{cls}': {len(files)} gambar")

    for fname in files:
        img_path = os.path.join(cls_path, fname)
        img = cv2.imread(img_path)
        if img is None:
            print(f"Gagal baca: {fname}")
            continue

        # Preprocessing standar
        img = cv2.resize(img, (300, 300))
        blur = cv2.GaussianBlur(img, (5, 5), 0)
        hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)

        # Ekstraksi rata-rata HSV
        avg_h = float(np.mean(hsv[:, :, 0]))
        avg_s = float(np.mean(hsv[:, :, 1]))
        avg_v = float(np.mean(hsv[:, :, 2]))

        hsv_vectors.append([avg_h, avg_s, avg_v])

    training_data[cls] = hsv_vectors
    print(f"Tersimpan {len(hsv_vectors)} vektor HSV\n")

# Simpan ke JSON
model_path = os.path.join(MODEL_DIR, "hsv_references.json")
with open(model_path, "w", encoding="utf-8") as f:
    json.dump(training_data, f, indent=2)

print(f"Referensi HSV tersimpan di: {model_path}")
