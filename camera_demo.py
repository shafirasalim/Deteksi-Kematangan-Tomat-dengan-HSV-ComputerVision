import cv2
import numpy as np
import json
import os
from collections import deque

# Muat referensi training
if not os.path.exists("models/hsv_references.json"):
    print("models/hsv_references.json tidak ditemukan. Jalankan main.py dulu.")
    exit()

with open("models/hsv_references.json", "r") as f:
    training_data = json.load(f)

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Webcam tidak terdeteksi.")
    exit()

pred_buffer = deque(maxlen=5)
print("Kamera aktif. Arahkan tomat ke kamera. Tekan 'q' untuk keluar.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Preprocessing sama seperti training
    img = cv2.resize(frame, (300, 300))
    blur = cv2.GaussianBlur(img, (5, 5), 0)
    hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)

    # Ekstraksi vektor HSV
    test_vec = np.array([np.mean(hsv[:,:,0]), np.mean(hsv[:,:,1]), np.mean(hsv[:,:,2])])

    # Klasifikasi Euclidean Distance 1-NN
    min_dist = float('inf')
    pred_cls = None
    for cls, vectors in training_data.items():
        for v in vectors:
            dist = np.linalg.norm(test_vec - np.array(v))
            if dist < min_dist:
                min_dist = dist
                pred_cls = cls

    # Stabilisasi prediksi (majority vote 5 frame)
    pred_buffer.append(pred_cls)
    final_pred = max(set(pred_buffer), key=pred_buffer.count)

    # Overlay hasil ke frame
    text_color = (0, 255, 0) if min_dist < 20 else (0, 165, 255)
    cv2.putText(frame, f"Kelas: {final_pred}", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, text_color, 2)
    cv2.putText(frame, f"Dist: {min_dist:.2f}", (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    cv2.imshow("Deteksi Kematangan Tomat", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()