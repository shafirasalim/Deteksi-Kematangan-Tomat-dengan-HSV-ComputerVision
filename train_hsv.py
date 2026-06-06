import cv2
import os
import numpy as np
import json

# 1. Muat referensi training dari file JSON
# File ini berisi vektor HSV rata-rata dari setiap gambar di dataset training
# Sesuai metodologi paper: penyimpanan dataset warna trainer untuk perbandingan jarak
with open("models/hsv_references.json", "r") as f:
    training_data = json.load(f)

test_dir = "dataset/test"
results = []
correct = 0
total = 0

# Cetak header tabel hasil pengujian
# Format kolom disesuaikan 1:1 dengan Table 3 pada paper acuan
print("Memulai pengujian pada folder test...\n")
print(f"{'No':<4} {'Nama File':<25} {'True Label':<18} {'Prediksi':<18} {'Distance':<10} {'Status'}")
print("-" * 90)

# Loop otomatis membaca setiap subfolder kelas di dataset test
for cls in sorted(os.listdir(test_dir)):
    cls_path = os.path.join(test_dir, cls)
    if not os.path.isdir(cls_path): continue

    # Filter hanya file gambar (menghindari file hidden/system)
    files = [f for f in os.listdir(cls_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    for fname in files:
        img_path = os.path.join(cls_path, fname)
        img = cv2.imread(img_path)
        if img is None: continue

        # Preprocessing: Resize & Gaussian Blur
        # Resize menstandarisasi dimensi array, blur (5x5) meredam noise piksel agar konversi warna lebih stabil
        img = cv2.resize(img, (300, 300))
        blur = cv2.GaussianBlur(img, (5, 5), 0)
        
        # Transformasi Ruang Warna: BGR (default OpenCV) → HSV
        # Inti metodologi paper: mengonversi RGB ke HSV agar informasi warna (Hue) terpisah dari intensitas cahaya (Value)
        hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)

        # Ekstraksi Fitur: Rata-rata nilai Hue, Saturation, Value seluruh piksel
        # Paper menghitung manual sampel 3x3 piksel, kode ini menghitung otomatis seluruh area gambar
        # Hasilnya adalah 1 vektor [H, S, V] yang merepresentasikan warna dominan gambar test
        test_hsv = np.array([np.mean(hsv[:,:,0]), np.mean(hsv[:,:,1]), np.mean(hsv[:,:,2])])

        # Inisialisasi variabel untuk pencarian jarak terdekat
        min_dist = float('inf')
        pred_cls = None

        # Klasifikasi: Hitung Euclidean Distance ke semua vektor training
        # Sesuai kutipan paper: "Based on the euclidean distance count, then summarized with the closest distance"
        for ref_cls, vectors in training_data.items():
            for vec in vectors:
                # np.linalg.norm menghitung jarak Euclidean 3D: ((H_test-H_ref)² + (S_test-S_ref)² + (V_test-V_ref)²)
                dist = np.linalg.norm(test_hsv - np.array(vec))
                
                # Simpan kelas yang memiliki jarak terkecil (Algoritma 1-Nearest Neighbor / 1-NN)
                if dist < min_dist:
                    min_dist = dist
                    pred_cls = ref_cls

        # Evaluasi: Bandingkan prediksi sistem dengan label asli (True Label)
        is_correct = pred_cls == cls
        if is_correct: correct += 1
        total += 1
        status = "Correct" if is_correct else "Wrong"

        # Simpan hasil & cetak baris tabel (format identik Table 3 paper)
        results.append({"file": fname, "true": cls, "pred": pred_cls, "dist": round(min_dist, 3), "status": status})
        print(f"{total:<4} {fname:<25} {cls:<18} {pred_cls:<18} {min_dist:<10.3f} {status}")

# Hitung Akurasi Akhir
# Rumus: (Jumlah Benar / Total Data Test) × 100%
# Sesuai kalkulasi akurasi di Section 3.2 paper (13/15 × 100% = 86.6%)
accuracy = (correct / total * 100) if total > 0 else 0
print("\n" + "="*60)
print(f" TOTAL: {total} gambar | BENAR: {correct} | SALAH: {total-correct}")
print(f"AKURASI: {accuracy:.2f}%")