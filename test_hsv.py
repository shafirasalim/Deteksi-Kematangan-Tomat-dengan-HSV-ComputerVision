import cv2
import os
import numpy as np
import json
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# Muat referensi training
with open("models/hsv_references.json", "r") as f:
    training_data = json.load(f)

test_dir = "dataset/test"
results = []
correct = 0
total = 0

print("Memulai pengujian pada folder test...\n")
print(f"{'No':<4} {'Nama File':<25} {'True Label':<18} {'Prediksi':<18} {'Distance':<10} {'Status'}")
print("-" * 90)

for cls in sorted(os.listdir(test_dir)):
    cls_path = os.path.join(test_dir, cls)
    if not os.path.isdir(cls_path):
        continue

    files = [f for f in os.listdir(cls_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    for fname in files:
        img_path = os.path.join(cls_path, fname)
        img = cv2.imread(img_path)
        if img is None:
            continue

        # Preprocessing sama seperti training
        img = cv2.resize(img, (300, 300))
        blur = cv2.GaussianBlur(img, (5, 5), 0)
        hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)

        # Ekstraksi vektor HSV test
        test_vec = np.array([np.mean(hsv[:,:,0]), np.mean(hsv[:,:,1]), np.mean(hsv[:,:,2])])

        # Klasifikasi Euclidean Distance 1-NN
        min_dist = float('inf')
        pred_cls = None
        for ref_cls, vectors in training_data.items():
            for vec in vectors:
                dist = np.linalg.norm(test_vec - np.array(vec))
                if dist < min_dist:
                    min_dist = dist
                    pred_cls = ref_cls

        # Evaluasi
        is_correct = (pred_cls == cls)
        if is_correct:
            correct += 1
        total += 1
        status = "Correct" if is_correct else "Wrong"

        results.append({"file": fname, "true": cls, "pred": pred_cls, "dist": round(min_dist, 3), "status": status})
        print(f"{total:<4} {fname:<25} {cls:<18} {pred_cls:<18} {min_dist:<10.3f} {status}")

# Hitung akurasi
accuracy = (correct / total * 100) if total > 0 else 0
print("\n" + "="*60)
print(f" TOTAL: {total} gambar | BENAR: {correct} | SALAH: {total-correct}")
print(f" AKURASI: {accuracy:.2f}%")

# Generate confusion matrix
if len(results) > 0:
    y_true = [r["true"] for r in results]
    y_pred = [r["pred"] for r in results]
    labels = sorted(training_data.keys())
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    fig, ax = plt.subplots(figsize=(6, 5))
    disp.plot(ax=ax, cmap='Blues', values_format='d')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    plt.savefig('confusion_matrix.png', dpi=150)
    plt.show()
    print("Confusion matrix saved as 'confusion_matrix.png'")