import cv2
import numpy as np
import json
import os
import streamlit as st

# Muat referensi training
MODEL_PATH = "models/hsv_references.json"
if not os.path.exists(MODEL_PATH):
    st.error("File referensi tidak ditemukan. Jalankan `main.py` dulu.")
    st.stop()

with open(MODEL_PATH, "r") as f:
    training_data = json.load(f)

def classify_hsv(test_vec):
    min_dist = float('inf')
    pred_cls = None
    for cls, vectors in training_data.items():
        for v in vectors:
            dist = np.linalg.norm(test_vec - np.array(v))
            if dist < min_dist:
                min_dist = dist
                pred_cls = cls
    return pred_cls, min_dist

def preprocess_image(img):
    img_resized = cv2.resize(img, (300, 300))
    blur = cv2.GaussianBlur(img_resized, (5, 5), 0)
    hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)
    return hsv

st.set_page_config(page_title="Deteksi Kematangan Tomat", layout="wide")
st.title("Sistem Deteksi Kematangan Tomat (HSV + Euclidean Distance)")
st.markdown("Upload gambar atau gunakan kamera untuk mendeteksi tingkat kematangan.")

tab1, tab2 = st.tabs(["Kamera Realtime", "Upload Gambar"])

# TAB 1: Kamera
with tab1:
    st.header("Deteksi via Webcam")
    start_cam = st.button("Mulai Kamera")
    
    if start_cam:
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            st.error("Webcam tidak terdeteksi.")
        else:
            st.success("Kamera aktif. Arahkan tomat ke kamera. Tekan 'q' di jendela kamera untuk berhenti.")
            placeholder = st.empty()
            
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Preprocessing & klasifikasi
                img = cv2.resize(frame, (300, 300))
                blur = cv2.GaussianBlur(img, (5, 5), 0)
                hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)
                test_vec = np.array([np.mean(hsv[:,:,0]), np.mean(hsv[:,:,1]), np.mean(hsv[:,:,2])])
                pred_cls, min_dist = classify_hsv(test_vec)
                
                # Overlay
                text_color = (0, 255, 0) if min_dist < 20 else (0, 165, 255)
                cv2.putText(frame, f"Kelas: {pred_cls}", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, text_color, 2)
                cv2.putText(frame, f"Dist: {min_dist:.2f}", (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                
                placeholder.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), channels="RGB")
                
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
            
            cap.release()
            cv2.destroyAllWindows()

# TAB 2: Upload
with tab2:
    st.header("Upload Gambar untuk Deteksi")
    uploaded_file = st.file_uploader("Pilih gambar tomat (.jpg, .png, .jpeg)", type=["jpg", "jpeg", "png"])
    
    if uploaded_file is not None:
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        
        if img is not None:
            col1, col2 = st.columns([1, 1])
            with col1:
                st.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), caption="Gambar Input", use_column_width=True)
            
            hsv = preprocess_image(img)
            test_vec = np.array([np.mean(hsv[:,:,0]), np.mean(hsv[:,:,1]), np.mean(hsv[:,:,2])])
            pred_cls, min_dist = classify_hsv(test_vec)
            
            with col2:
                st.success("Deteksi Berhasil!")
                st.metric("Kelas Prediksi", pred_cls)