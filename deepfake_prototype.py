
import cv2
import streamlit as st
import numpy as np
from PIL import Image
import io
import exifread
import tempfile
import os
import matplotlib.pyplot as plt


st.set_page_config(page_title="Deepfake Forensics Prototype", layout="centered")

# Load OpenCV Haarcascade face detector
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

# ---------------------- Utilities ----------------------

def read_image(file) -> np.ndarray:
    img = Image.open(file).convert('RGB')
    return np.array(img)

def read_exif(file) -> dict:
    try:
        file.seek(0)
        tags = exifread.process_file(file, details=False)
        return {k: str(v) for k, v in tags.items()}
    except Exception:
        return {}

def extract_face(image: np.ndarray):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5)

    if len(faces) == 0:
        return None, None

    x, y, w, h = faces[0]
    face = image[y:y+h, x:x+w].copy()
    return face, (x, y, x+w, y+h)

# Heuristic 1: EXIF score
def exif_score(exif_dict: dict) -> float:
    if not exif_dict:
        return 0.0
    score = sum(tag in exif_dict for tag in [
        'Image Model', 'EXIF DateTimeOriginal', 'EXIF LensMake', 'EXIF LensModel', 'EXIF FNumber'
    ])
    return min(1.0, score / 5.0)

# Heuristic 2: Laplacian variance
def laplacian_variance_gray(img: np.ndarray) -> float:
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    return cv2.Laplacian(gray, cv2.CV_64F).var()

# Heuristic 3: Boundary artifact
def face_boundary_artifact_score(face: np.ndarray, bbox) -> float:
    gray = cv2.cvtColor(face, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 100, 200)
    edge_ratio = edges.sum() / (edges.size * 255 + 1e-9)
    return float(np.clip(edge_ratio * 20.0, 0.0, 1.0))

# Heuristic 4: Color anomaly
def color_channel_anomaly(face: np.ndarray) -> float:
    r, g, b = face[:,:,0].mean(), face[:,:,1].mean(), face[:,:,2].mean()
    diffs = [abs(r-g), abs(r-b), abs(g-b)]
    return float(np.clip((np.mean(diffs) / 50.0), 0.0, 1.0))

# Heuristic 5: Eye reflection
def eye_reflection_score(face: np.ndarray) -> float:
    h, _, _ = face.shape
    gray = cv2.cvtColor(face, cv2.COLOR_RGB2GRAY)
    top = gray[:h//2, :]
    if top.max() - top.mean() > 60:
        return 1.0
    return 0.0

# Aggregate
def aggregate_scores(exif_s, lap_var, boundary_s, color_s, eye_s):
    lap_norm = float(np.clip((lap_var - 50.0) / (1500.0 - 50.0), 0.0, 1.0))
    weights = {'exif':0.25, 'lap':0.30, 'boundary':0.20, 'color':0.15, 'eye':0.10}

    combined = (exif_s * weights['exif'] +
                lap_norm * weights['lap'] +
                (1.0 - boundary_s) * weights['boundary'] +
                (1.0 - color_s) * weights['color'] +
                eye_s * weights['eye'])

    trust = float(np.clip(combined * 100.0, 0.0, 100.0))
    details = {
        'exif_score': round(exif_s,3),
        'lap_variance': round(lap_var,3),
        'lap_trust': round(lap_norm,3),
        'boundary_score': round(boundary_s,3),
        'color_score': round(color_s,3),
        'eye_score': round(eye_s,3),
        'final_trust_percent': round(trust,2)
    }
    return trust, details

def show_image(img: np.ndarray, caption=None):
    fig, ax = plt.subplots(figsize=(3,3))
    ax.imshow(img.astype(np.uint8))
    ax.axis('off')
    if caption: ax.set_title(caption)
    st.pyplot(fig)

# ---------------------- Streamlit UI ----------------------
st.title("Deepfake Forensics — Hackathon Prototype 🌐🔎")

mode = st.radio("Input type", ['Image', 'Video'])

if mode == 'Image':
    uploaded = st.file_uploader('Upload an image', type=['png','jpg','jpeg'])
    if uploaded:
        img = read_image(io.BytesIO(uploaded.read()))
        exif = read_exif(io.BytesIO(uploaded.read()))

        st.subheader('Original Image')
        show_image(img)

        face, bbox = extract_face(img)
        if face is None:
            st.warning("No face detected.")
        else:
            st.subheader("Detected Face")
            show_image(face)

            st.write("Running heuristics...")
            trust, details = aggregate_scores(
                exif_score(exif),
                laplacian_variance_gray(face),
                face_boundary_artifact_score(face, bbox),
                color_channel_anomaly(face),
                eye_reflection_score(face)
            )

            st.metric('Trust Score (0-100)', f"{details['final_trust_percent']}")
            st.write("Label:", '*SUSPICIOUS*' if trust < 50 else '*LIKELY REAL*')
            st.json(details)

# ---- Footer ----
st.markdown("---")
st.write("Prototype notes: heuristic-based deepfake forensics. You can integrate pretrained ML models for real detection.")
