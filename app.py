import os
import time
import cv2
import numpy as np
import pandas as pd
import streamlit as st
from numpy.lib.stride_tricks import sliding_window_view

size = 64   # eye image size (same as the notebook)

st.set_page_config(page_title="Student Attentiveness Monitor", page_icon="👁️", layout="wide")


# ---------- Small helpers to show HTML (the design is in style.css) ----------
def html(text):                       # squeeze spaces so Markdown does not break the HTML
    return " ".join(text.split())

def show(box, text):                  # box = st or an st.empty() placeholder
    box.markdown(html(text), unsafe_allow_html=True)

if os.path.exists("style.css"):
    show(st, "<style>" + open("style.css").read() + "</style>")

show(st, """
<div class="hero">
  <h1>👁️ <span class="grad">AttenSight AI</span></h1>
  <p>A CNN watches the eyes and warns when a student looks drowsy.</p>
  <div class="pipeline">
    <span class="chip">📷 Webcam</span><span class="arrow">→</span>
    <span class="chip">⚫ Grayscale</span><span class="arrow">→</span>
    <span class="chip">🙂 Face</span><span class="arrow">→</span>
    <span class="chip">👁️ Eyes</span><span class="arrow">→</span>
    <span class="chip">🧠 CNN</span><span class="arrow">→</span>
    <span class="chip">🔔 Alert</span>
  </div>
</div>
""")


# ---------- Load the model numbers saved by the notebook ----------
# The app uses only NumPy, so it does NOT need TensorFlow.
if not os.path.exists("eye_weights.npz"):
    st.error("eye_weights.npz not found. Run the notebook first (step 8 saves it).")
    st.stop()

saved = np.load("eye_weights.npz")
if "version" not in saved.files:
    st.error("eye_weights.npz is from an old notebook. Run the new notebook again (step 8).")
    st.stop()
weights = [saved["arr_" + str(i)] for i in range(8)]    # 4 layers x (weights, bias)

# last layer: use the one calibrated on my photos if it exists
head_w, head_b = weights[6], weights[7]
calibrated = os.path.exists("my_head.npz")
if calibrated:
    mine = np.load("my_head.npz")
    head_w, head_b = mine["w"], mine["b"]

# face finder: uses the file next to app.py (or the one inside OpenCV)

if not hasattr(cv2, "CascadeClassifier"):
    st.error("Incorrect OpenCV installation. Reinstall opencv-python-headless.")
    st.stop()
cascade_file = os.path.join(
    cv2.data.haarcascades,
    "haarcascade_frontalface_default.xml"
)
face_detector = cv2.CascadeClassifier(cascade_file)
if face_detector.empty():
    st.error("Could not load Haar Cascade: " + cascade_file)
    st.stop()

# ---------- Sidebar: settings ----------
with st.sidebar:
    st.markdown("### ⚙️ Settings")
    warn_after = st.slider("Drowsy warning after (seconds)", 1, 10, 2)
    mirror = st.toggle("Mirror view (like a selfie)", value=True)
    show_eyes = st.toggle("Show eye boxes", value=True)

    st.markdown("### 🧠 Model")
    st.success("CNN loaded")
    st.info("Calibration: ON" if calibrated else "Calibration: OFF (notebook model)")

    st.markdown("### 💡 Tips")
    st.caption("Light in front of you, not behind. Face the camera, about an arm's length away. "
               "Only one app can use the camera at a time.")


# ---------- Browser camera (works on local host and Streamlit Cloud) ----------
# A deployed Streamlit server cannot access the visitor's physical webcam with
# cv2.VideoCapture(). Live video therefore arrives from the browser over WebRTC.
CAMERA_HELP = ("Allow camera access when your browser asks. If no prompt appears, "
               "click the camera/site-permission icon beside the address bar and allow Camera, "
               "then reload the page. Use HTTPS and close other apps using the camera.")

# ---------- The CNN written with NumPy (same layers as the notebook) ----------
