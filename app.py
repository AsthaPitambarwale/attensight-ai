import base64
import os
import time
import cv2
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from numpy.lib.stride_tricks import sliding_window_view

size = 64   # eye image size (same as the notebook)

st.set_page_config(page_title="Student Attentiveness Monitor", page_icon="👁️", layout="wide")

# True when the app runs online on Render (Render sets this variable)
ON_CLOUD = bool(os.environ.get("RENDER"))


# ---------- Small helpers to show HTML (the design is in style.css) ----------
def html(text):                       # squeeze spaces so Markdown does not break the HTML
    return " ".join(text.split())

def show(box, text):                  # box = st or an st.empty() placeholder
    box.markdown(html(text), unsafe_allow_html=True)

if os.path.exists("style.css"):
    show(st, "<style>" + open("style.css").read() + "</style>")

# stops the grey "stale" flash and the animations that restart every time the panels update
st.markdown("""
<style>
[data-stale="true"], .stale-element { opacity: 1 !important; transition: none !important; }
.ring, .student, .card, .stats, .stat { animation: none !important; }
</style>
""", unsafe_allow_html=True)

show(st, """

<section class="hero">
  <div class="hero-glow"></div>

  <div class="hero-content">
    <div class="eyebrow">
      <span class="pulse"></span>
      NEXT-GEN AI STUDENT MONITORING
    </div>

    <h1>
      <span class="brand">AttenSigth AI</span>
      <br />
      See Beyond Open Eyes.
      <br />
      <span class="gradient-text">Understand Attention.</span>
    </h1>

    <p class="hero-desc">
      An intelligent CNN-powered vision system that
      detects eye states, identifies drowsiness, and
      transforms classroom attentiveness monitoring.
    </p>

    <div class="eye-visual">
      <div class="scan-ring">
        <div class="eye-icon">👁️</div>
        <div class="scan-line"></div>
      </div>
      <span class="visual-label">AI VISION ACTIVE</span>
    </div>

    <div class="workflow">
      <div class="step">📷 <span>Capture</span></div>
      <span class="flow-arrow">→</span>
      <div class="step">🙂 <span>Detect</span></div>
      <span class="flow-arrow">→</span>
      <div class="step">🧠 <span>Analyze</span></div>
      <span class="flow-arrow">→</span>
      <div class="step">👁️ <span>Classify</span></div>
      <span class="flow-arrow">→</span>
      <div class="step">🔔 <span>Alert</span></div>
    </div>

    <div class="hero-footer">
      CNN-BASED EYE CLASSIFICATION
      <span>•</span>
      REAL-TIME MONITORING
      <span>•</span>
      SMART ALERTS
    </div>
  </div>
</section>

<style>
.hero {
  position: relative;
  overflow: hidden;
  isolation: isolate;
  padding: 75px 24px 55px;
  text-align: center;
  border-radius: 26px;
  background: #080F1E;
  color: white;
}

.hero-glow {
  position: absolute;
  z-index: -1;
  width: 550px;
  height: 550px;
  border-radius: 50%;
  background: #0891b2;
  filter: blur(150px);
  opacity: .17;
  top: -250px;
  left: 50%;
  transform: translateX(-50%);
}

.hero-content {
  max-width: 1000px;
  margin: auto;
}

.eyebrow {
  display: inline-flex;
  align-items: center;
  gap: 9px;
  color: #67e8f9;
  border: 1px solid #164e63;
  background: #0c2638;
  border-radius: 30px;
  padding: 9px 16px;
  font-size: 11px;
  letter-spacing: 2px;
}

.pulse {
  width: 8px;
  height: 8px;
  border-radius: 50%;
  background: #22d3ee;
  box-shadow: 0 0 12px #22d3ee;
  animation: blink 1.5s infinite;
}

.hero h1 {
  font-size: clamp(34px, 5vw, 62px);
  line-height: 1.2;
  letter-spacing: -2px;
  margin: 28px 0 18px;
}

.brand {
  color: #fff;
}

.gradient-text {
  background: linear-gradient(
    90deg, #22d3ee, #818cf8, #c084fc
  );
  background-size: 200%;
  color: transparent;
  background-clip: text;
  -webkit-background-clip: text;
  animation: gradient 5s linear infinite;
}

.hero-desc {
  color: #94a3b8;
  font-size: 15px;
  line-height: 1.8;
  max-width: 650px;
  margin: auto;
}

.eye-visual {
  display: flex;
  flex-direction: column;
  align-items: center;
  margin: 36px auto;
  gap: 13px;
}

.scan-ring {
  position: relative;
  display: grid;
  place-items: center;
  width: 115px;
  height: 115px;
  border: 1px solid #22d3ee66;
  border-radius: 50%;
  background: radial-gradient(
    circle, #164e6370, #0c1728
  );
  box-shadow: 0 0 40px #0891b233;
  animation: breathe 3s infinite ease-in-out;
}

.eye-icon {
  font-size: 43px;
}

.scan-line {
  position: absolute;
  width: 80px;
  height: 2px;
  background: #22d3ee;
  box-shadow: 0 0 12px #22d3ee;
  animation: scan 2.5s ease-in-out infinite alternate;
}

.visual-label {
  font-size: 10px;
  color: #67e8f9;
  letter-spacing: 3px;
}

.workflow {
  display: flex;
  justify-content: center;
  align-items: center;
  flex-wrap: wrap;
  gap: 12px;
  margin: 35px auto;
}

.step {
  display: flex;
  align-items: center;
  gap: 8px;
  background: #132237;
  border: 1px solid #263c55;
  padding: 12px 15px;
  border-radius: 12px;
  color: #e2e8f0;
  font-size: 13px;
  transition: .3s;
}

.step:hover {
  border-color: #22d3ee;
  transform: translateY(-5px);
  box-shadow: 0 5px 25px #0891b233;
}

.flow-arrow {
  color: #22d3ee;
}

.hero-footer {
  color: #64748b;
  font-size: 10px;
  letter-spacing: 1.5px;
  display: flex;
  justify-content: center;
  flex-wrap: wrap;
  gap: 12px;
}

.hero-footer span {
  color: #22d3ee;
}

@keyframes blink {
  50% { opacity: .3; }
}

@keyframes breathe {
  50% {
    transform: scale(1.08);
    box-shadow: 0 0 55px #0891b255;
  }
}

@keyframes scan {
  from { transform: translateY(-24px); }
  to { transform: translateY(24px); }
}

@keyframes gradient {
  to { background-position: 200% center; }
}

@media(max-width:600px) {
  .hero { padding: 50px 16px; }
  .workflow { gap: 8px; }
  .flow-arrow { display: none; }
  .step { font-size: 11px; padding: 10px; }
}
</style>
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
cascade_file = "haarcascade_frontalface_alt2.xml"
if not os.path.exists(cascade_file):
    cascade_file = cv2.data.haarcascades + cascade_file
face_detector = cv2.CascadeClassifier(cascade_file)
if face_detector.empty():
    st.error("Could not load the face finder file: " + cascade_file)
    st.stop()

# the camera that runs inside the visitor's browser (see webcam_component/index.html)
browser_camera = components.declare_component(
    "browser_camera", path=os.path.join(os.path.dirname(os.path.abspath(__file__)), "webcam_component"))


# ------------------------------------------------------------
# 1. PREMIUM SIDEBAR CSS
# ------------------------------------------------------------

st.markdown("""
<style>

/* ========== SIDEBAR BACKGROUND ========== */

[data-testid="stSidebar"] {
    background:
        radial-gradient(
            circle at 10% 5%,
            rgba(8, 145, 178, 0.13),
            transparent 32%
        ),
        linear-gradient(
            160deg,
            #0b1424 0%,
            #0d192a 55%,
            #10182b 100%
        );

    border-right: 1px solid rgba(103, 232, 249, 0.12);
}

[data-testid="stSidebar"] > div:first-child {
    padding-top: 1rem;
}

/* Sidebar content width and spacing */

[data-testid="stSidebar"] .block-container {
    padding: 1rem 1rem 2rem 1rem;
}

/* ========== BRAND HEADER ========== */

.glass-brand {
    display: flex;
    align-items: center;
    gap: 13px;
    padding: 15px 12px;
    margin-bottom: 15px;

    background: linear-gradient(
        135deg,
        rgba(34, 211, 238, 0.12),
        rgba(129, 140, 248, 0.08)
    );

    border: 1px solid rgba(103, 232, 249, 0.20);
    border-radius: 16px;

    box-shadow:
        0 8px 25px rgba(0, 0, 0, 0.18),
        inset 0 1px 0 rgba(255, 255, 255, 0.04);

    animation: fadeSlide 0.7s ease both;
}

.brand-icon {
    width: 47px;
    height: 47px;
    min-width: 47px;

    display: flex;
    justify-content: center;
    align-items: center;

    font-size: 25px;
    border-radius: 13px;

    background: linear-gradient(
        135deg,
        #0891b2,
        #6366f1
    );

    box-shadow: 0 0 22px rgba(34, 211, 238, 0.25);
}

.brand-name {
    color: #f0f9ff;
    font-size: 20px;
    font-weight: 800;
    letter-spacing: -0.7px;
    line-height: 1.2;
}

.brand-subtitle {
    color: #67e8f9;
    font-size: 9px;
    letter-spacing: 1.7px;
    margin-top: 5px;
    font-weight: 600;
}

/* ========== LIVE STATUS ========== */

.live-status {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 8px 11px;
    margin: 12px 0 20px;

    background: rgba(16, 185, 129, 0.07);
    border: 1px solid rgba(52, 211, 153, 0.17);
    border-radius: 10px;
}

.live-left {
    display: flex;
    align-items: center;
    gap: 8px;

    color: #a7f3d0;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 1px;
}

.live-indicator {
    width: 7px;
    height: 7px;
    background: #34d399;
    border-radius: 50%;
    box-shadow: 0 0 10px #34d399;

    animation: pulseGlow 2s infinite;
}

.live-label {
    color: #34d399;
    font-size: 9px;
    letter-spacing: 1px;
}

/* ========== SECTION HEADINGS ========== */

.glass-section {
    display: flex;
    align-items: center;
    gap: 10px;

    margin: 20px 0 12px;

    color: #cbd5e1;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 1.5px;
}

.section-index {
    display: flex;
    justify-content: center;
    align-items: center;

    width: 25px;
    height: 24px;

    border-radius: 7px;

    color: #67e8f9;
    background: rgba(8, 145, 178, 0.14);
    border: 1px solid rgba(34, 211, 238, 0.2);

    font-size: 10px;
}

/* ========== GLASS CARDS ========== */

.glass-card {
    padding: 13px;
    margin-bottom: 10px;

    background: rgba(30, 45, 68, 0.55);
    border: 1px solid rgba(148, 163, 184, 0.13);
    border-radius: 13px;

    box-shadow:
        0 5px 18px rgba(0, 0, 0, 0.12),
        inset 0 1px 0 rgba(255, 255, 255, 0.025);

    transition:
        border-color 0.3s ease,
        background 0.3s ease,
        transform 0.3s ease;
}

.glass-card:hover {
    border-color: rgba(34, 211, 238, 0.35);
    background: rgba(30, 55, 78, 0.65);
    transform: translateY(-2px);
}

.card-heading {
    color: #e2e8f0;
    font-size: 12px;
    font-weight: 700;
    margin-bottom: 8px;
}

.card-description {
    color: #94a3b8;
    font-size: 10px;
    line-height: 1.6;
}

/* ========== STREAMLIT WIDGETS ========== */

/* Labels */

[data-testid="stSidebar"] label {
    color: #cbd5e1 !important;
    font-size: 12px !important;
}

/* Slider */

[data-testid="stSidebar"] [data-testid="stSlider"] {
    padding-top: 5px;
    padding-bottom: 5px;
}

/* Radio buttons */

[data-testid="stSidebar"] [data-testid="stRadio"] {
    padding: 5px 0;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label {
    transition: color 0.2s ease;
}

/* Select box */

[data-testid="stSidebar"] [data-baseweb="select"] > div {
    background: rgba(15, 31, 51, 0.85);
    border-color: rgba(103, 232, 249, 0.2);
    border-radius: 10px;
}

/* Toggle spacing */

[data-testid="stSidebar"] [data-testid="stToggle"] {
    padding: 5px 0;
}

/* Dividers */

[data-testid="stSidebar"] hr {
    border-color: rgba(148, 163, 184, 0.13);
    margin: 17px 0;
}

/* ========== MODEL STATUS ========== */

.model-status {
    display: flex;
    justify-content: space-between;
    align-items: center;

    padding: 9px 0;

    border-bottom: 1px solid rgba(148, 163, 184, 0.09);
}

.model-status:last-child {
    border-bottom: none;
}

.model-name {
    color: #94a3b8;
    font-size: 11px;
}

.model-value {
    color: #67e8f9;
    font-size: 10px;
    font-weight: 700;
}

.status-dot {
    display: inline-block;
    width: 6px;
    height: 6px;
    margin-right: 5px;
    border-radius: 50%;
    background: #34d399;
}

/* ========== CAMERA GUIDELINES ========== */

.tips-panel {
    background: linear-gradient(
        135deg,
        rgba(8, 145, 178, 0.11),
        rgba(99, 102, 241, 0.08)
    );

    border: 1px solid rgba(103, 232, 249, 0.15);
    border-radius: 12px;
    padding: 12px;
}

.tip-row {
    display: flex;
    align-items: flex-start;
    gap: 9px;
    padding: 7px 0;

    color: #cbd5e1;
    font-size: 11px;
    line-height: 1.5;
}

.tip-icon {
    font-size: 14px;
}

/* ========== FOOTER ========== */

.sidebar-footer {
    margin-top: 24px;
    padding: 15px 5px 5px;

    border-top: 1px solid rgba(148, 163, 184, 0.12);

    text-align: center;
    color: #64748b;
    font-size: 9px;
    letter-spacing: 1.4px;
}

.sidebar-footer span {
    color: #22d3ee;
}

/* ========== ANIMATIONS ========== */

@keyframes pulseGlow {
    0%, 100% {
        opacity: 1;
        box-shadow: 0 0 8px #34d399;
    }
    50% {
        opacity: 0.5;
        box-shadow: 0 0 2px #34d399;
    }
}

@keyframes fadeSlide {
    from {
        opacity: 0;
        transform: translateY(9px);
    }
    to {
        opacity: 1;
        transform: translateY(0);
    }
}

/* ========== ACCESSIBILITY ========== */

@media (prefers-reduced-motion: reduce) {
    .glass-brand,
    .live-indicator {
        animation: none !important;
    }

    .glass-card {
        transition: none !important;
    }
}

</style>
""", unsafe_allow_html=True)


# ------------------------------------------------------------
# 2. SIDEBAR — BRAND HEADER
# ------------------------------------------------------------

with st.sidebar:

    st.markdown("""
    <div class="glass-brand">
        <div class="brand-icon">👁️</div>
        <div>
            <div class="brand-name">AttenSigth AI</div>
            <div class="brand-subtitle">
                INTELLIGENT VISION SYSTEM
            </div>
        </div>
    </div>

    <div class="live-status">
        <div class="live-left">
            <span class="live-indicator"></span>
            SYSTEM CONTROL CENTER
        </div>
        <span class="live-label">READY</span>
    </div>
    """, unsafe_allow_html=True)


    # --------------------------------------------------------
    # 01 — DETECTION SETTINGS
    # --------------------------------------------------------

    st.markdown("""
    <div class="glass-section">
        <span class="section-index">01</span>
        DETECTION SETTINGS
    </div>
    """, unsafe_allow_html=True)

    warn_after = st.slider(
        "Drowsy warning after (seconds)",
        min_value=1,
        max_value=10,
        value=2,
        step=1,
        help=(
            "Set how long the eyes must remain closed "
            "before a drowsiness warning is triggered."
        ),
        key="warn_after"
    )

    st.markdown(f"""
    <div class="glass-card">
        <div class="card-heading">
            ⏱️ Alert Threshold
        </div>
        <div style="
            font-size:23px;
            font-weight:800;
            color:#67e8f9;
        ">
            {warn_after} <span style="
                font-size:11px;
                color:#94a3b8;
                font-weight:500;
            ">SECONDS</span>
        </div>
        <div class="card-description">
            Continuous eye closure detection threshold
        </div>
    </div>
    """, unsafe_allow_html=True)


        
    # --------------------------------------------------------
    # 02 — CAMERA CONFIGURATION
    # --------------------------------------------------------

    st.markdown("""
    <div class="glass-section">
        <span class="section-index">02</span>
        CAMERA CONFIGURATION
    </div>
    """, unsafe_allow_html=True)

    if ON_CLOUD:

        camera_source = "Browser camera"
        camera_choice = "Auto"

        st.markdown("""
        <div class="glass-card">
            <div class="card-heading">
                🌐 Browser Camera
            </div>
            <div class="card-description">
                Online deployment detected. Browser camera
                is selected automatically. Allow camera
                permission in your browser to start monitoring.
            </div>
        </div>
        """, unsafe_allow_html=True)

    else:

        camera_source = st.radio(
            "Choose camera source",
            ["Browser camera", "Server webcam"],
            index=0,
            key="camera_source",
            help=(
                "Browser camera accesses the user's camera "
                "through their browser. Server webcam accesses "
                "the computer running Streamlit."
            )
        )

        if camera_source == "Server webcam":

            camera_choice = st.selectbox(
                "Camera device",
                ["Auto", "0", "1", "2"],
                index=0,
                key="camera_choice",
                help="Select Auto to find the first working camera."
            )

        else:
            camera_choice = "Auto"


    # --------------------------------------------------------
    # 03 — DISPLAY PREFERENCES
    # --------------------------------------------------------

    st.markdown("""
    <div class="glass-section">
        <span class="section-index">03</span>
        DISPLAY PREFERENCES
    </div>
    """, unsafe_allow_html=True)

    mirror = st.toggle(
        "🪞 Mirror view",
        value=True,
        key="mirror",
        help="Display the camera like a selfie mirror."
    )

    show_eyes = st.toggle(
        "👁️ Show eye boxes",
        value=True,
        key="show_eyes",
        help="Display detected eye bounding boxes."
    )
    # --------------------------------------------------------
    # 04 — NEURAL ENGINE
    # --------------------------------------------------------

    calibration_text = "ACTIVE" if calibrated else "INACTIVE"
    calibration_color = "#34d399" if calibrated else "#fbbf24"

    
    st.markdown(f"""
<div class="glass-section">
    <span class="section-index">04</span>
    NEURAL ENGINE
</div>
<div class="glass-card">
    <div class="card-heading">🧠 Model Information</div>
    <div class="model-status">
        <span class="model-name">Architecture</span>
        <span class="model-value">CNN · NumPy inference</span>
    </div>
    <div class="model-status">
        <span class="model-name">Model Status</span>
        <span class="model-value">
            <span class="status-dot"></span> LOADED
        </span>
    </div>
    <div class="model-status">
        <span class="model-name">Personal Calibration</span>
        <span style="color:{calibration_color};font-size:10px;font-weight:700;">
            {calibration_text}
        </span>
    </div>
</div>
""", unsafe_allow_html=True)


    # --------------------------------------------------------
    # 05 — OPTIMAL CAMERA SETUP
    # --------------------------------------------------------

    st.markdown("""
    <div class="glass-section">
        <span class="section-index">05</span>
        OPTIMAL CAMERA SETUP
    </div>

    <div class="tips-panel">
        <div class="tip-row">
            <span class="tip-icon">☀️</span>
            <span>Keep sufficient light in front of your face.</span>
        </div>
        <div class="tip-row">
            <span class="tip-icon">👤</span>
            <span>Face the camera directly.</span>
        </div>
        <div class="tip-row">
            <span class="tip-icon">📷</span>
            <span>Maintain approximately arm's-length distance.</span>
        </div>
        <div class="tip-row">
            <span class="tip-icon">🔒</span>
            <span>Close other applications that may be using your webcam.</span>
        </div>
    </div>

    <div class="sidebar-footer">
        POWERED BY <span>ATTENSIGTH AI</span><br>
        CNN-BASED EYE STATE MONITORING
    </div>
    """, unsafe_allow_html=True)


# ---------- Server webcam (only works on your own computer) ----------
CAMERA_HELP = ("Could not open the webcam. Close other apps or browser tabs that use the camera "
               "(Zoom, Teams, camera sites), check Windows Settings > Privacy > Camera, then try again. "
               "If this app runs online, choose “Browser camera” in the sidebar.")

# opens the first webcam that works and returns it, or None
def open_camera():
    indexes = [0, 1, 2] if camera_choice == "Auto" else [int(camera_choice)]
    for index in indexes:
        for backend in [cv2.CAP_DSHOW, cv2.CAP_ANY]:      # DSHOW is the most reliable on Windows
            camera = cv2.VideoCapture(index, backend)
            if camera.isOpened():
                for _ in range(5):                         # first frames are often dark, skip them
                    camera.read()
                ok, frame = camera.read()
                if ok:
                    return camera
            camera.release()
    return None


# ---------- The CNN written with NumPy (same layers as the notebook) ----------
def conv_relu(x, w, b):                       # Conv2D (3x3) + ReLU
    windows = sliding_window_view(x, (3, 3), axis=(0, 1))
    return np.maximum(np.einsum("hwcij,ijcf->hwf", windows, w) + b, 0)

def max_pool(x):                              # MaxPooling2D (2x2)
    h, w, c = x.shape
    x = x[: h // 2 * 2, : w // 2 * 2]
    return x.reshape(h // 2, 2, w // 2, 2, c).max(axis=(1, 3))

# CNN up to the last layer: gives 64 numbers that describe the eye
def features(eye):
    x = cv2.resize(eye, (size, size))
    x = cv2.GaussianBlur(x, (3, 3), 0)        # remove camera noise (same as notebook)
    x = cv2.equalizeHist(x)                   # fix brightness / contrast (same as notebook)
    x = x.astype("float32").reshape(size, size, 1) / 255.0
    x = max_pool(conv_relu(x, weights[0], weights[1]))
    x = max_pool(conv_relu(x, weights[2], weights[3]))
    return np.maximum(x.reshape(-1) @ weights[4] + weights[5], 0)

# chance (0 to 1) that one eye image is open
def eye_open_chance(eye):
    z = features(eye) @ head_w + head_b
    return float(1 / (1 + np.exp(-np.clip(z[0], -50, 50))))


# ---------- Face and eye finding ----------
# finds faces; ignores tiny faces and flat areas (blank wall)
# Big pictures (phone photos) are made smaller first (480 pixels wide) because that is much faster.
def find_faces(gray):
    scale = gray.shape[1] / 480 if gray.shape[1] > 480 else 1
    small = cv2.resize(gray, (480, int(gray.shape[0] / scale))) if scale > 1 else gray
    found = face_detector.detectMultiScale(small, 1.1, 8, minSize=(max(24, int(60 / scale)),) * 2)
    faces = [(int(x * scale), int(y * scale), int(w * scale), int(h * scale)) for (x, y, w, h) in found]
    good = [(x, y, w, h) for (x, y, w, h) in faces if gray[y:y + h, x:x + w].std() > 20]
    return sorted(good, key=lambda f: f[0])      # left to right

# the two square boxes around the eyes of a face
def eye_boxes(x, y, w, h):
    side = int(0.30 * w)
    boxes = []
    for fx in (0.30, 0.70):
        boxes.append((int(x + fx * w - side / 2), int(y + 0.37 * h - side / 2), side))
    return boxes

# cuts the eyes out of the gray image (returns [] if an eye is outside the picture)
def cut_eyes(gray, x, y, w, h):
    crops = []
    for (ex, ey, s) in eye_boxes(x, y, w, h):
        crop = gray[max(ey, 0): ey + s, max(ex, 0): ex + s]
        if crop.shape[0] < 10 or crop.shape[1] < 10:
            return []
        crops.append(crop)
    return crops

# chance that a face has open eyes (average of both eyes), or None
def face_open_chance(gray, x, y, w, h):
    crops = cut_eyes(gray, x, y, w, h)
    if len(crops) < 2:
        return None
    return (eye_open_chance(crops[0]) + eye_open_chance(crops[1])) / 2

# draws the face box (and the eye boxes) on the picture
def draw_face(frame, x, y, w, h, color, text, eyes=True):
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
    if eyes:
        for (ex, ey, s) in eye_boxes(x, y, w, h):
            cv2.rectangle(frame, (ex, ey), (ex + s, ey + s), color, 1)
    cv2.putText(frame, text, (x, max(y - 8, 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)


# ---------- Following the students from picture to picture (used by every live mode) ----------
def new_session():
    return {"start": time.time(), "log": [], "events": [], "students": [], "count": 0, "fps": 0.0, "last": None}

# looks at one gray picture, updates every student, returns (students to show, ids that look drowsy)
def update_students(sess, gray, now):
    students = sess["students"]

    # 1. match every face to the student we already follow (nearest one)
    for s in students:
        s["found"] = False
    for (x, y, w, h) in find_faces(gray):
        near = [s for s in students if not s["found"] and np.hypot(s["cx"] - (x + w / 2), s["cy"] - (y + h / 2)) < s["w"]]
        if len(near) > 0:
            s = min(near, key=lambda s: np.hypot(s["cx"] - (x + w / 2), s["cy"] - (y + h / 2)))
        else:
            s = {"id": None, "score": None, "state": "open", "closed_since": None, "seen": 0, "alerted": False, "first": now, "t": now, "base": None, "rel": 1.0}
            students.append(s)
        s.update(cx=x + w / 2, cy=y + h / 2, w=w, box=(x, y, w, h), found=True, last_found=now)
        s["seen"] += 1

        # 2. chance of open eyes, smoothed over time (about 0.15 seconds) so it does not flicker
        chance = face_open_chance(gray, x, y, w, h)
        if chance is not None:
            alpha = min(0.5, 1 - np.exp(-(now - s["t"]) / 0.15))   # never fully trust one picture (slow online camera)
            dt = now - s["t"]
            s["score"] = chance if s["score"] is None else (1 - alpha) * s["score"] + alpha * chance
            s["t"] = now

            # personal baseline = how THIS person's open eyes score on THIS camera
            # (the model was trained on infrared photos, so a normal webcam often gives low scores)
            if s["base"] is None:
                s["base"] = s["score"]
            elif s["score"] > s["base"]:
                s["base"] += 0.3 * (s["score"] - s["base"])                          # rises fast
            else:
                s["base"] -= (s["base"] - s["score"]) * (1 - np.exp(-dt / 120))      # falls very slowly
            s["rel"] = s["score"] / max(s["base"], 0.15)      # 1.0 = as open as usual, 0 = fully closed

            if s["rel"] > 0.75:                               # clearly open
                s["state"], s["closed_since"], s["alerted"] = "open", None, False
            elif s["rel"] < 0.55 and s["state"] == "open":    # clearly closed
                s["state"], s["closed_since"] = "closed", now

        # a face must be seen at least 3 times over 0.6 seconds to count (ignores false faces)
        if s["id"] is None and s["seen"] >= 3 and now - s["first"] >= 0.6:
            sess["count"] += 1
            s["id"] = sess["count"]

    sess["students"] = [s for s in students if now - s["last_found"] <= 3.0]     # forget students who left (3 seconds)

    # 3. who is visible, who is drowsy, save to the log
    shown = [s for s in sess["students"] if s["id"] is not None and s["found"] and s["score"] is not None]
    drowsy = []
    for s in shown:
        if s["state"] == "closed" and s["rel"] < 0.65 and now - s["first"] >= 5 and now - s["closed_since"] >= warn_after:
            drowsy.append(s["id"])
            if not s["alerted"]:                              # count each alert once
                s["alerted"] = True
                sess["events"].append((round(now, 1), s["id"]))
    if len(shown) > 0:
        sess["log"].append((now, sum(s["state"] == "open" for s in shown) / len(shown)))

    # smooth frames-per-second number
    if sess["last"] is not None and now > sess["last"]:
        sess["fps"] = 1 / (now - sess["last"]) if sess["fps"] == 0 else 0.9 * sess["fps"] + 0.1 / (now - sess["last"])
    sess["last"] = now
    return shown, drowsy

# text and color (BGR for OpenCV) of a student
def student_label(s, drowsy):
    if s["id"] in drowsy:
        return (0, 0, 255), "Student " + str(s["id"]) + ": DROWSY"
    if s["state"] == "closed":
        return (0, 0, 255), "Student " + str(s["id"]) + ": closed"
    return (0, 200, 0), "Student " + str(s["id"]) + ": open"


# ---------- HTML pieces for the dashboard ----------
CAM_OFF = ('<div class="cam-off"><div class="scan"></div><div class="icon">📷</div>'
           '<h3>Camera is off</h3><div class="muted">Switch on “Start webcam” to begin</div></div>')
BADGE_LIVE = '<span class="badge live"><span class="dot"></span>LIVE</span>'
BADGE_OFF = '<span class="badge off">● CAMERA OFF</span>'

def alert_html(kind, text):               # kind: ok, warn or none
    return '<div class="alert ' + kind + '">' + text + '</div>'

# animated circle with the attention score (percent = None shows "--")
def ring_html(percent):
    color = "#22C55E" if (percent or 0) >= 70 else "#F59E0B" if (percent or 0) >= 40 else "#EF4444"
    circle = 2 * 3.1416 * 52
    offset = circle * (1 - (percent or 0) / 100)
    number = "--" if percent is None else str(percent) + "%"
    return (f'<div class="ring"><svg width="170" height="170" viewBox="0 0 120 120">'
            f'<circle class="track" cx="60" cy="60" r="52" fill="none" stroke-width="10"/>'
            f'<circle class="bar" cx="60" cy="60" r="52" fill="none" stroke-width="10" stroke="{color}" '
            f'stroke-dasharray="{circle:.1f}" stroke-dashoffset="{offset:.1f}" transform="rotate(-90 60 60)"/>'
            f'<text x="60" y="66" text-anchor="middle" class="ring-num">{number}</text></svg>'
            f'<div class="ring-label">Attention score (last 60 seconds)</div></div>')

def students_html(shown, drowsy):
    if len(shown) == 0:
        return '<div class="card muted">No student found yet</div>'
    out = ""
    for s in shown:
        is_drowsy = s["id"] in drowsy
        color = "#EF4444" if (is_drowsy or s["state"] == "closed") else "#22C55E"
        tag = "DROWSY" if is_drowsy else s["state"].upper()
        css = "student drowsy" if is_drowsy else "student"
        pct = round(min(1, s["rel"]) * 100)
        out += (f'<div class="{css}"><div class="avatar" style="background:{color}33;color:{color}">{s["id"]}</div>'
                f'<div style="flex:1"><div class="s-title">Student {s["id"]}<span class="tag" style="color:{color}">{tag}</span></div>'
                f'<div class="bar"><span style="width:{pct}%;background:{color}"></span></div></div>'
                f'<div class="s-pct">{pct}%</div></div>')
    return out

def stats_html(fps, light, faces, alerts):
    items = [("⚡", "Frames per second", fps), ("💡", "Light", light), ("🙂", "Faces", faces), ("🚨", "Alerts", alerts)]
    out = '<div class="stats">'
    for icon, label, value in items:
        out += f'<div class="stat"><div class="v">{icon} {value}</div><div class="l">{label}</div></div>'
    return out + '</div>'

# the 4 side panels as HTML: (ring, banner, student cards, small stats)
def panel_html(sess, shown, drowsy, gray, now):
    recent = [v for (t, v) in sess["log"] if t > now - 60]
    percent = round(100 * sum(recent) / len(recent)) if len(recent) > 0 else None

    if len(shown) == 0:
        banner = alert_html("none", "🔍 Looking for a face... sit closer and add light")
    elif len(drowsy) > 0:
        banner = alert_html("warn", "🚨 WARNING: Student " + ", ".join(str(d) for d in drowsy) + " looks drowsy!")
    else:
        banner = alert_html("ok", "✅ Everyone looks attentive")

    brightness = gray.mean()
    light = "Too dark" if brightness < 70 else "Too bright" if brightness > 190 else "Good"
    return (ring_html(percent), banner, students_html(shown, drowsy),
            stats_html(round(sess["fps"]), light, len(shown), len(sess["events"])))

# result card used by the photo tabs
def result_html(name, chance):
    is_open = chance > 0.5
    color = "#22C55E" if is_open else "#EF4444"
    word = "OPEN" if is_open else "CLOSED"
    pct = round(chance * 100)
    return (f'<div class="card result"><div class="avatar" style="background:{color}33;color:{color}">👁</div>'
            f'<div style="flex:1"><div class="s-title">{name}</div><div class="verdict" style="color:{color}">{word}</div>'
            f'<div class="bar"><span style="width:{pct}%;background:{color}"></span></div>'
            f'<div class="muted">Probability of open eyes: {pct}%</div></div></div>')

# Used by the photo tabs: classify every face in a photo. Returns False if no face found.
def classify_photo(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)                 # convert to grayscale
    faces = find_faces(gray)
    if len(faces) == 0:
        return False
    shown = frame.copy()
    cards = ""
    for i, (x, y, w, h) in enumerate(faces):
        chance = face_open_chance(gray, x, y, w, h)
        if chance is None:
            continue
        draw_face(shown, x, y, w, h, (0, 200, 0) if chance > 0.5 else (0, 0, 255), "Student " + str(i + 1))
        cards += result_html("Student " + str(i + 1), chance)
    col_image, col_result = st.columns([3, 2], gap="large")
    with col_image:
        st.image(shown, channels="BGR", caption="Detected faces and eyes")
    with col_result:
        show(st, cards)
    return True


tab_live, tab_photo, tab_upload, tab_calibrate = st.tabs(
    ["🎥 Live webcam", "📸 Webcam photo", "🖼️ Upload photo", "🎯 Calibrate (my photos)"])

# NOTE: the live code runs until you stop it, so it is written LAST.

# ---------- Tab 2: take one photo with the webcam ----------
with tab_photo:
    if camera_source == "Browser camera":
        st.write("Switch on the camera, then click the round button to take a photo.")
        if st.toggle("Open the camera", key="photo_camera"):
            photo = st.camera_input("Look at the camera", label_visibility="collapsed")
            if photo is not None:
                frame = cv2.imdecode(np.frombuffer(photo.getvalue(), np.uint8), cv2.IMREAD_COLOR)
                if not classify_photo(frame):
                    st.warning("No face found. Use more light and sit a bit closer.")
    else:
        st.write("Click the button. The app takes one photo with your webcam and checks every face.")
        if st.button("📸 Take photo"):
            with st.spinner("Opening the camera..."):
                camera = open_camera()
            if camera is None:
                st.error(CAMERA_HELP)
            else:
                ok, frame = camera.read()
                camera.release()
                if ok:
                    if mirror:
                        frame = cv2.flip(frame, 1)
                    if not classify_photo(frame):
                        st.warning("No face found. Use more light and sit a bit closer.")

# ---------- Tab 3: upload a face photo or a single eye image ----------
with tab_upload:
    file = st.file_uploader("Upload a face photo or an eye image", type=["png", "jpg", "jpeg"])
    if file is not None:
        frame = cv2.imdecode(np.frombuffer(file.getvalue(), np.uint8), cv2.IMREAD_COLOR)
        if not classify_photo(frame):
            # no face found: treat the picture as one eye image (like the dataset)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            col_image, col_result = st.columns([1, 1], gap="large")
            with col_image:
                st.image(gray, caption="Eye image (grayscale)", width=240)
            with col_result:
                show(st, result_html("Eye image", eye_open_chance(gray)))

# ---------- Tab 4: calibrate the model on my own camera (only on your own computer) ----------
with tab_calibrate:
    if ON_CLOUD or camera_source != "Server webcam":
        st.info("Calibration saves photos on the computer that runs the app, so it needs the "
                "**Server webcam** and only works when you run the app on your own PC. "
                "Online, every visitor shares the same server, so it is switched off.")
    else:
        n_open = len(os.listdir("my_photos/open")) if os.path.isdir("my_photos/open") else 0
        n_closed = len(os.listdir("my_photos/closed")) if os.path.isdir("my_photos/closed") else 0
        c1, c2, c3 = st.columns(3)
        c1.metric("Open eye photos", n_open)
        c2.metric("Closed eye photos", n_closed)
        c3.metric("Calibration", "ON" if calibrated else "OFF")

        show(st, '<div class="card"><b>Why?</b> Webcams look different from the dataset. '
                 'Save photos of your eyes (open and closed), then train the last layer of the model on them.</div>')

        st.markdown("#### 1️⃣ Collect photos")
        label = st.radio("My eyes are:", ["open", "closed"], horizontal=True)
        count = st.slider("How many photos", 10, 100, 40)

        if st.button("Start collecting"):
            countdown = st.empty()
            for n in [3, 2, 1]:
                show(countdown, '<div class="countdown">' + str(n) + '</div>'
                                '<div class="muted" style="text-align:center">Look at the camera and keep your eyes ' + label + '</div>')
                time.sleep(1)
            countdown.empty()

            os.makedirs("my_photos/" + label, exist_ok=True)
            camera = open_camera()
            if camera is None:
                st.error(CAMERA_HELP)
            else:
                video_box = st.empty()
                progress = st.progress(0, text="Collecting photos...")
                saved_count = 0

                for i in range(count):
                    ok, frame = camera.read()
                    if not ok:
                        break
                    if mirror:
                        frame = cv2.flip(frame, 1)
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    faces = find_faces(gray)
                    if len(faces) > 0:
                        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])      # biggest face
                        for eye in cut_eyes(gray, x, y, w, h):
                            eye = cv2.resize(eye, (size, size))
                            cv2.imwrite("my_photos/" + label + "/" + str(int(time.time() * 1000)) + "_" + str(saved_count) + ".png", eye)
                            saved_count += 1
                        draw_face(frame, x, y, w, h, (0, 200, 0), label)
                    video_box.image(frame, channels="BGR")
                    progress.progress((i + 1) / count, text="Collecting photos... " + str(i + 1) + " / " + str(count))
                    time.sleep(0.2)

                camera.release()
                progress.empty()
                if saved_count > 0:
                    st.success("Saved " + str(saved_count) + " eye photos. Reload the page to update the counters.")
                else:
                    st.warning("No face found, so nothing was saved. Use more light and sit a bit closer.")

        st.markdown("#### 2️⃣ Train on my photos")
        if st.button("Train on my photos"):
            X, y = [], []
            for name, value in [("closed", 0), ("open", 1)]:
                folder = "my_photos/" + name
                if os.path.isdir(folder):
                    for file in os.listdir(folder):
                        X.append(features(cv2.imread(os.path.join(folder, file), 0)))
                        y.append(value)

            if len(set(y)) < 2:
                st.warning("Collect both open and closed photos first.")
            else:
                X = np.array(X)
                y = np.array(y).reshape(-1, 1)
                w, b = weights[6].copy(), weights[7].copy()          # start from the notebook model
                for step in range(300):                              # gradient descent
                    p = 1 / (1 + np.exp(-(X @ w + b)))
                    w -= 0.1 * X.T @ (p - y) / len(y)
                    b -= 0.1 * float((p - y).mean())
                accuracy = (((1 / (1 + np.exp(-(X @ w + b)))) > 0.5) == y).mean()
                np.savez("my_head.npz", w=w, b=b)
                st.success("Done! Accuracy on my photos: " + str(round(accuracy * 100)) + "%. Reload the page to use it.")

        if calibrated:
            if st.button("Reset calibration"):
                os.remove("my_head.npz")
                st.success("Calibration removed. Reload the page.")


# ---------- Panels shared by both live modes ----------
IDLE_PANELS = (ring_html(None), alert_html("none", "📴 Camera is off. Switch on <b>Start webcam</b> to begin."), "", "")

def show_panels(boxes, panels):      # boxes = 4 placeholders, panels = (ring, banner, student cards, stats)
    for box, text in zip(boxes, panels):
        show(box, text)


# ---------- Browser camera as a FRAGMENT ----------
# Only this small block reruns for every picture. The side panels are drawn FIRST from the last
# saved result, so they never go blank while the new picture is being processed (that was the glitch).
@st.fragment
def browser_live(run):
    col_video, col_stats = st.columns([3, 2], gap="large")

    # 1. draw the last known panels immediately (same elements every time = no flicker)
    with col_stats:
        panels = (st.session_state.get("panels") if run else None) or IDLE_PANELS
        for part in panels:
            show(st, part)

    # 2. badge + browser camera
    with col_video:
        show(st, BADGE_LIVE if run else BADGE_OFF)
        result = browser_camera(running=run, mirror=mirror,
                                overlay=st.session_state.get("overlay", []),
                                ack=st.session_state.get("last_t", 0),
                                key="browser_camera", default=None)

    if not run:
        st.session_state["was_running"] = False
        st.session_state["overlay"] = []
        st.session_state["panels"] = None
        return

    if not st.session_state.get("was_running"):                   # the camera was just switched on
        st.session_state["sess"] = new_session()
        st.session_state["overlay"] = []
        st.session_state["panels"] = None
        st.session_state["was_running"] = True
        st.rerun(scope="fragment")

    # 3. process the new picture (the panels above stay on screen meanwhile)
    if result and result.get("error"):
        st.error("The browser could not open the camera: " + str(result["error"]) +
                 ". Allow the camera in your browser (lock icon next to the address) and try again.")
    elif result and "image" in result and result["t"] != st.session_state.get("last_t", 0):
        st.session_state["last_t"] = result["t"]                  # mark this picture as handled FIRST
        sess = st.session_state["sess"]
        data = base64.b64decode(result["image"].split(",")[1])
        frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if frame is not None:                                     # skip broken pictures
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            now = time.time() - sess["start"]
            shown, drowsy = update_students(sess, gray, now)

            # boxes that the browser draws on top of the video
            overlay = []
            for s in shown:
                (b, g, r), text = student_label(s, drowsy)
                x, y, w, h = s["box"]
                overlay.append({"x": int(x), "y": int(y), "w": int(w), "h": int(h), "label": text,
                                "color": "#%02X%02X%02X" % (r, g, b),
                                "eyes": [[int(ex), int(ey), int(es)] for (ex, ey, es) in eye_boxes(x, y, w, h)] if show_eyes else []})
            st.session_state["overlay"] = overlay
            st.session_state["panels"] = panel_html(sess, shown, drowsy, gray, now)
        st.rerun(scope="fragment")                                # next run draws the new panels first


# ---------- Tab 1: live webcam ----------
with tab_live:
    run = st.toggle("▶ Start webcam")

    # ===== A. Browser camera (works online) =====
    if camera_source == "Browser camera":
        browser_live(run)

    # ===== B. Server webcam (only on your own computer) - same as before =====
    else:
        col_video, col_stats = st.columns([3, 2], gap="large")
        with col_video:
            badge_box = st.empty()
            video_box = st.empty()
        with col_stats:
            boxes = (st.empty(), st.empty(), st.empty(), st.empty())

        if not run:                  # camera is off: show a calm placeholder
            show(badge_box, BADGE_OFF)
            show(video_box, CAM_OFF)
            show_panels(boxes, IDLE_PANELS)

        camera = open_camera() if run else None
        if run and camera is None:
            st.error(CAMERA_HELP)
        elif run:
            show(badge_box, BADGE_LIVE)
            sess = new_session()
            st.session_state["sess"] = sess           # keep it so we can show the summary later
            last_ui = -1.0

            try:
                while True:
                    ok, frame = camera.read()
                    if not ok:
                        st.error("The webcam stopped sending pictures.")
                        break
                    if mirror:
                        frame = cv2.flip(frame, 1)
                    if frame.shape[1] > 640:                              # smaller picture = faster
                        frame = cv2.resize(frame, (640, int(frame.shape[0] * 640 / frame.shape[1])))
                    now = time.time() - sess["start"]
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)        # convert to grayscale
                    shown, drowsy = update_students(sess, gray, now)

                    for s in shown:
                        color, text = student_label(s, drowsy)
                        draw_face(frame, *s["box"], color, text, show_eyes)
                    video_box.image(frame, channels="BGR")

                    # update the side panel 2 times per second (smooth and light)
                    if now - last_ui >= 0.4:
                        last_ui = now
                        show_panels(boxes, panel_html(sess, shown, drowsy, gray, now))
            finally:
                camera.release()      # always switch the webcam off

    # after the webcam is stopped: show the summary of the session
    sess = st.session_state.get("sess")
    if not run and sess is not None and len(sess["log"]) > 0:
        df = pd.DataFrame(sess["log"], columns=["seconds", "eyes_open"])
        events = sess["events"]
        show(st, "<h3>📊 Session summary</h3>")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Duration", str(int(df["seconds"].max())) + " s")
        m2.metric("Average attention", str(round(df["eyes_open"].mean() * 100)) + "%")
        m3.metric("Drowsy alerts", len(events))
        m4.metric("Students seen", sess["count"])

        step = 1 if df["seconds"].max() < 30 else 5                  # short session = finer graph
        name = "time (every " + str(step) + " sec)"
        df[name] = (df["seconds"] // step * step).astype(int)
        graph = df.groupby(name)["eyes_open"].mean() * 100
        graph = graph.reindex(range(0, int(graph.index.max()) + step, step)).interpolate().bfill().ffill()   # no holes
        graph.index.name = name
        try:
            st.area_chart(graph, color="#7C5CFF")
        except TypeError:                                  # older Streamlit has no color option
            st.area_chart(graph)

        if len(events) > 0:
            st.markdown("**Drowsy alerts**")
            st.dataframe(pd.DataFrame(events, columns=["second", "student"]), hide_index=True)
        st.download_button("⬇️ Download log as CSV", df.to_csv(index=False), "attention_log.csv")
