import os
import time
import threading
from collections import deque

import av
import cv2
import numpy as np
import pandas as pd
import streamlit as st
from numpy.lib.stride_tricks import sliding_window_view
from streamlit_webrtc import webrtc_streamer, WebRtcMode
from streamlit_autorefresh import st_autorefresh

# ---------------- Page setup ----------------
st.set_page_config(
    page_title="Student Attentiveness Monitor",
    page_icon="👁️",
    layout="wide",
)

SIZE = 64
MODEL_FILE = "eye_weights.npz"
CALIBRATION_FILE = "my_head.npz"

# ---------------- Styling/helpers ----------------
def html(text):
    return " ".join(text.split())


def show(box, text):
    box.markdown(html(text), unsafe_allow_html=True)


if os.path.exists("style.css"):
    with open("style.css", "r", encoding="utf-8") as css_file:
        show(st, "<style>" + css_file.read() + "</style>")

show(st, """
<div class="hero">
  <h1>👁️ <span class="grad">AttenSight AI</span></h1>
  <p>A CNN estimates eye state and displays possible drowsiness indicators.</p>
  <div class="pipeline">
    <span class="chip">📷 Browser camera</span><span class="arrow">→</span>
    <span class="chip">⚫ Grayscale</span><span class="arrow">→</span>
    <span class="chip">🙂 Face</span><span class="arrow">→</span>
    <span class="chip">👁️ Eyes</span><span class="arrow">→</span>
    <span class="chip">🧠 CNN</span><span class="arrow">→</span>
    <span class="chip">🔔 Alert</span>
  </div>
</div>
""")

# ---------------- Load model ----------------
if not os.path.exists(MODEL_FILE):
    st.error(f"{MODEL_FILE} was not found. Add the model file to the GitHub repository.")
    st.stop()

try:
    with np.load(MODEL_FILE) as saved:
        if "version" not in saved.files:
            st.error("eye_weights.npz is from an older notebook. Regenerate it using the current notebook.")
            st.stop()
        weights = [saved[f"arr_{i}"] for i in range(8)]
except Exception as exc:
    st.error(f"Could not load {MODEL_FILE}: {exc}")
    st.stop()

head_w, head_b = weights[6], weights[7]
calibrated = os.path.exists(CALIBRATION_FILE)
if calibrated:
    try:
        with np.load(CALIBRATION_FILE) as mine:
            head_w, head_b = mine["w"], mine["b"]
    except Exception as exc:
        st.warning(f"Could not load calibration file; using notebook model. Details: {exc}")
        calibrated = False

# ---------------- OpenCV face detector ----------------
if not hasattr(cv2, "CascadeClassifier") or not hasattr(cv2, "data"):
    st.error(
        "OpenCV is not installed correctly. Keep only opencv-python-headless "
        "in requirements.txt, then reboot the Streamlit app."
    )
    st.stop()

cascade_file = os.path.join(
    cv2.data.haarcascades, "haarcascade_frontalface_default.xml"
)
face_detector = cv2.CascadeClassifier(cascade_file)
if face_detector.empty():
    st.error(f"Could not load the Haar Cascade file: {cascade_file}")
    st.stop()

# ---------------- Sidebar settings ----------------
with st.sidebar:
    st.markdown("### ⚙️ Settings")
    warn_after = st.slider("Drowsy warning after (seconds)", 1, 10, 2)
    mirror = st.toggle("Mirror view (like a selfie)", value=True)
    show_eyes = st.toggle("Show eye boxes", value=True)
    st.markdown("### 🧠 Model")
    st.success("CNN loaded")
    st.info("Calibration: ON" if calibrated else "Calibration: OFF (notebook model)")
    st.markdown("### 💡 Tips")
    st.caption(
        "Allow camera access in your browser. Use good front lighting and face "
        "the camera. WebRTC uses your browser camera, not the cloud server webcam."
    )

# ---------------- CNN ----------------
def conv_relu(x, w, b):
    windows = sliding_window_view(x, (3, 3), axis=(0, 1))
    return np.maximum(np.einsum("hwcij,ijcf->hwf", windows, w) + b, 0)


def max_pool(x):
    h, w, c = x.shape
    x = x[: h // 2 * 2, : w // 2 * 2]
    return x.reshape(h // 2, 2, w // 2, 2, c).max(axis=(1, 3))


def features(eye):
    if eye is None or eye.size == 0:
        raise ValueError("Empty eye crop")
    if eye.ndim == 3:
        eye = cv2.cvtColor(eye, cv2.COLOR_BGR2GRAY)
    x = cv2.resize(eye, (SIZE, SIZE))
    x = cv2.GaussianBlur(x, (3, 3), 0)
    x = cv2.equalizeHist(x)
    x = x.astype("float32").reshape(SIZE, SIZE, 1) / 255.0
    x = max_pool(conv_relu(x, weights[0], weights[1]))
    x = max_pool(conv_relu(x, weights[2], weights[3]))
    return np.maximum(x.reshape(-1) @ weights[4] + weights[5], 0)


def eye_open_chance(eye):
    z = features(eye) @ head_w + head_b
    return float(1.0 / (1.0 + np.exp(-np.clip(np.asarray(z).reshape(-1)[0], -50, 50))))


# ---------------- Face and eye detection ----------------
def find_faces(gray):
    faces = face_detector.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=8, minSize=(60, 60)
    )
    good = [
        (int(x), int(y), int(w), int(h))
        for x, y, w, h in faces
        if gray[y:y + h, x:x + w].std() > 20
    ]
    return sorted(good, key=lambda face: face[0])


def eye_boxes(x, y, w, h):
    side = max(10, int(0.30 * w))
    return [
        (int(x + fx * w - side / 2), int(y + 0.37 * h - side / 2), side)
        for fx in (0.30, 0.70)
    ]


def cut_eyes(gray, x, y, w, h):
    crops = []
    height, width = gray.shape[:2]
    for ex, ey, side in eye_boxes(x, y, w, h):
        x1, y1 = max(ex, 0), max(ey, 0)
        x2, y2 = min(ex + side, width), min(ey + side, height)
        crop = gray[y1:y2, x1:x2]
        if crop.shape[0] < 10 or crop.shape[1] < 10:
            return []
        crops.append(crop)
    return crops


def face_open_chance(gray, x, y, w, h):
    crops = cut_eyes(gray, x, y, w, h)
    if len(crops) != 2:
        return None
    return (eye_open_chance(crops[0]) + eye_open_chance(crops[1])) / 2.0


def draw_face(frame, x, y, w, h, color, label, draw_eyes=True):
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
    if draw_eyes:
        for ex, ey, side in eye_boxes(x, y, w, h):
            cv2.rectangle(frame, (ex, ey), (ex + side, ey + side), color, 1)
    cv2.putText(
        frame, label, (x, max(y - 8, 18)),
        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2
    )


def classify_frame(frame):
    """Return annotated BGR frame and per-frame face results."""
    output = frame.copy()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    results = []
    for index, (x, y, w, h) in enumerate(find_faces(gray), start=1):
        chance = face_open_chance(gray, x, y, w, h)
        if chance is None:
            continue
        state = "OPEN" if chance >= 0.5 else "CLOSED"
        color = (0, 200, 0) if state == "OPEN" else (0, 0, 255)
        draw_face(output, x, y, w, h, color, f"Person {index}: {state}", show_eyes)
        results.append({"id": index, "score": chance, "state": state, "box": (x, y, w, h)})
    return output, results, gray


# ---------------- Dashboard HTML ----------------
CAM_OFF = (
    '<div class="cam-off"><div class="scan"></div><div class="icon">📷</div>'
    '<h3>Camera is off</h3><div class="muted">Press Start webcam and allow browser camera access.</div></div>'
)


def alert_html(kind, message):
    return f'<div class="alert {kind}">{message}</div>'


def ring_html(percent):
    color = "#22C55E" if (percent or 0) >= 70 else "#F59E0B" if (percent or 0) >= 40 else "#EF4444"
    circumference = 2 * 3.1416 * 52
    offset = circumference * (1 - (percent or 0) / 100)
    number = "--" if percent is None else f"{percent}%"
    return (
        f'<div class="ring"><svg width="170" height="170" viewBox="0 0 120 120">'
        f'<circle class="track" cx="60" cy="60" r="52" fill="none" stroke-width="10"/>'
        f'<circle class="bar" cx="60" cy="60" r="52" fill="none" stroke-width="10" '
        f'stroke="{color}" stroke-dasharray="{circumference:.1f}" '
        f'stroke-dashoffset="{offset:.1f}" transform="rotate(-90 60 60)"/>'
        f'<text x="60" y="66" text-anchor="middle" class="ring-num">{number}</text></svg>'
        f'<div class="ring-label">Attention score (recent frames)</div></div>'
    )


def students_html(results, drowsy_ids):
    if not results:
        return '<div class="card muted">No student found yet</div>'
    output = ""
    for result in results:
        is_drowsy = result["id"] in drowsy_ids
        color = "#EF4444" if is_drowsy or result["state"] == "CLOSED" else "#22C55E"
        label = "DROWSY" if is_drowsy else result["state"]
        pct = round(result["score"] * 100)
        output += (
            f'<div class="student"><div class="avatar" style="background:{color}33;color:{color}">'
            f'{result["id"]}</div><div style="flex:1"><div class="s-title">Student '
            f'{result["id"]}<span class="tag" style="color:{color}">{label}</span></div>'
            f'<div class="bar"><span style="width:{pct}%;background:{color}"></span></div></div>'
            f'<div class="s-pct">{pct}%</div></div>'
        )
    return output


def stats_html(fps, light, faces, alerts):
    items = [("⚡", "FPS", fps), ("💡", "Light", light), ("🙂", "Faces", faces), ("🚨", "Alerts", alerts)]
    output = '<div class="stats">'
    for icon, label, value in items:
        output += f'<div class="stat"><div class="v">{icon} {value}</div><div class="l">{label}</div></div>'
    return output + "</div>"


def result_html(name, chance):
    is_open = chance >= 0.5
    color = "#22C55E" if is_open else "#EF4444"
    word = "OPEN" if is_open else "CLOSED"
    pct = round(chance * 100)
    return (
        f'<div class="card result"><div class="avatar" style="background:{color}33;color:{color}">👁</div>'
        f'<div style="flex:1"><div class="s-title">{name}</div>'
        f'<div class="verdict" style="color:{color}">{word}</div>'
        f'<div class="bar"><span style="width:{pct}%;background:{color}"></span></div>'
        f'<div class="muted">Probability of open eyes: {pct}%</div></div></div>'
    )


def classify_photo(frame):
    if frame is None:
        st.error("The image could not be decoded.")
        return False
    annotated, results, _ = classify_frame(frame)
    if not results:
        return False
    col_image, col_result = st.columns([3, 2], gap="large")
    with col_image:
        st.image(annotated, channels="BGR", caption="Detected faces and eye state")
    with col_result:
        show(st, "".join(result_html(f"Person {r['id']}", r["score"]) for r in results))
    return True


# ---------------- Shared WebRTC state ----------------
def make_camera_state():
    return {
        "lock": threading.Lock(),
        "latest_frame": None,
        "history": deque(maxlen=180),
        "events": [],
        "start_time": None,
        "last_frame_time": None,
        "fps": 0.0,
        "frame_count": 0,
        "student_closed_since": {},
        "student_alerted": set(),
        "last_results": [],
        "light": "Unknown",
    }


if "live_camera_state" not in st.session_state:
    st.session_state.live_camera_state = make_camera_state()
if "photo_camera_state" not in st.session_state:
    st.session_state.photo_camera_state = {"lock": threading.Lock(), "latest_frame": None}

live_state = st.session_state.live_camera_state
photo_state = st.session_state.photo_camera_state


def live_video_callback(video_frame):
    frame = video_frame.to_ndarray(format="bgr24")
    if mirror:
        frame = cv2.flip(frame, 1)
    if frame.shape[1] > 640:
        frame = cv2.resize(frame, (640, int(frame.shape[0] * 640 / frame.shape[1])))

    annotated, results, gray = classify_frame(frame)
    now = time.time()

    with live_state["lock"]:
        if live_state["start_time"] is None:
            live_state["start_time"] = now
        if live_state["last_frame_time"] is not None:
            delta = now - live_state["last_frame_time"]
            if delta > 0:
                instant_fps = 1.0 / delta
                live_state["fps"] = instant_fps if live_state["fps"] == 0 else 0.9 * live_state["fps"] + 0.1 * instant_fps
        live_state["last_frame_time"] = now
        live_state["frame_count"] += 1

        drowsy_ids = []
        for result in results:
            sid = result["id"]
            if result["score"] < 0.4:
                live_state["student_closed_since"].setdefault(sid, now)
                if now - live_state["student_closed_since"][sid] >= warn_after:
                    drowsy_ids.append(sid)
                    if sid not in live_state["student_alerted"]:
                        live_state["student_alerted"].add(sid)
                        live_state["events"].append((round(now - live_state["start_time"], 1), sid))
            else:
                live_state["student_closed_since"].pop(sid, None)
                live_state["student_alerted"].discard(sid)

        if results:
            live_state["history"].append(
                (now, sum(r["score"] >= 0.5 for r in results) / len(results))
            )
        live_state["last_results"] = [
            {**r, "state": "DROWSY" if r["id"] in drowsy_ids else r["state"]}
            for r in results
        ]
        brightness = float(gray.mean())
        live_state["light"] = "Too dark" if brightness < 70 else "Too bright" if brightness > 190 else "Good"
        live_state["latest_frame"] = annotated.copy()

        if drowsy_ids:
            banner = "DROWSY: " + ", ".join(map(str, drowsy_ids))
            cv2.putText(annotated, banner, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 255), 2)

    return av.VideoFrame.from_ndarray(annotated, format="bgr24")


def photo_video_callback(video_frame):
    frame = video_frame.to_ndarray(format="bgr24")
    if mirror:
        frame = cv2.flip(frame, 1)
    with photo_state["lock"]:
        photo_state["latest_frame"] = frame.copy()
    return video_frame


# ---------------- Tabs ----------------
tab_live, tab_photo, tab_upload, tab_calibrate = st.tabs(
    ["🎥 Live webcam", "📸 Webcam photo", "🖼️ Upload photo", "🎯 Calibrate"]
)

# Live webcam: browser camera via WebRTC (not cv2.VideoCapture)
with tab_live:
    st.write("Start the browser camera and allow the permission request when prompted.")
    ctx = webrtc_streamer(
        key="attensight-live",
        mode=WebRtcMode.SENDRECV,
        video_frame_callback=live_video_callback,
        media_stream_constraints={"video": True, "audio": False},
        async_processing=True,
    )
    if ctx.state.playing:
        st_autorefresh(interval=1000, key="attensight_live_refresh")
        with live_state["lock"]:
            history = list(live_state["history"])
            results = list(live_state["last_results"])
            events = list(live_state["events"])
            fps = round(live_state["fps"])
            light = live_state["light"]
            start_time = live_state["start_time"]
            drowsy_ids = [r["id"] for r in results if r["state"] == "DROWSY"]
        if history:
            recent = [value for timestamp, value in history if timestamp > time.time() - 60]
            attention = round(100 * sum(recent) / len(recent)) if recent else None
        else:
            attention = None

        c1, c2 = st.columns([1, 2])
        with c1:
            show(st, ring_html(attention))
        with c2:
            if not results:
                show(st, alert_html("none", "🔍 Looking for a face... sit closer and add light."))
            elif drowsy_ids:
                show(st, alert_html("warn", "🚨 Possible drowsiness detected for student(s): " + ", ".join(map(str, drowsy_ids))))
            else:
                show(st, alert_html("ok", "✅ No prolonged eye-closure alert at this time."))
            show(st, students_html(results, drowsy_ids))
            show(st, stats_html(fps, light, len(results), len(events)))

        if start_time:
            st.caption(f"Session duration: {int(time.time() - start_time)} seconds")
        if events:
            st.markdown("**Drowsiness events**")
            st.dataframe(pd.DataFrame(events, columns=["Second", "Student"]), hide_index=True)
        st.caption("Dashboard statistics refresh once per second while the camera is running.")
    else:
        show(st, CAM_OFF)
        show(st, ring_html(None))
        show(st, alert_html("none", "📴 Camera is off. Press START to begin."))

# Webcam photo: browser camera stream; capture the most recent browser frame
with tab_photo:
    st.write("Start the camera below, then press Capture photo.")
    photo_ctx = webrtc_streamer(
        key="attensight-photo",
        mode=WebRtcMode.SENDRECV,
        video_frame_callback=photo_video_callback,
        media_stream_constraints={"video": True, "audio": False},
        async_processing=True,
    )
    if st.button("📸 Capture photo", key="capture_browser_photo"):
        with photo_state["lock"]:
            captured = None if photo_state["latest_frame"] is None else photo_state["latest_frame"].copy()
        if captured is None:
            st.warning("Start the camera and wait for a video frame before capturing.")
        elif not classify_photo(captured):
            st.warning("No face with usable eye crops was found. Improve lighting and face the camera.")

# Upload photo or eye image
with tab_upload:
    uploaded = st.file_uploader("Upload a face photo or a single eye image", type=["png", "jpg", "jpeg"])
    if uploaded is not None:
        data = np.frombuffer(uploaded.getvalue(), np.uint8)
        frame = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if frame is None:
            st.error("This image could not be opened.")
        elif not classify_photo(frame):
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            st.image(gray, caption="Image treated as an eye image", width=240)
            show(st, result_html("Eye image", eye_open_chance(gray)))

# Calibration: upload labelled eye crops; works on Streamlit Cloud's persistent session filesystem only.
with tab_calibrate:
    st.markdown(
        "Upload cropped eye images into the matching categories. Use clear, well-lit images "
        "with both open-eye and closed-eye examples. Calibration files on Streamlit Cloud "
        "may not persist across app rebuilds or restarts."
    )
    open_files = st.file_uploader(
        "Open-eye images", type=["png", "jpg", "jpeg"], accept_multiple_files=True, key="cal_open"
    )
    closed_files = st.file_uploader(
        "Closed-eye images", type=["png", "jpg", "jpeg"], accept_multiple_files=True, key="cal_closed"
    )
    st.caption(f"Open examples: {len(open_files)} | Closed examples: {len(closed_files)}")

    if st.button("Train calibration from uploaded eye images", key="train_calibration"):
        if not open_files or not closed_files:
            st.warning("Upload at least one open-eye image and one closed-eye image.")
        else:
            X, y = [], []
            for files, label in ((closed_files, 0), (open_files, 1)):
                for uploaded_file in files:
                    raw = np.frombuffer(uploaded_file.getvalue(), np.uint8)
                    image = cv2.imdecode(raw, cv2.IMREAD_GRAYSCALE)
                    if image is None:
                        continue
                    X.append(features(image))
                    y.append(label)

            if len(set(y)) < 2:
                st.error("Could not read valid examples from both categories.")
            else:
                X = np.asarray(X, dtype=np.float32)
                y = np.asarray(y, dtype=np.float32).reshape(-1, 1)
                w, b = weights[6].copy(), weights[7].copy()
                for _ in range(300):
                    logits = np.clip(X @ w + b, -50, 50)
                    p = 1.0 / (1.0 + np.exp(-logits))
                    w -= 0.1 * (X.T @ (p - y)) / len(y)
                    b -= 0.1 * float((p - y).mean())
                predictions = (1.0 / (1.0 + np.exp(-np.clip(X @ w + b, -50, 50)))) > 0.5
                accuracy = float((predictions == y).mean())
                np.savez(CALIBRATION_FILE, w=w, b=b)
                st.success(f"Calibration saved. Training-set accuracy: {accuracy * 100:.1f}%. Reload the app to use it.")
                st.warning("Training accuracy is measured on the same images used for training; it is not an independent test score.")

    if calibrated and st.button("Reset calibration", key="reset_calibration"):
        if os.path.exists(CALIBRATION_FILE):
            os.remove(CALIBRATION_FILE)
        st.success("Calibration file removed. Restart the app to use the original notebook model.")

st.caption(
    "This is an experimental visual aid, not a medical or educational assessment. "
    "Eye-state estimates can be wrong; do not use them as the sole basis for decisions."
)
