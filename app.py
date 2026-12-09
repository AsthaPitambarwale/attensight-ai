import os
import time
import cv2
import numpy as np
import pandas as pd
import streamlit as st
import av
import threading
from streamlit_webrtc import webrtc_streamer, WebRtcMode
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
    camera_choice = st.selectbox("Camera", ["Auto", "0", "1", "2"])
    mirror = st.toggle("Mirror view (like a selfie)", value=True)
    show_eyes = st.toggle("Show eye boxes", value=True)

    st.markdown("### 🧠 Model")
    st.success("CNN loaded")
    st.info("Calibration: ON" if calibrated else "Calibration: OFF (notebook model)")

    st.markdown("### 💡 Tips")
    st.caption("Light in front of you, not behind. Face the camera, about an arm's length away. "
               "Only one app can use the camera at a time.")


# ---------- Webcam ----------
CAMERA_HELP = ("Could not open the webcam. Close other apps or browser tabs that use the camera "
               "(Zoom, Teams, camera sites), check Windows Settings > Privacy > Camera, then try again.")

# Browser camera bridge: Streamlit Cloud cannot access the visitor's local
# webcam through cv2.VideoCapture. WebRTC requests camera permission in the browser.
class _BrowserVideoProcessor:
    def __init__(self):
        self.lock = threading.Lock()
        self.latest_frame = None
        self.frame_number = 0

    def recv(self, video_frame):
        frame = video_frame.to_ndarray(format="bgr24")
        with self.lock:
            self.latest_frame = frame.copy()
            self.frame_number += 1
        return av.VideoFrame.from_ndarray(frame, format="bgr24")


class _BrowserCamera:
    def __init__(self, context):
        self.context = context
        self.last_frame_number = 0

    def read(self):
        # Wait for a fresh frame from the browser instead of reading a server webcam.
        deadline = time.time() + 60
        while time.time() < deadline:
            processor = self.context.video_processor
            if processor is not None:
                with processor.lock:
                    if (processor.latest_frame is not None
                            and processor.frame_number > self.last_frame_number):
                        frame = processor.latest_frame.copy()
                        self.last_frame_number = processor.frame_number
                        return True, frame
            time.sleep(0.03)
        return False, None

    def release(self):
        try:
            self.context.stop()
        except Exception:
            pass


def open_camera():
    # A unique key allows each camera workflow to create its own browser stream.
    if "_browser_camera_key" not in st.session_state:
        st.session_state["_browser_camera_key"] = 0
    st.session_state["_browser_camera_key"] += 1
    key = "attensight_browser_camera_" + str(st.session_state["_browser_camera_key"])

    context = webrtc_streamer(
        key=key,
        mode=WebRtcMode.SENDRECV,
        video_processor_factory=_BrowserVideoProcessor,
        media_stream_constraints={"video": True, "audio": False},
        rtc_configuration={
            "iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]
        },
        async_processing=True,
    )
    # The visitor may need a moment to press Start and grant browser permission.
    return _BrowserCamera(context)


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
def find_faces(gray):
    faces = face_detector.detectMultiScale(gray, 1.1, 8, minSize=(60, 60))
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
        pct = round(s["score"] * 100)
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

# NOTE: the live loop runs until you stop it, so its code is written LAST.

# ---------- Tab 2: take one photo with the webcam ----------
with tab_photo:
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

# ---------- Tab 4: calibrate the model on my own camera ----------
with tab_calibrate:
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

# ---------- Tab 1: live webcam ----------
with tab_live:
    run = st.toggle("▶ Start webcam")

    col_video, col_stats = st.columns([3, 2], gap="large")
    with col_video:
        badge_box = st.empty()       # LIVE badge
        video_box = st.empty()       # live video
    with col_stats:
        ring_box = st.empty()        # attention ring
        alert_box = st.empty()       # warning banner
        students_box = st.empty()    # one card per student
        info_box = st.empty()        # fps, light, faces, alerts

    if not run:                      # camera is off: show a calm placeholder
        show(badge_box, BADGE_OFF)
        show(video_box, CAM_OFF)
        show(ring_box, ring_html(None))
        show(alert_box, alert_html("none", "📴 Camera is off. Switch on <b>Start webcam</b> to begin."))

    camera = open_camera() if run else None
    if run and camera is None:
        st.error(CAMERA_HELP)
    elif run:
        show(badge_box, BADGE_LIVE)
        start = time.time()
        log = []                              # saves (seconds, fraction of students with open eyes)
        events = []                           # saves (seconds, student number) for every drowsy alert
        summary = {"students": 0}
        st.session_state["log"] = log         # keep them so we can show the summary later
        st.session_state["events"] = events
        st.session_state["summary"] = summary
        students = []                         # one entry for every person we follow
        student_count = 0
        last_ui, last_time, fps = -1.0, 0.0, 0.0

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
                now = time.time() - start
                if now > last_time:
                    fps = 1 / (now - last_time) if fps == 0 else 0.9 * fps + 0.1 / (now - last_time)
                last_time = now
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)        # convert to grayscale

                # 1. match every face to the student we already follow (nearest one)
                for s in students:
                    s["found"] = False
                for (x, y, w, h) in find_faces(gray):
                    near = [s for s in students if not s["found"] and np.hypot(s["cx"] - (x + w / 2), s["cy"] - (y + h / 2)) < s["w"]]
                    if len(near) > 0:
                        s = min(near, key=lambda s: np.hypot(s["cx"] - (x + w / 2), s["cy"] - (y + h / 2)))
                    else:
                        s = {"id": None, "score": None, "state": "open", "closed_since": None, "seen": 0, "missed": 0, "alerted": False}
                        students.append(s)
                    s.update(cx=x + w / 2, cy=y + h / 2, w=w, box=(x, y, w, h), found=True, missed=0)
                    s["seen"] += 1

                    # 2. chance of open eyes, smoothed so it does not flicker
                    chance = face_open_chance(gray, x, y, w, h)
                    if chance is not None:
                        s["score"] = chance if s["score"] is None else 0.6 * s["score"] + 0.4 * chance
                        if s["score"] > 0.6:                          # clearly open
                            s["state"], s["closed_since"], s["alerted"] = "open", None, False
                        elif s["score"] < 0.4 and s["state"] == "open":   # clearly closed
                            s["state"], s["closed_since"] = "closed", now

                    # a face must be seen at least 5 times to count (ignores false faces)
                    if s["seen"] == 5:
                        student_count += 1
                        s["id"] = student_count
                        summary["students"] = student_count

                for s in students:
                    if not s["found"]:
                        s["missed"] += 1
                students = [s for s in students if s["missed"] < 15]     # forget students who left

                # 3. draw, warn and save to the log
                shown = [s for s in students if s["id"] is not None and s["found"] and s["score"] is not None]
                drowsy = []
                for s in shown:
                    color = (0, 200, 0) if s["state"] == "open" else (0, 0, 255)
                    text = "Student " + str(s["id"]) + ": " + s["state"]
                    if s["state"] == "closed" and now - s["closed_since"] >= warn_after:
                        drowsy.append(s["id"])
                        text = "Student " + str(s["id"]) + ": DROWSY"
                        if not s["alerted"]:                          # count each alert once
                            s["alerted"] = True
                            events.append((round(now, 1), s["id"]))
                    draw_face(frame, *s["box"], color, text, show_eyes)

                if len(shown) > 0:
                    log.append((now, sum(s["state"] == "open" for s in shown) / len(shown)))

                video_box.image(frame, channels="BGR")

                # update the side panel 2 times per second (smooth and light)
                if now - last_ui >= 0.4:
                    last_ui = now
                    recent = [v for (t, v) in log if t > now - 60]
                    percent = round(100 * sum(recent) / len(recent)) if len(recent) > 0 else None
                    show(ring_box, ring_html(percent))

                    if len(shown) == 0:
                        show(alert_box, alert_html("none", "🔍 Looking for a face... sit closer and add light"))
                    elif len(drowsy) > 0:
                        show(alert_box, alert_html("warn", "🚨 WARNING: Student " + ", ".join(str(d) for d in drowsy) + " looks drowsy!"))
                    else:
                        show(alert_box, alert_html("ok", "✅ Everyone looks attentive"))

                    brightness = gray.mean()
                    light = "Too dark" if brightness < 70 else "Too bright" if brightness > 190 else "Good"
                    show(students_box, students_html(shown, drowsy))
                    show(info_box, stats_html(round(fps), light, len(shown), len(events)))
        finally:
            camera.release()      # always switch the webcam off

    # after the webcam is stopped: show the summary of the session
    if not run and len(st.session_state.get("log", [])) > 0:
        df = pd.DataFrame(st.session_state["log"], columns=["seconds", "eyes_open"])
        events = st.session_state.get("events", [])
        show(st, "<h3>📊 Session summary</h3>")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Duration", str(int(df["seconds"].max())) + " s")
        m2.metric("Average attention", str(round(df["eyes_open"].mean() * 100)) + "%")
        m3.metric("Drowsy alerts", len(events))
        m4.metric("Students seen", st.session_state.get("summary", {}).get("students", 0))

        df["time (every 5 sec)"] = (df["seconds"] // 5 * 5).astype(int)
        graph = df.groupby("time (every 5 sec)")["eyes_open"].mean() * 100
        try:
            st.area_chart(graph, color="#7C5CFF")
        except TypeError:                                  # older Streamlit has no color option
            st.area_chart(graph)

        if len(events) > 0:
            st.markdown("**Drowsy alerts**")
            st.dataframe(pd.DataFrame(events, columns=["second", "student"]), hide_index=True)
        st.download_button("⬇️ Download log as CSV", df.to_csv(index=False), "attention_log.csv")
