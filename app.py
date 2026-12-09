import os
import time
import cv2
import numpy as np
import pandas as pd
import streamlit as st
from numpy.lib.stride_tricks import sliding_window_view

size = 64   # eye image size (same as the notebook)

st.title("Student Attentiveness Monitor")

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
if os.path.exists("my_head.npz"):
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


# ---------- Webcam ----------
CAMERA_HELP = ("Could not open the webcam. Close other apps or browser tabs that use the camera "
               "(Zoom, Teams, camera sites), check Windows Settings > Privacy > Camera, then try again.")

# opens the first webcam that works (tries camera 0, 1, 2) and returns it, or None
def open_camera():
    for index in [0, 1, 2]:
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
    return float(1 / (1 + np.exp(-z[0])))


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

# draws the face box and eye boxes
def draw_face(frame, x, y, w, h, color, text):
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
    for (ex, ey, s) in eye_boxes(x, y, w, h):
        cv2.rectangle(frame, (ex, ey), (ex + s, ey + s), color, 1)
    cv2.putText(frame, text, (x, max(y - 8, 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

# Used by the photo tabs: classify every face in a photo. Returns False if no face found.
def classify_photo(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)                 # convert to grayscale
    faces = find_faces(gray)
    if len(faces) == 0:
        return False
    shown = frame.copy()
    for i, (x, y, w, h) in enumerate(faces):
        chance = face_open_chance(gray, x, y, w, h)
        if chance is None:
            continue
        is_open = chance > 0.5
        draw_face(shown, x, y, w, h, (0, 200, 0) if is_open else (0, 0, 255), "Student " + str(i + 1))
        st.write("**Student " + str(i + 1) + ":** " + ("OPEN" if is_open else "CLOSED") +
                 " (probability of open eyes: " + str(round(chance, 2)) + ")")
    st.image(shown, channels="BGR", caption="Detected faces and eyes")
    return True


tab_live, tab_photo, tab_upload, tab_calibrate = st.tabs(
    ["Live webcam", "Webcam photo", "Upload photo", "Calibrate (my photos)"])

# NOTE: the live loop runs until you stop it, so its code is written LAST.

# ---------- Tab 2: take one photo with the webcam ----------
with tab_photo:
    st.write("Click the button. The app takes one photo with your webcam and checks every face.")
    if st.button("Take photo"):
        camera = open_camera()
        if camera is None:
            st.error(CAMERA_HELP)
        else:
            ok, frame = camera.read()
            camera.release()
            if ok and not classify_photo(frame):
                st.warning("No face found. Use more light and sit a bit closer.")

# ---------- Tab 3: upload a face photo or a single eye image ----------
with tab_upload:
    file = st.file_uploader("Upload a face photo or an eye image", type=["png", "jpg", "jpeg"])
    if file is not None:
        frame = cv2.imdecode(np.frombuffer(file.getvalue(), np.uint8), cv2.IMREAD_COLOR)
        if not classify_photo(frame):
            # no face found: treat the picture as one eye image (like the dataset)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            chance = eye_open_chance(gray)
            st.image(gray, caption="Eye image (grayscale)", width=200)
            st.write("Probability of open eye:", round(chance, 2))
            if chance > 0.5:
                st.success("Prediction: OPEN")
            else:
                st.error("Prediction: CLOSED")

# ---------- Tab 4: calibrate the model on my own camera ----------
with tab_calibrate:
    st.write("Webcams look different from the dataset. Save photos of your eyes, then train the "
             "last layer of the model on them. Do it for **open** and for **closed** eyes.")

    for name in ["open", "closed"]:
        folder = "my_photos/" + name
        st.write("Saved", name, "eye photos:", len(os.listdir(folder)) if os.path.isdir(folder) else 0)

    st.subheader("1. Collect photos")
    label = st.radio("My eyes are:", ["open", "closed"], horizontal=True)
    count = st.slider("How many photos", 10, 100, 40)

    if st.button("Start collecting"):
        st.info("Starting in 3 seconds. Look at the camera and keep your eyes " + label + ".")
        time.sleep(3)
        os.makedirs("my_photos/" + label, exist_ok=True)
        camera = open_camera()
        if camera is None:
            st.error(CAMERA_HELP)
        else:
            video_box = st.empty()
            saved_count = 0

            for i in range(count):
                ok, frame = camera.read()
                if not ok:
                    break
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
                time.sleep(0.2)

            camera.release()
            if saved_count > 0:
                st.success("Saved " + str(saved_count) + " eye photos.")
            else:
                st.warning("No face found, so nothing was saved. Use more light and sit a bit closer.")

    st.subheader("2. Train on my photos")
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
            st.success("Done! Accuracy on my photos: " + str(round(accuracy * 100)) + "%. Refresh the page to use it.")

    if os.path.exists("my_head.npz"):
        st.write("Calibration is ON.")
        if st.button("Reset calibration"):
            os.remove("my_head.npz")
            st.success("Calibration removed. Refresh the page.")

# ---------- Tab 1: live webcam ----------
with tab_live:
    st.write("Tick the box to start the webcam. Untick it to stop and see the graph.")
    run = st.checkbox("Start webcam")
    warn_after = st.slider("Drowsy warning when eyes stay closed for (seconds)", 1, 10, 2)

    score_box = st.empty()     # attention score
    warning_box = st.empty()   # warning message
    video_box = st.empty()     # live video

    camera = open_camera() if run else None
    if run and camera is None:
        st.error(CAMERA_HELP)
    elif run:
        start = time.time()
        log = []                              # saves (seconds, fraction of students with open eyes)
        st.session_state["log"] = log         # keep it so we can draw the graph later
        students = []                         # one entry for every person we follow
        student_count = 0

        try:
            while True:
                ok, frame = camera.read()
                if not ok:
                    st.error("The webcam stopped sending pictures.")
                    break
                if frame.shape[1] > 640:                              # smaller picture = faster
                    frame = cv2.resize(frame, (640, int(frame.shape[0] * 640 / frame.shape[1])))
                now = time.time() - start
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)        # convert to grayscale

                # 1. match every face to the student we already follow (nearest one)
                for s in students:
                    s["found"] = False
                for (x, y, w, h) in find_faces(gray):
                    near = [s for s in students if not s["found"] and np.hypot(s["cx"] - (x + w / 2), s["cy"] - (y + h / 2)) < s["w"]]
                    if len(near) > 0:
                        s = min(near, key=lambda s: np.hypot(s["cx"] - (x + w / 2), s["cy"] - (y + h / 2)))
                    else:
                        s = {"id": None, "score": None, "state": "open", "closed_since": None, "seen": 0, "missed": 0}
                        students.append(s)
                    s.update(cx=x + w / 2, cy=y + h / 2, w=w, box=(x, y, w, h), found=True, missed=0)
                    s["seen"] += 1

                    # 2. chance of open eyes, smoothed so it does not flicker
                    chance = face_open_chance(gray, x, y, w, h)
                    if chance is not None:
                        s["score"] = chance if s["score"] is None else 0.6 * s["score"] + 0.4 * chance
                        if s["score"] > 0.6:                          # clearly open
                            s["state"], s["closed_since"] = "open", None
                        elif s["score"] < 0.4 and s["state"] == "open":   # clearly closed
                            s["state"], s["closed_since"] = "closed", now

                    # a face must be seen at least 5 times to count (ignores false faces)
                    if s["seen"] == 5:
                        student_count += 1
                        s["id"] = student_count

                for s in students:
                    if not s["found"]:
                        s["missed"] += 1
                students = [s for s in students if s["missed"] < 15]     # forget students who left

                # 3. draw, warn and save to the log
                shown = [s for s in students if s["id"] is not None and s["found"] and s["score"] is not None]
                drowsy = []
                for s in shown:
                    color = (0, 200, 0) if s["state"] == "open" else (0, 0, 255)
                    text = "Student " + str(s["id"]) + ": " + s["state"] + " " + str(round(s["score"] * 100)) + "%"
                    if s["state"] == "closed" and now - s["closed_since"] >= warn_after:
                        drowsy.append(s["id"])
                        text = "Student " + str(s["id"]) + ": DROWSY"
                    draw_face(frame, *s["box"], color, text)

                if len(shown) > 0:
                    log.append((now, sum(s["state"] == "open" for s in shown) / len(shown)))

                # attention score = % of time eyes were open in the last 60 seconds
                recent = [v for (t, v) in log if t > now - 60]
                if len(recent) > 0:
                    score_box.metric("Attention score (last 60 seconds)", str(round(100 * sum(recent) / len(recent))) + "%")

                if len(shown) == 0:
                    warning_box.info("No face found")
                elif len(drowsy) > 0:
                    warning_box.error("WARNING: Student " + ", ".join(str(d) for d in drowsy) + " looks drowsy!")
                else:
                    warning_box.success("Everyone looks attentive")

                video_box.image(frame, channels="BGR")
        finally:
            camera.release()      # always switch the webcam off

    # after the webcam is stopped: show the graph of the session
    if not run and len(st.session_state.get("log", [])) > 0:
        st.subheader("Session graph")
        df = pd.DataFrame(st.session_state["log"], columns=["seconds", "eyes_open"])
        df["time (every 5 sec)"] = (df["seconds"] // 5 * 5).astype(int)
        graph = df.groupby("time (every 5 sec)")["eyes_open"].mean() * 100
        st.line_chart(graph)
        st.write("Average attention in this session:", round(df["eyes_open"].mean() * 100), "%")
        st.download_button("Download log as CSV", df.to_csv(index=False), "attention_log.csv")
