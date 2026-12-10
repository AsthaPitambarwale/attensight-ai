# AttenSight AI - Monitor System

A small CNN decides if an eye is **open** or **closed**. A Streamlit web app uses it with your webcam to
warn when a student looks **drowsy**, show an **attention score**, and draw a **graph** of the session.

## Files

```
student_attentiveness/
├── mrlEyes_2018_01/                 <- dataset
├── student_attentiveness.ipynb      <- training + testing
├── app.py                           <- Streamlit web app
├── haarcascade_frontalface_alt2.xml <- face finder file (keep it next to app.py)
├── style.css                        <- the design and animations (keep it next to app.py)
├── webcam_component/index.html      <- the browser camera used online (keep this folder!)
├── requirements.txt                 <- packages for the web app (used by Render)
├── requirements-notebook.txt        <- packages for the notebook (TensorFlow etc.)
├── render.yaml                      <- Render deployment settings
├── .streamlit/config.toml           <- dark theme (copy this hidden folder too)
├── requirements.txt
├── eye_model.keras                  <- created by the notebook (step 8)
├── eye_weights.npz                  <- created by the notebook (step 8), used by the app
├── my_photos/                       <- created by the app (Calibrate tab)
└── my_head.npz                      <- created by the app (Calibrate tab)
```

## How to run

1. Install once: `pip install -r requirements-notebook.txt`
2. Open `student_attentiveness.ipynb` and click **Run All**.
   It trains, tests, and saves `eye_model.keras` and `eye_weights.npz`.
   (TensorFlow is needed only in the notebook. The app does not use it.)
3. Open a terminal **in the project folder** (where `app.py` is) and start the app: `python -m streamlit run app.py`
4. The browser opens at `http://localhost:8501`. Press Ctrl + C in the terminal to stop.

If you ran an older notebook, run the new one again. The app needs the new `eye_weights.npz`.

## The app (website style dashboard)

The design lives in `style.css`. The app still works if you delete it, only plain.
Copy the hidden folder `.streamlit` into your project as well. It gives the dark theme.

**Sidebar (settings):** drowsy warning seconds, camera source (Server webcam = fastest on your PC, Browser camera = also works online), camera number, mirror view,
show eye boxes, model status (calibration ON or OFF) and tips.

| Tab | What it does |
|---|---|
| **Live webcam** | Live video with a LIVE badge, animated attention ring, warning banner, one card per student, fps / light / faces / alerts |
| **Webcam photo** | Click **Take photo**: one webcam photo, with a result card for every face |
| **Upload photo** | Upload a face photo (or a single eye image like the dataset) |
| **Calibrate** | Collect your eye photos (3-2-1 countdown and progress bar) and train the last layer on them |

### Using the live webcam
1. Switch on **Start webcam**. Every face gets a box and two small eye boxes.
   Green = open, red = closed, **DROWSY** = closed longer than the sidebar time.
2. The **attention ring** shows the % of time students had open eyes in the last 60 seconds.
3. The banner turns red and pulses when a student looks drowsy.
4. The **Light** box tells you if the room is too dark or too bright.
5. Switch it off to stop. A **Session summary** appears: duration, average attention, number of drowsy
   alerts, students seen, an area graph, a table of the alerts and a CSV download.

How it stays steady:
- Results are smoothed over a few frames, so the label does not flicker.
- A face must be seen several times before it counts, so random false faces are ignored.
- Each student is followed from frame to frame, so "Student 1" stays Student 1.

For best results: good light in front of you (not behind), face the camera, keep your face about
an arm's length away, and keep eyes visible (no hair or glare on glasses).

This works when you run the app on your own computer, because it opens that computer's webcam.

### Making it match your camera (Calibrate tab)
The dataset is infrared eye photos, so a normal webcam looks different. Fix it in 2 minutes:
1. Choose **open**, click **Start collecting**, look at the camera.
2. Choose **closed**, click **Start collecting**, keep your eyes closed.
3. Click **Train on my photos**, then reload the page. "Calibration is ON" appears.
4. Use **Reset calibration** to go back to the original model.

Collect in different light (day, lamp) for better results. You can also run the notebook again:
step 4b adds everything in `my_photos` to the training data.

## What is inside the model (for your report)
1. Eye image → grayscale → 64 x 64 → light blur (removes noise) → equalize (fixes brightness and contrast).
2. Training adds random flip, rotation, zoom, contrast and noise, so the model copes with different cameras.
3. CNN: 2 x (Conv2D + MaxPooling) → Flatten → Dense → Dropout → Dense (sigmoid).
4. Test people are never used for training, so the test score is honest.

Results from my test runs (yours will differ a little):
- Held-out people, dataset images: about 90 to 95%.
- Simulated "other camera" images (darker, blurred, noisy, shifted): about 83% with this version
  against about 65% for a model without equalization and augmentation. This is a simulation,
  not a real webcam test.

## Deploy on Render (online)

The camera runs **in the visitor's browser**, so it works online. (The "Server webcam" only exists on your own PC.)

1. Push the project to GitHub (see "Dataset and GitHub" below). Make sure these are in the repository:
   `app.py`, `style.css`, `eye_weights.npz` (your own file, made by the notebook), `haarcascade_frontalface_alt2.xml`,
   the folder `webcam_component`, the folder `.streamlit`, `requirements.txt` and `render.yaml`.
2. On render.com choose **New + → Web Service**, connect the repository and use:
   - Build command: `pip install -r requirements.txt`
   - Start command: `streamlit run app.py --server.port $PORT --server.address 0.0.0.0 --server.headless true`
   - Environment variable: `PYTHON_VERSION` = `3.12.8`
   (Or choose **New + → Blueprint**. Render then reads `render.yaml` and fills this in for you.)
3. Open the Render link. Click **Start webcam** and press **Allow** when the browser asks for the camera.
   The link starts with `https`, which browsers need for camera access.

What works online:
- Live webcam, drowsy alerts, attention ring, session summary and CSV, Webcam photo, Upload photo.
- **Calibrate is switched off online**, because every visitor would share the same server folder
  (and photos of people must not be stored there). Calibrate on your own PC if you want.

Speed: online the app processes about 1 picture per second (more on a paid Render plan, or on your own PC).
That is enough for drowsiness (seconds), but too slow to see single blinks.
On Render's free plan the app sleeps when nobody uses it and takes about a minute to wake up.
Pictures are processed in memory and are not saved.

## Dataset and GitHub

The dataset (about 85,000 images) is too big for GitHub, so it is **not** uploaded.
The `.gitignore` file keeps it, your personal `my_photos` folder and other clutter out of the repository.

To use the project after cloning it:
1. Download the **MRL Eye Dataset** (official page: `mrl.cs.vsb.cz/eyedataset`, or a copy on Kaggle).
   Check its terms of use.
2. Unzip it so the folder `mrlEyes_2018_01` (with `s0001`, `s0002`, ...) sits next to the notebook.
3. Run the notebook, then start the app.

Small files that ARE uploaded: the notebook, `app.py`, `style.css`, the face finder xml,
and `eye_weights.npz` (about 1.6 MB), so the app can run without training.

## Troubleshooting

| Problem | Fix |
|---|---|
| `eye_weights.npz not found` or "old notebook" message | Run the new notebook (step 8) |
| Page stays on "Running ..." / loads very slowly | Close old browser tabs and old terminals running Streamlit (Ctrl + C), then start again from the project folder. Make sure `haarcascade_frontalface_alt2.xml` is next to `app.py`. The first start can take about 30 seconds while libraries load |
| Online: "The browser could not open the camera" | Click the lock icon next to the address, allow the camera, reload. Close other apps that use the camera |
| Online: upload gives a 403 error | Add `--server.enableXsrfProtection false` to the start command |
| Webcam does not start / "Could not open the webcam" | Only ONE program can use the camera at a time. Close Zoom / Teams and any browser tab with a camera icon or red dot on it. Then try again. The app tries cameras 0, 1 and 2 by itself. Windows: Settings → Privacy → Camera → allow desktop apps |
| "No face found" | More light in front of you, sit a bit closer, look at the camera |
| Open / closed is often wrong | Use the **Calibrate** tab |
| Page looks plain or light | Copy `style.css` and the hidden `.streamlit` folder next to `app.py`, then restart |
| Error about `st.toggle` | Update Streamlit: `pip install -U streamlit` (needs version 1.26 or newer) |
| Warning comes too early or too late | Change the slider (seconds) |
| MemoryError in the notebook | Lower `400` to `200` in step 2 |
| Slow with many faces | Fewer students in the frame |

## Limits (say them honestly)
- The model learned from infrared close-up photos, so normal webcams can be less accurate. Calibration helps.
- The face finder is a simple classic one (Haar). It can miss side faces, masks and very dark rooms.
- Closed eyes do not always mean inattentive (looking down at notes). That is why we need a few seconds.
- Monitoring students needs their permission (privacy). The app does not save video.
- This is a learning project, not a certified safety system.
