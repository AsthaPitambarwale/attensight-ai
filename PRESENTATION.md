# How to explain this project

## One-line pitch
"A CNN that detects whether eyes are open or closed, used with a webcam to warn when a student looks drowsy, and to give an attention score for the class."

---

## Slide plan (10 slides, about 8 to 10 minutes)

**1. Title**
Student Attentiveness Monitor using CNN. Your name, guide, date.

**2. Problem**
- In online or large classes, teachers cannot watch every student.
- Tired students lose focus. Eyes closing is a clear sign of drowsiness.
- Goal: detect it automatically.

**3. Idea (show a simple flow)**
Webcam → grayscale → find face → cut eyes → CNN → open / closed → warning + score

**4. Dataset**
- MRL Eye dataset: about 85,000 eye images from 37 people.
- Label is in the file name: 0 = closed, 1 = open.
- We use 400 random images per person (about 14,800 total) so it runs on a normal laptop.

**5. Model (CNN)**
- Input: 64 x 64 grayscale eye image.
- Preprocessing: grayscale, light blur (removes noise), equalize (fixes brightness and contrast).
- 2 Conv + MaxPooling blocks → Flatten → Dense → Dropout → Dense (sigmoid).
- Training adds random flip, rotation, zoom, contrast and noise so it works on different cameras.
- Output: a number from 0 to 1. Above 0.5 means open.

**6. Training and testing**
- Test people are never used in training (people 5, 10, 15, 20, 25, 30, 35).
- Why: if the same person is in both, the score looks better than reality.
- Show: training graph, accuracy, confusion matrix. (Use your own numbers. My test runs gave about 90 to 95% on unseen people.)
- Also say: on simulated webcam-like images, the version with equalization and augmentation got about 83% against about 65% without them. (This was a simulation, not a real webcam test.)

**7. What is new in this project**
1. Drowsy warning: eyes closed for a few seconds in a row (blinks are ignored).
2. Attention score: % of time eyes open in the last 60 seconds.
3. Session graph and CSV log.
4. Many students at once (every face is checked).
5. Calibrate button: train the last layer on my own webcam photos (reduces the domain gap).

**8. Live demo (Streamlit)**
See the demo order below.

**9. Limitations and future work**
- Infrared training data vs normal webcam (domain gap).
- Blinking and looking down are not the same as being inattentive.
- Simple face detector.
- Future: head pose, yawning detection, better face detector, more training data, privacy consent and no video saving.

**10. Conclusion and thank you**
"Open-source tools can give teachers a simple signal about attention. It supports the teacher and does not replace them."

---

## Demo order (3 minutes)

1. Run `streamlit run app.py` before the presentation. Keep the page open.
2. **Upload eye image tab**: upload one open and one closed eye picture from the dataset.
3. **Live webcam tab**: tick Start webcam. Show your green box with the eye boxes and "open".
4. Close your eyes for 3 seconds: the box turns red and the **drowsy warning** appears. A quick blink does nothing.
5. Show the **attention score** changing.
6. If a friend sits next to you, show **two students** with separate boxes.
7. Untick the webcam and show the **session graph**.
8. Show the **Calibrate (my photos)** tab: "this is how I adapt the model to my webcam".

Backup plan: take a screenshot or a short screen recording of the demo in case the webcam fails on the presentation computer.

---

## 2-minute speaking script

"Good morning. My project is the Student Attentiveness Monitor.
In big or online classes, a teacher cannot see if every student is awake. Closed eyes for a long time is a clear sign of drowsiness.
I trained a CNN on the MRL Eye dataset, which has about 85,000 eye images. The model takes a small grayscale picture of an eye and says open or closed.
I tested it on people the model never saw in training, to get an honest score. It reached about 90 percent.
Then I built a Streamlit app. It reads the webcam, converts each frame to grayscale, finds every face, cuts out both eyes and asks the model. The results are smoothed so they do not flicker.
If a student's eyes stay closed for a few seconds, the app shows a drowsy warning. It also shows an attention score, which is the percentage of time eyes were open in the last minute, and draws a graph of the whole session.
Because the dataset is infrared and a webcam is not, I added a Calibrate button that trains the last layer on my own photos.
The main limitation is that closed eyes do not always mean inattentive, so this is a helper for the teacher, not a replacement. Thank you."

---

## Questions you may be asked

**Why grayscale?**
The dataset is grayscale. Grayscale is also smaller and faster, and colour does not help to tell open from closed.

**Why a CNN and not a normal neural network (ANN)?**
A CNN looks at small patterns like edges and eyelid shape, and keeps the image structure. An ANN treats pixels as a flat list and loses that.

**What do Conv2D, MaxPooling, Flatten and Dense do?**
Conv2D finds patterns. MaxPooling makes the image smaller. Flatten turns it into one list. Dense layers decide.

**Why sigmoid in the last layer?**
There are two classes. Sigmoid gives a value from 0 to 1, the chance that the eye is open.

**What is Dropout?**
It randomly switches off some neurons while training, so the model does not just memorise the data (overfitting).

**Why did you split by person?**
Images of the same person look very similar. If they are in both train and test, the test score is too high. Splitting by person tests real generalisation.

**What is the accuracy?**
Give your own number from the notebook. In my test run it was about 90% on unseen people.

**Why does it fail on some webcams?**
Domain gap: the model learned from infrared images. Collecting my own photos and retraining reduces this.

**How does the drowsy warning work?**
Each face is followed from frame to frame. When its eyes are judged closed, a timer starts. If the timer passes the slider value (for example 2 seconds), the app shows a warning. The timer resets when the eyes open, and blinks are too short to count.

**How is the attention score calculated?**
Each frame, we save what fraction of faces had open eyes. The score is the average of those values over the last 60 seconds.

**How does it handle many students?**
The face detector returns all faces. Each face is followed from frame to frame, checked separately, and keeps its own student number.

**Why cut the eyes from the face?**
The model was trained on eye pictures. Giving it a whole face would give wrong answers.

**How do you avoid flicker and false faces?**
Results are smoothed over a few frames with separate open and closed limits, and a face must be seen several times before it counts.

**What about privacy?**
The app does not save video. Only the numbers for the graph are kept. In real use, students must give permission.

**What is the future work?**
Head pose and yawning detection, a better face detector (for example a deep learning one), more diverse training data, and a mobile or cloud version.
