# AttenSight AI – Student Attentiveness Monitoring System

## Overview

AttenSight AI is a Computer Vision and Deep Learning application that monitors visual eye activity through a webcam to identify possible signs of drowsiness.

It uses OpenCV for face detection and image preprocessing, and a Convolutional Neural Network (CNN) to classify eye images as open or closed. A Streamlit dashboard displays live predictions, attention indicators, drowsiness alerts and session analytics.

## How It Works

1. **Capture:** Obtain video frames through a webcam or browser camera.
2. **Face Detection:** Use OpenCV Haar Cascade to locate faces.
3. **Eye Extraction:** Estimate eye positions and extract two eye regions per detected face.
4. **Preprocessing:** Convert to grayscale, resize to 64 × 64, apply Gaussian Blur and histogram equalization, and normalize pixel values.
5. **Classification:** Pass each eye image through a trained CNN to predict open or closed.
6. **Temporal Analysis:** Combine both eye predictions and track prolonged eye closure.
7. **Visualization:** Display student status, possible drowsiness alerts, attention indicators and session graphs.

## Deep Learning Architecture

The CNN is trained using the MRL Eye Dataset, containing approximately 85,000 eye images.

**Architecture:**

- Input: 64 × 64 × 1 grayscale image
- RandomFlip, RandomRotation, RandomZoom, RandomContrast and GaussianNoise
- Conv2D (16 filters, 3 × 3) + ReLU
- MaxPooling2D (2 × 2)
- Conv2D (32 filters, 3 × 3) + ReLU
- MaxPooling2D (2 × 2)
- Flatten
- Dense (64 neurons, ReLU)
- Dropout (0.3)
- Dense (1 neuron, Sigmoid)

**Output:** A probability between 0 and 1. Values above 0.5 indicate an open eye; otherwise, the eye is classified as closed.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core application and processing |
| TensorFlow / Keras | CNN training |
| OpenCV | Image processing and face detection |
| NumPy | Numerical operations and model inference |
| Pandas | Session analytics |
| Streamlit | Interactive dashboard |
| HTML / JavaScript | Browser webcam integration |
| CSS | Dashboard styling |
| Matplotlib | Training visualizations |

## Project Structure

- `student_attentiveness.ipynb` – Dataset processing, CNN training, evaluation and model export.
- `app.py` – Main application, CNN inference, face tracking, calibration and analytics.
- `eye_weights.npz` – Exported CNN parameters for NumPy-based inference.
- `eye_model.keras` – Saved Keras model.
- `haarcascade_frontalface_alt2.xml` – Face detection classifier.
- `webcam_component/index.html` – Browser camera component.
- `style.css` – Dashboard styling.
- `requirements.txt` – Application dependencies.
- `.streamlit/config.toml` – Streamlit theme configuration.
- `PRESENTATION.md` – Project demonstration and presentation notes.

## Run Locally

Install application dependencies:

```bash
pip install -r requirements.txt
```

For model training, also install the notebook dependencies:

```bash
pip install tensorflow scikit-learn matplotlib jupyter
```

Download and extract the MRL Eye Dataset into the project directory, then run the notebook to train and export the model.

Start the application:

```bash
python -m streamlit run app.py
```

Open `http://localhost:8501` in your browser and allow webcam access when requested.

The deployed application can use NumPy-based inference without loading TensorFlow.

## Key Features

- Live multi-face monitoring
- Open/closed eye classification
- Individual student tracking
- Configurable prolonged-closure alerts
- Rolling attention indicator
- Session summary and graphical analytics
- Webcam photo and image upload
- Personal webcam calibration through final-layer training
- CSV export of session measurements

## Model Adaptation

The original training images are infrared eye images, whereas ordinary webcams produce different visual characteristics.

The calibration feature collects personal open-eye and closed-eye examples and trains the final classification layer using gradient descent. This helps adapt predictions to individual camera conditions.

## Limitations and Future Improvements

- Eye closure alone cannot establish whether a student is mentally attentive.
- Haar Cascade can struggle with side-facing faces, poor lighting and occlusion.
- Infrared training images and ordinary webcam images introduce a domain gap.
- Camera quality, glasses, lighting and head position can affect predictions.
- More diverse data, deep-learning-based face detection, head-pose estimation and yawning detection could improve the system.

The application is intended as an educational monitoring aid, not a definitive measure of attention or a replacement for teacher judgment.

## Privacy

Webcam frames are processed for prediction and are not intentionally stored as session video. Personal calibration images are saved locally when that feature is used. Users should be informed and give permission before monitoring.

## Contibution

- Astha Pitambarwale(https://github.com/AsthaPitambarwale)
- Mansha Manglani(https://github.com/mansha19)
- Vivek Sanap(https://github.com/viveksanap04)
