# 🚦 AI Traffic Police

An AI-powered traffic monitoring application that uses computer vision to
detect vehicles and analyze selected traffic-safety violations from images.

The application combines multiple YOLO models with EasyOCR to perform:

- Car and motorcycle detection
- Helmet-status analysis for motorcycles
- Seatbelt-status analysis for cars
- License-plate detection
- License-plate OCR
- Vehicle-level violation analysis
- Annotated image generation
- Downloadable violation reports

The application is implemented with **Streamlit** and is designed to run with
the existing trained YOLO weights included with the project.

---

## 📌 Project Overview

AI Traffic Police uses a multi-stage computer-vision pipeline rather than
trying to perform every task with a single model.

For each uploaded traffic image, the application:

1. Detects cars and motorcycles.
2. Associates each detected vehicle with the appropriate downstream model.
3. Checks motorcycle helmet status.
4. Checks car seatbelt status.
5. Detects the vehicle's license plate.
6. Runs OCR on the detected plate.
7. Generates a vehicle-by-vehicle analysis.
8. Highlights detected vehicles and violations in the output image.
9. Generates a downloadable text report.

---

## 🧠 System Pipeline

```text
                         INPUT TRAFFIC IMAGE
                                  │
                                  ▼
                    ┌─────────────────────────┐
                    │ Model 1                 │
                    │ Vehicle Detection       │
                    │                         │
                    │ car / motorcycle        │
                    └────────────┬────────────┘
                                 │
                    ┌────────────┴────────────┐
                    │                         │
                    ▼                         ▼
                 MOTORCYCLE                  CAR
                    │                         │
                    ▼                         ▼
          ┌─────────────────┐       ┌─────────────────┐
          │ Model 3         │       │ Model 2         │
          │ Helmet Analysis │       │ Seatbelt        │
          │                 │       │ Analysis        │
          │ WithHelmet      │       │ Seatbelt        │
          │ WithoutHelmet   │       │ NoSeatbelt      │
          └────────┬────────┘       └────────┬────────┘
                   │                         │
                   └────────────┬────────────┘
                                │
                                ▼
                    ┌─────────────────────────┐
                    │ License Plate Detection │
                    │ Model 4 + Model 3       │
                    └────────────┬────────────┘
                                 │
                                 ▼
                         ┌───────────────┐
                         │    EasyOCR    │
                         │ Plate Reading │
                         └───────┬───────┘
                                 │
                                 ▼
                    ┌─────────────────────────┐
                    │ Vehicle-Level Analysis  │
                    │                         │
                    │ • Vehicle type          │
                    │ • Detection confidence  │
                    │ • Helmet / seatbelt     │
                    │ • Violation status      │
                    │ • License plate         │
                    │ • OCR result             │
                    └─────────────────────────┘
```

### Vehicle detection

Model 1 is the primary vehicle detector. The application can use full-image
and tiled inference to improve detection of smaller vehicles. Duplicate
detections are merged before downstream processing.

### Motorcycle analysis

For every detected motorcycle, Model 3 is used to determine helmet status.

The application uses an expanded motorcycle/rider region so that the rider's
head is included. Model 3 can also be evaluated on the original image as a
fallback, with detections spatially associated with the corresponding
motorcycle.

Relevant Model 3 classes:

```text
WithHelmet
WithoutHelmet
```

### Car analysis

For every detected car, Model 2 analyzes the vehicle crop for seatbelt status.

Relevant Model 2 classes:

```text
Seatbelt
NoSeatbelt
```

### License-plate analysis

License plates are processed independently for each detected vehicle.

The application can use:

- Model 4 license-plate detection
- Model 3 `LisencePlate` detections
- Multiple vehicle/plate views
- EasyOCR for text recognition

Plate results are reported as:

```text
Detected + OCR recognized
Detected but OCR unreadable
Not detected
```

---

## 🤖 Models

The project uses four existing YOLO model weights.

| Model | File | Purpose | Classes |
|---|---|---|---|
| Model 1 | `model1_vehicle_detection.pt` | Vehicle detection | `car`, `motorcycle` |
| Model 2 | `model2_seatbelt.pt` | Seatbelt detection | `Seatbelt`, `NoSeatbelt` |
| Model 3 | `model3_helmet.pt` | Motorcycle / helmet / plate analysis | `LisencePlate`, `Motorcycle`, `WithHelmet`, `WithoutHelmet` |
| Model 4 | `model4_license_plate.pt` | License-plate detection | `LisencePlate` |

### Model 1 — Vehicle Detection

Detects:

```text
car
motorcycle
```

This model determines which downstream analysis should be performed.

### Model 2 — Seatbelt Detection

Detects:

```text
Seatbelt
NoSeatbelt
```

It is used for detected cars.

### Model 3 — Motorcycle / Helmet / Plate

Detects:

```text
LisencePlate
Motorcycle
WithHelmet
WithoutHelmet
```

`WithHelmet` and `WithoutHelmet` are used for motorcycle helmet analysis.

`LisencePlate` can also provide an additional license-plate detection source.

### Model 4 — License Plate Detection

Detects:

```text
LicensePlate
```

It is the dedicated license-plate detection model.

---

## 📊 Output

For every accepted vehicle, the application provides information such as:

```text
Vehicle type
Vehicle detection confidence
Helmet status / seatbelt status
Status confidence
License-plate detection status
License-plate model confidence
Recognized plate text
OCR confidence
```

The application also provides:

- Annotated input image
- Violation records
- Compliant vehicle records
- Vehicle-level analysis
- Downloadable text report

Example:

```text
Vehicle #1
Type: Motorcycle
Vehicle confidence: 0.86
Helmet: WithoutHelmet
Helmet confidence: 0.73
Violation: No Helmet
License plate: Detected
OCR: XX12AB1234
OCR confidence: 0.81
```

---

## 🛠️ Technology Stack

### Frontend / Application

- Python
- Streamlit

### Object Detection

- Ultralytics YOLO
- YOLOv8-based trained weights

### OCR

- EasyOCR

### Image Processing

- OpenCV
- NumPy
- Pillow

### Data / Utilities

- Pandas
- PyTorch

---

## 📋 Requirements

Recommended environment:

- Python **3.10 or 3.11**
- 4 GB+ RAM
- CPU supported
- NVIDIA GPU optional
- Internet connection during first EasyOCR/model dependency setup

Install the Python dependencies from:

```text
requirements.txt
```

System packages required for deployment are listed in:

```text
packages.txt
```

---

## 🚀 Installation

### 1. Clone the repository

```bash
git clone https://github.com/Sunil-Yadav7/AI_TRAFFIC_POLICE.git
cd AI_TRAFFIC_POLICE
```

### 2. Create a virtual environment

#### Windows

```bash
python -m venv .venv
.venv\Scripts\activate
```

#### Linux / macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Upgrade pip

```bash
python -m pip install --upgrade pip
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Verify model files

The following model files must be available:

```text
model1_vehicle_detection.pt
model2_seatbelt.pt
model3_helmet.pt
model4_license_plate.pt
```

The default project structure is:

```text
AI_TRAFFIC_POLICE/
│
├── app.py
├── requirements.txt
├── packages.txt
│
├── model1_vehicle_detection.pt
├── model2_seatbelt.pt
├── model3_helmet.pt
└── model4_license_plate.pt
```

### 6. Start Streamlit

```bash
streamlit run app.py
```

Open the URL shown by Streamlit, normally:

```text
http://localhost:8501
```

---

## 🖥️ Using the Application

1. Start the Streamlit application.
2. Upload a traffic image.
3. Select the desired confidence thresholds in the sidebar.
4. Start the analysis.
5. Review the annotated image.
6. Review the vehicle-by-vehicle analysis.
7. Review any detected violations.
8. Download the generated report if required.

Supported image formats depend on the Streamlit image uploader and OpenCV
decoder, including common formats such as:

```text
JPG
JPEG
PNG
WEBP
BMP
```

---

## ⚙️ Configuration

The application provides configurable confidence thresholds for the main
stages.

### Vehicle confidence

Controls the minimum confidence for Model 1 vehicle detections.

### Helmet confidence

Controls the decision threshold for:

```text
WithHelmet
WithoutHelmet
```

The helmet model uses a lower internal detection threshold so small rider/head
objects are not discarded prematurely.

### Seatbelt confidence

Controls the minimum confidence for:

```text
Seatbelt
NoSeatbelt
```

### Plate confidence

Controls the minimum confidence for accepting a license-plate detection.

### Motorcycle crop extension

Controls how much additional image area is added above the detected motorcycle
to include the rider's head and helmet.

---

## 🔍 Confidence and Uncertain Results

The application distinguishes between:

### Detected

The model produced a prediction that passed the configured decision threshold.

### Uncertain

The relevant model did not produce a sufficiently confident status prediction.

For example:

```text
Helmet Uncertain
```

does **not** mean:

```text
No Helmet
```

It means there is insufficient model evidence to make a reliable decision.

Similarly:

```text
Plate Not Detected
```

is different from:

```text
Plate Detected — OCR Unreadable
```

This distinction prevents the application from treating missing model output as
a confirmed violation.

---

## 🔢 License Plate OCR

When a license plate is detected:

1. The plate region is cropped.
2. The crop is preprocessed.
3. The image is enlarged when appropriate.
4. Contrast enhancement and thresholding can be applied.
5. EasyOCR extracts text.
6. OCR confidence is reported.

Possible results include:

```text
Plate detected + text recognized
Plate detected + OCR unreadable
Plate not detected
```

OCR confidence should be interpreted as a model confidence measure, not as a
guarantee that the recognized registration number is correct.

---

## 📚 Training Datasets

The project's training notebooks reference the following Kaggle datasets:

### Vehicle Detection

[Vehicle Detection Dataset - Multiclass](https://www.kaggle.com/datasets/sunilyadav/vehicle-detection-dataset-multiclass)

### Seatbelt Detection

[Seatbelt Detection Dataset](https://www.kaggle.com/datasets/sunilyadav/seatbelt-detection-dataset)

### Helmet Detection

[Helmet Detection 3](https://www.kaggle.com/datasets/sunilyadav/helmet-detection-3)

### License Plate Detection

[License Plate Dataset](https://www.kaggle.com/datasets/sunilyadav/license-plate-dataset)

The datasets themselves are not required to run the Streamlit application when
the trained `.pt` weights are already available.

Please check the current Kaggle pages for dataset ownership, licenses,
attribution requirements, and redistribution restrictions before downloading
or reusing the datasets.

---

## 📁 Project Structure

```text
AI_TRAFFIC_POLICE/
│
├── app.py
├── README.md
├── requirements.txt
├── packages.txt
├── .gitignore
│
├── model1_vehicle_detection.pt
├── model2_seatbelt.pt
├── model3_helmet.pt
├── model4_license_plate.pt
│
├── Multiclass-Vehicle-Detection-Trained.ipynb
├── Seatbelt-Detection-Trained.ipynb
├── Helmet-Detection-Trained.ipynb
├── License-Plate-Detection-Trained.ipynb
│
├── traffic_violation_pipeline.ipynb
├── notebook1_vehicle_detection.ipynb
├── notebook2_seatbelt.ipynb
├── notebook3_helmet.ipynb
└── notebook4_license_plate.ipynb
```

The notebooks contain the training and experimentation work. The Streamlit
application is implemented in `app.py`.

---

## ☁️ Streamlit Cloud Deployment

The project can be deployed using Streamlit Community Cloud.

### Steps

1. Push the repository to GitHub.
2. Open Streamlit Community Cloud.
3. Create a new application.
4. Select the GitHub repository.
5. Set the main file to:

```text
app.py
```

6. Deploy the application.

The deployment uses:

```text
requirements.txt
```

for Python dependencies and:

```text
packages.txt
```

for required system packages.

Because YOLO weights and OCR resources can be large, initial startup may take
longer than a normal Streamlit application.

---


## ⚠️ Limitations

This is a computer-vision research and demonstration system. It is not an
enforcement-grade traffic system.

Performance can be affected by:

- Image resolution
- Motion blur
- Rain
- Poor lighting
- Occlusion
- Camera angle
- Vehicle distance
- Small license plates
- Unusual vehicle shapes
- Rider/passenger visibility
- Model training-domain differences

The application can produce both false positives and false negatives.

### Multiple riders

The current helmet model contains:

```text
WithHelmet
WithoutHelmet
```

but does not provide a dedicated person/occupant identity class.

Therefore, helmet compliance is currently reported at the **motorcycle level**.
The application should not be interpreted as providing a guaranteed individual
helmet violation count for every rider or passenger.

### License plates

A detected plate may still produce incorrect OCR text. Plate text should be
manually verified before being used for any real-world decision.

---

## 🔐 Privacy

Traffic images may contain sensitive information such as:

- Faces
- License plate numbers
- Vehicle information

Do not upload or commit private or sensitive traffic images to a public
repository.

Use appropriate privacy, consent, data-protection, and retention practices when
deploying the application.

---



## 🙏 Acknowledgements

This project uses open-source technologies including:

- [Ultralytics](https://github.com/ultralytics/ultralytics)
- [EasyOCR](https://github.com/JaidedAI/EasyOCR)
- [Streamlit](https://streamlit.io/)
- [OpenCV](https://opencv.org/)
- [PyTorch](https://pytorch.org/)
- [Kaggle](https://www.kaggle.com/)

---

