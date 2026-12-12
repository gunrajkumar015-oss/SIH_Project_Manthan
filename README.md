# AI-Powered Automated Underwater Marine Debris and Anomaly Detection System

- **Problem Statement ID:** 26057
- **Organization / Department:** Ministry of Earth Sciences (MoES) — National Institute of Ocean Technology (NIOT)
- **Category / Theme:** Software / Disaster Management
- **Technology:** Django, Python, OpenCV, NumPy, Pillow, Tailwind CSS CLI
- **Optional detector:** Ultralytics YOLO or another compatible object-detection model

## Overview

Side-scan sonar (SSS) systems mounted on towed platforms or Autonomous Underwater Vehicles (AUVs) produce large acoustic images of the seafloor. Reviewing these images manually is slow and inconsistent, especially when marine debris—such as ghost nets (abandoned, lost, or discarded fishing gear)—resembles sand ripples, rocks, ridges, or other natural features.

**SIH Project Manthan** is a Django web application for triaging sonar surveys and supporting human-in-the-loop verification. It:

- Uploads a named sonar survey and optional location.
- Runs OpenCV-based image preprocessing.
- Uses a configurable object detector when one is provided.
- Stores and displays detection bounding boxes.
- Allows reviewers to mark detections as confirmed or false positive.
- Exports survey detections, coordinates, confidence scores, and review status to CSV.

## Detection Workflow

1. A user creates a **SonarSurvey** with a title, location name, and sonar image.
2. The survey status changes from `PENDING` to `PROCESSING`.
3. `preprocess_sonar_image()` reads the image and converts it to LAB color space.
4. The lightness channel is denoised with `cv2.fastNlMeansDenoising` and normalized with CLAHE.
5. `run_detection_pipeline()` optionally passes the processed image to a detector.
6. Detection results are stored as **Detection** records with normalized bounding boxes and confidence values.
7. The user compares the original and annotated scan and updates each detection's review status.
8. The survey status becomes `COMPLETED` or `FAILED`, and the annotated image and detections can be exported.

The default upload view calls `run_detection_pipeline(survey)` without a detector model, so an unconfigured installation preprocesses the image but produces no supervised detections. Integrate trained weights before relying on it for operational detection.

## Key Features

- **Survey dashboard:** aggregate totals for detections, anomalies, and confirmed detections.
- **Image upload:** survey title, location, and sonar image capture.
- **Sonar preprocessing:** speckle reduction and adaptive local contrast enhancement.
- **Detection review:** confirmed, false-positive, and unreviewed states.
- **CSV export:** one row per detection, including bounding boxes and optional geolocation/depth fields.
- **Django admin:** registered data models for administrative access.
- **Responsive UI:** templates styled with Tailwind CSS.

## Data Model

| Model | Purpose |
| --- | --- |
| `SonarSurvey` | Stores survey metadata, source image, annotated image, status, uploaded time, and detection totals |
| `Detection` | Stores label, detector type, confidence, anomaly score, bounding-box coordinates, optional geolocation/depth, review status, and notes |

Bounding boxes are stored as floating-point coordinates in image coordinate space. Review statuses are `UNREVIEWED`, `CONFIRMED`, and `FALSE_POSITIVE`.

## Repository Structure

```text
SIH_Project_Manthan/
├── media/                         # Uploaded and annotated images
├── ml_models/                     # Place trained model weights here
├── static/src/                    # Tailwind input and compiled CSS
├── sonar_app/
│   ├── migrations/                # Database migrations
│   ├── templates/sonar_app/       # Dashboard, upload, and review templates
│   ├── admin.py                   # Django admin registration
│   ├── forms.py                   # Survey upload form
│   ├── inference.py               # Preprocessing and detection pipeline
│   ├── models.py                  # Survey and Detection models
│   ├── tests.py                   # Test placeholder
│   ├── urls.py                    # Application routes
│   └── views.py                   # Upload, review, status, dashboard, and CSV views
├── sonar_debris_system/
│   ├── settings.py                # Django configuration
│   ├── urls.py                    # Project URL configuration
│   └── wsgi.py                    # WSGI entry point
├── manage.py
├── package.json                   # Tailwind CLI dependencies
├── requirements.txt               # Python dependencies
└── README.md
```

## Local Setup

### Prerequisites

- Python 3.12 or later
- pip and `venv`
- Node.js and npm

The pinned Django version may require a newer Python release. Confirm with `python --version` before setup.

### 1. Create the Python environment

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

On Windows PowerShell, activate the environment with:

```powershell
.venv\Scripts\Activate.ps1
```

### 2. Initialize the database

```bash
python manage.py migrate
python manage.py createsuperuser
```

The default configuration uses SQLite at `db.sqlite3`, and local media files are stored under `media/`.

### 3. Build Tailwind CSS

Install the frontend dependency once:

```bash
npm install
```

During development, rebuild CSS whenever `static/src/input.css` changes:

```bash
npm run dev
```

### 4. Start the development server

In a separate terminal, activate the Python environment and run:

```bash
python manage.py runserver
```

Open `http://127.0.0.1:8000/`.

## Using the Application

1. Open the dashboard.
2. Select **Upload Survey**.
3. Enter a descriptive survey title and location.
4. Upload a side-scan sonar image.
5. Open the generated review page.
6. Inspect each detection and mark it as **Confirmed** or **False Positive**.
7. Add survey notes if required.
8. Download the survey CSV from the review page.

Uploaded files, database records, and status changes are written locally in the development configuration.

## Model Integration

The inference module expects an initialized detector object with an interface compatible with Ultralytics-style prediction:

- The detector is callable with `detector(processed_image, conf=0.35, verbose=False)`.
- Each prediction contains `r.boxes`.
- Each box exposes `xyxy`, `conf`, and `cls`.
- `detector.names` maps class IDs to readable labels.

Install Ultralytics separately if needed:

```bash
pip install ultralytics
```

Then load it in `sonar_app/views.py` or a shared application service and pass it to:

```python
run_detection_pipeline(survey, detector_model)
```

Keep model weights out of source control if they are large or confidential. The project may also be extended with ONNX Runtime or a custom inference wrapper, as long as the wrapper presents the interface described above.

## Application Routes

| Route | Purpose |
| --- | --- |
| `/` | Survey dashboard |
| `/upload/` | Upload and process a sonar survey |
| `/survey/<pk>/` | Review detections for a survey |
| `/survey/<pk>/export-csv/` | Export detections as CSV |
| `/detection/<pk>/status/` | Update an individual review status |
| `/admin/` | Django administration |

## Testing

Run the Django test suite with:

```bash
python manage.py test
```

Automated tests are currently minimal. Add coverage for preprocessing, model-result parsing, survey status transitions, review updates, and CSV export before production use.

## Current Limitations

- No trained model weights are wired into the upload view by default.
- The application does not create an anomaly fallback; a missing detector results in no detections.
- No authentication or role-based access control is configured.
- The default Django secret key and `DEBUG=True` setting are for development only.
- SQLite and local media storage are not suitable for an independently deployed, multi-instance production system.
- Sonar image coordinates and optional latitude, longitude, and depth values are not automatically derived from geospatial metadata.
- Processing is synchronous and will block the request until preprocessing and inference finish.

## Deployment Considerations

Before deployment, replace development settings with environment-based configuration, add authentication and authorization, enable HTTPS, change `ALLOWED_HOSTS`, use a production database and object storage, and move inference to a queue or dedicated worker. Add model validation, monitoring, audit logs, and a tested backup/restore process for surveys and media.

## Contributing

1. Fork the repository.
2. Create a focused feature branch.
3. Add or update tests alongside code changes.
4. Run migrations and the test suite.
5. Open a pull request describing the behavior change and validation performed.
