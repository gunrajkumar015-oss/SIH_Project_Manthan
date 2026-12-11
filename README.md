# AI-Powered Automated Underwater Marine Debris and Anomaly Detection System

- **Problem Statement ID:** 26057
- **Organization / Department:** Ministry of Earth Sciences (MoES) — National Institute of Ocean Technology (NIOT)
- **Category & Theme:** Software | Disaster Management
- **Stack:** Django, Python, OpenCV, NumPy, Pillow, Tailwind CSS CLI (`@tailwindcss/cli`), Optional Ultralytics YOLO / ONNX

## Overview

Side-Scan Sonar (SSS) sensors mounted on towed platforms or Autonomous Underwater Vehicles (AUVs) produce large acoustic seafloor strips. Manual inspection is slow and error-prone because anthropogenic debris—especially "ghost nets" (abandoned, lost, or discarded fishing gear)—and seafloor anomalies can visually blend into sand ripples, rock formations, and ridges.

This repository provides a **Django-based triage and review web application** that:
1. Accepts side-scan sonar scan uploads (`SonarSurvey`).
2. Preprocesses imagery with speckle denoising (`fastNlMeansDenoising`) and contrast normalization (`CLAHE`).
3. Runs supervised detection when model weights are present, with a texture/gradient anomaly fallback for end-to-end pipeline verification.
4. Displays raw vs. annotated strips side by side with human-in-the-loop verification (`CONFIRMED`, `FALSE_POSITIVE`, `UNREVIEWED`) and CSV export.

## Repository Structure

```text
SIH_Project_Manthan/
├── .github/
│   └── workflows/
│       └── ci.yml
├── ml_models/
│   └── README.md
├── sonar_app/
│   ├── migrations/
│   ├── static/
│   │   └── src/
│   │       ├── output.css
│   │       ├── input.css
│   ├── templates/
│   │   └── sonar_app/
│   │       ├── base.html
│   │       ├── dashboard.html
│   │       ├── upload.html
│   │       └── review_detail.html
│   ├── admin.py
│   ├── apps.py
│   ├── forms.py
│   ├── inference.py
│   ├── models.py
│   ├── tasks.py
│   ├── tests.py
│   ├── urls.py
│   └── views.py
├── sonar_debris_system/
│   ├── settings.py
│   ├── urls.py
│   └── wsgi.py
├── .gitattributes
├── .gitignore
├── db.sqlite3          # Ignored locally; do not commit
├── manage.py
├── README.md
└── requirements.txt
