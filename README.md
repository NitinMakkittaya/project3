# ARCHAEO-CLIMATE: INTEGRATED HERITAGE RISK ASSESSMENT SYSTEM

## System Overview
A microservice-based monitoring application designed to assess environmental and structural risks to historical monuments. The system ingests meteorological telemetry and visual data, utilizing a machine learning classifier and deterministic computer vision pipelines to generate continuous, asynchronous risk assessments.

## Architectural Components

* **Application Server (`app.py`, `models.py`):** Flask-based WSGI application managing HTTP requests, API routing, and SQLite database transactions via SQLAlchemy ORM.
* **Computer Vision Engine (`cv_engine.py`):** OpenCV-based spatial derivative pipeline. Performs morphological operations, bilateral filtering, and Canny edge detection to quantify surface weathering, material fissures, and discoloration without relying on color-clustering heuristics.
* **Statistical Inference (`logic.py`, `train_model.py`):** Scikit-Learn pipeline training a proxy-threshold classifier on historical datasets (`dataset_training.csv`) to predict environmental stress anomalies. Serializes models via Joblib (`.pkl`).
* **Asynchronous Task Queue (`tasks.py`):** Celery workers integrated with a message broker (Redis/Memurai) to offload computationally expensive operations, including matrix transformations and asynchronous PDF dossier generation (`async_pdf.js`).
* **Frontend Interface (`templates/`, `static/`):** Jinja2 templated HTML5 dashboards utilizing vanilla JavaScript for asynchronous DOM updates and AJAX polling.

## Project Structure
```text
├── app.py                 # Core routing and application factory
├── cv_engine.py           # OpenCV matrix transformations and filtering
├── logic.py               # Application logic and model inference integration
├── tasks.py               # Celery background worker definitions
├── train_model.py         # ML pipeline training and serialization script
├── models.py              # SQLAlchemy database schemas
├── requirements.txt       # Python dependency tree
├── static/                # CSS, JavaScript (async_pdf.js), fonts
└── templates/             # Jinja2 HTML views (dashboard, heritage, live)
