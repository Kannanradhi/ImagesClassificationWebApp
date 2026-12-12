# VisionAI — Production-Grade CIFAR-10 Image Classifier

A Flask web application serving the trained Artificial Neural Network (ANN) from `CIFAR10_small_images_predict.ipynb` (`models/img_intel.h5`) with a dark navy & electric violet dashboard.

## Model Overview

- **Model Name:** CIFAR-10 ANN Classifier
- **Architecture:** `Flatten()` &rarr; `Dense(200, activation='relu')` &rarr; `Dense(100, activation='relu')` &rarr; `Dense(10, activation='softmax')`
- **Preprocessing:** Convert to RGB &rarr; resize to `32 × 32` &rarr; normalize pixels `/ 255.0` &rarr; batch shape `(1, 32, 32, 3)`
- **Classes (10):** Airplane, Automobile, Bird, Cat, Deer, Dog, Frog, Horse, Ship, Truck

---

## 1. Local Development & Virtual Environment Setup

```bash
# Navigate to project directory
cd webapp

# Create a virtual environment
python -m venv .venv

# Activate (Windows PowerShell)
.venv\Scripts\Activate.ps1

# Activate (macOS / Linux)
source .venv/bin/activate
```

## 2. Dependency Installation

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

> **Windows note:** `gunicorn` is a Unix/Linux WSGI server. On Windows, you can skip `gunicorn` locally (it is used inside Docker/Linux production) or install the rest of the dependencies directly.

## 3. Environment Configuration

Copy `.env.example` to `.env` and set a strong `SECRET_KEY` for production:

```bash
cp .env.example .env
```

| Variable | Default | Description |
| --- | --- | --- |
| `FLASK_ENV` | `development` | `development`, `testing`, or `production` |
| `FLASK_DEBUG` | `0` | Enable/disable Flask debug mode (`1` or `0`) |
| `SECRET_KEY` | dev fallback | Required strong secret in `production` |
| `HOST` | `0.0.0.0` | Bind host for `run.py` |
| `PORT` | `5000` | Listen port for `run.py` |
| `MODEL_PATH` | `models/img_intel.h5` | Path to the trained Keras `.h5` file |
| `TEMP_UPLOAD_DIR` | `instance/temp_uploads` | Isolated temporary upload folder |
| `MAX_UPLOAD_SIZE_MB` | `5` | Maximum allowed upload size in megabytes |
| `LOG_LEVEL` | `INFO` | Application log level |
| `LOG_DIR` | `logs` | Directory for rotating `app.log` files |

## 4. Model Placement & Verification

Place the trained model exported by `CIFAR10_small_images_predict.ipynb` at:

```text
models/img_intel.h5
```

If `models/img_intel.h5` is missing, generate it by running `notebooks/CIFAR10_small_images_predict.ipynb` or running the equivalent standalone script:

```bash
python scripts/train_model.py
```

Verify model loading, input/output shapes, and inference:

```bash
python scripts/verify_model.py
```

## 5. Application Startup (Local Development)

```bash
python run.py
```

Open `http://127.0.0.1:5000` in your browser.

## 6. Running Automated Tests

```bash
pytest -v tests
```

This executes unit tests (routes, upload validation, error handling, clear/reset cleanup, unavailable model behavior) and a real integration test against `models/img_intel.h5`.

## 7. Production Deployment with Gunicorn (Linux)

Never use Flask's development server in production. Start the application via `wsgi:application`:

```bash
export FLASK_ENV=production
export SECRET_KEY="your-strong-random-secret-key"
gunicorn --bind 0.0.0.0:5000 --workers 2 --threads 4 --timeout 120 wsgi:application
```

## 8. Docker Deployment

Set `SECRET_KEY` in your environment or `.env` file, then launch with Docker Compose:

```bash
docker compose up --build -d
```

Check container health:

```bash
curl http://localhost:5000/health
```

---

## API Endpoints

- `GET /` — Renders the VisionAI web interface.
- `POST /predict` — Accepts `multipart/form-data` (`image`), validates format/content/size, runs ANN inference, and returns top-1 and top-3 predictions with confidence scores.
- `POST /clear` — Cleans temporary upload files inside `TEMP_UPLOAD_DIR`.
- `GET /health` — Returns application and model readiness JSON (`200` when ready, `503` when model is missing).

## Known Limitations

- The model is the preserved 3-layer dense ANN (`Flatten -> Dense(200) -> Dense(100) -> Dense(10)`) trained on `32 × 32` CIFAR-10 images. Confidence scores reflect softmax probabilities rather than guaranteed real-world accuracy, especially on high-resolution or out-of-distribution photos.
