<<<<<<< HEAD
# indian_cricketers_face_identification
Educational face detection and cricketer classification with MobileNetV2, FastAPI, and a browser-based frontend.
=======
# Indian Cricket Face Identification

An educational computer vision project that detects faces in an image and classifies them among a configurable set of Indian cricketers. It uses OpenCV, TensorFlow/Keras with MobileNetV2, a FastAPI inference backend, and a lightweight browser frontend with file upload, drag-and-drop, and clipboard paste support.

> **Responsible use:** This is a closed-set demo, not an identity verification system. It can only predict among its training classes. Scores are uncalibrated model confidence, not proof of identity. Do not use it for surveillance or consequential decisions. Use only images you have permission to use.

## Suggested GitHub repository

**Name:** `indian-cricket-face-identification`  
**Description:** `Educational face detection and cricketer classification with MobileNetV2, FastAPI, and a browser-based frontend.`

## Features

- Detects and draws boxes around one or more faces with OpenCV.
- Classifies each detected face with a MobileNetV2 transfer-learning model.
- Rejects predictions below a configurable confidence threshold.
- Accepts image files, drag-and-drop, or clipboard paste in supported browsers.
- Provides a FastAPI backend and a separate static HTML/CSS/JS frontend.
- Saves actual evaluation metrics, a confusion matrix, and a classification report after training.
- Includes an alternate Streamlit interface (`app.py`).

## Project layout

```text
backend/api.py          FastAPI inference API
frontend/index.html     Browser interface
modules/                Detection, preprocessing, training, and prediction code
training/train_model.py Model training and evaluation entry point
indian cricketer/       Local dataset, one folder per player (not included in Git)
models/                 Generated model and class labels (not included in Git)
outputs/                Generated evaluation artifacts
```

## Dataset

Put images in `indian cricketer/Player Name/`, using JPG, JPEG, or PNG. The loader uses the configured names in `config.py` and selects only matching folders. Folder names use spaces (for example, `Virat Kohli`); internal class labels use underscores (`Virat_Kohli`). A class needs at least 10 images with exactly one face detected. Invalid images and images with zero or multiple detected faces are skipped.

The current configuration contains nine available players because the supplied data did not include an `MS Dhoni` folder. Add that folder or edit `PLAYER_CLASSES` in `config.py`. Add diverse, clear, correctly labeled images; a small dataset can overfit and produce unreliable predictions. The dataset is intentionally not committed here: check image licenses and dataset terms before distributing any images.

## Requirements

- Windows PowerShell commands below (other operating systems can use equivalent venv commands).
- Python 3.13 with compatible TensorFlow 2.20 wheels, or Python 3.11 if dependency installation fails on your platform.
- Network access on the first training run to download MobileNetV2 ImageNet weights.

## Install and train

Run these commands from the repository root:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python training\train_model.py
```

Training filters the dataset, makes stratified train/validation/test splits, trains the model, and writes:

- `models/cricket_face_model.keras`
- `models/class_names.json`
- `outputs/metrics.json`
- `outputs/classification_report.csv`
- `outputs/confusion_matrix.png`
- `outputs/history.json`

Metrics are generated from the held-out test split. They are not estimates or placeholders. Training does not happen when the app starts.

## Run the app

Start the backend in the first PowerShell window from the repository root:

```powershell
.\venv\Scripts\Activate.ps1
python -m uvicorn backend.api:app --reload
```

Start the frontend in a second PowerShell window:

```powershell
python -m http.server 5173 --directory frontend
```

Open <http://127.0.0.1:5173>. The API docs are at <http://127.0.0.1:8000/docs>.

The frontend needs the backend running. If the backend reports that the model is not trained, run the training command above using the same virtual environment. Clipboard access depends on browser support and permissions; file upload is available as a fallback.

### Optional Streamlit interface

```powershell
.\venv\Scripts\Activate.ps1
python -m streamlit run app.py
```

## Configuration

Edit `config.py` to change player classes, image size, batch size, epochs, learning rate, minimum usable images per class, and the unknown-person confidence threshold.

## Limitations

Face detection can miss faces or return false positives. The model is limited by dataset size, image quality, class coverage, and label quality. Softmax scores are not calibrated identity probabilities. The project does not automatically group near-duplicate photographs before splitting, so review for duplicate leakage. Do not use its outputs as verified identity evidence.

## Git quick start

After creating an empty GitHub repository, initialize and push this project from its root (replace the URL with your repository URL):

```powershell
git init
git add .
git commit -m "Initial project setup"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/indian-cricket-face-identification.git
git push -u origin main
```

Review `.gitignore` before pushing. It excludes the virtual environment and generated Keras model; keep private or restricted dataset images out of GitHub.
>>>>>>> 97115b2 (Initial project setup)
