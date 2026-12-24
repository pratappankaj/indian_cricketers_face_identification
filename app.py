import json
import cv2
import numpy as np
import streamlit as st
from PIL import Image
from config import MODEL_PATH, CLASS_NAMES_PATH, DATASET_DIR, OUTPUT_DIR, CONFIDENCE_THRESHOLD
from modules.prediction import load_predictor, predict_faces

st.set_page_config(page_title="Indian Cricket Face Identification", page_icon="🏏", layout="wide")
st.markdown("""
<style>
.hero {padding:1.5rem 1.8rem;border-radius:22px;background:linear-gradient(120deg,#10234b,#174b75);margin-bottom:1.2rem}
.hero h1 {color:#fff;margin:0;font-size:2rem}.hero p {color:#fff;margin:.4rem 0 0}
.stButton>button {border-radius:10px;font-weight:600;min-height:2.8rem}
</style>
<div class="hero"><h1>🏏 Cricket Face Identification</h1><p>Explore the trained player classes, inspect model performance, and identify faces in a photo.</p></div>
""", unsafe_allow_html=True)
with st.sidebar:
    st.markdown("## 🏏 Cricket Vision")
    st.caption("Local educational demo")
    page = st.radio("WORKSPACE", ["Home Dashboard", "Identify Cricketer", "Player Gallery", "Model Performance", "About Project"], label_visibility="collapsed")

def load_json(path, default):
    try: return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError): return default

names = load_json(CLASS_NAMES_PATH, [])
metrics = load_json(OUTPUT_DIR / "metrics.json", {})
if page == "Home Dashboard":
    count = sum(1 for p in DATASET_DIR.glob("*/*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    a,b,c = st.columns(3); a.metric("Trained classes", len(names)); b.metric("Dataset images", count); c.metric("Test accuracy", f"{metrics['accuracy']:.1%}" if "accuracy" in metrics else "Not available")
    st.subheader("A simple local workflow")
    st.write("Choose a photo, detect each visible face, then compare it with the player classes used to train the model.")
    st.markdown("**1 · Prepare** dataset images &nbsp;&nbsp; → &nbsp;&nbsp; **2 · Train** MobileNetV2 &nbsp;&nbsp; → &nbsp;&nbsp; **3 · Identify** faces", unsafe_allow_html=True)
    st.info("No model is included until you train it: `python training/train_model.py`.")
elif page == "Identify Cricketer":
    st.subheader("Add a photograph")
    st.caption("Paste an image copied to your clipboard, or choose a local image file.")
    from streamlit_paste_button import paste_image_button
    pasted = paste_image_button("📋 Paste image from clipboard", background_color="#174b75", hover_background_color="#10234b", key="cricket_clipboard", errors="raise")
    upload = st.file_uploader("Or choose an image file", type=["jpg", "jpeg", "png"])
    image = None
    if pasted.image_data is not None:
        image = np.asarray(pasted.image_data.convert("RGB"))
        st.success("Clipboard image ready")
    elif upload:
        image = np.asarray(Image.open(upload).convert("RGB"))
    if image is not None:
        st.image(image, caption="Image to identify", use_container_width=True)
        if st.button("Identify Cricketer", type="primary"):
            if not MODEL_PATH.exists() or not CLASS_NAMES_PATH.exists(): st.error("Train a model first with `python training/train_model.py`.")
            else:
                model, labels = load_predictor(MODEL_PATH, CLASS_NAMES_PATH)
                results = predict_faces(image, model, labels, CONFIDENCE_THRESHOLD)
                if not results: st.error("No face detected. Please upload a clear photograph.")
                else:
                    marked = cv2.cvtColor(image.copy(), cv2.COLOR_RGB2BGR)
                    for i, result in enumerate(results):
                        x,y,w,h = result["box"]; cv2.rectangle(marked,(x,y),(x+w,y+h),(30,180,80),3)
                        st.subheader(f"Face {i+1}: {result['name']}"); st.write(f"Model confidence: {result['confidence']:.1%}"); st.progress(result["confidence"])
                        st.write("Top predictions: " + ", ".join(f"{n} {p:.1%}" for n,p in result["top3"]))
                    st.image(cv2.cvtColor(marked,cv2.COLOR_BGR2RGB),caption="Detected faces",use_container_width=True)
                    st.caption("Softmax scores are not calibrated probabilities. This closed-set model only knows its trained classes.")
elif page == "Player Gallery":
    if not names: st.info("Train a model to populate the gallery.")
    cols = st.columns(3)
    for i, name in enumerate(names):
        folder = DATASET_DIR / name; images = list(folder.glob("*.jpg")) + list(folder.glob("*.jpeg")) + list(folder.glob("*.png"))
        with cols[i%3]:
            st.subheader(name.replace("_", " ")); st.caption(f"Class: {name} · {len(images)} dataset images")
            if images: st.image(str(images[0]), use_container_width=True)
elif page == "Model Performance":
    if not metrics: st.info("No evaluation results yet. Train on supplied images to generate actual metrics.")
    else:
        st.json(metrics)
        for filename in ["confusion_matrix.png"]:
            path = OUTPUT_DIR / filename
            if path.exists(): st.image(str(path))
        report = OUTPUT_DIR / "classification_report.csv"
        if report.exists(): st.dataframe(__import__("pandas").read_csv(report))
        history = load_json(OUTPUT_DIR / "history.json", {})
        if history: st.line_chart(history)
else:
    st.header("About this project")
    st.write("OpenCV detects faces. MobileNetV2 transfer learning extracts visual features and a trained classification head scores each detected face against the selected dataset classes. Evaluation uses held-out images. Outputs are educational predictions, not verified identity evidence.")
