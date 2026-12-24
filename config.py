from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATASET_DIR = ROOT / "indian cricketer"
MODEL_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "outputs"
MODEL_PATH = MODEL_DIR / "cricket_face_model.keras"
CLASS_NAMES_PATH = MODEL_DIR / "class_names.json"
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS = 20
LEARNING_RATE = 1e-3
CONFIDENCE_THRESHOLD = 0.65
MIN_IMAGES_PER_CLASS = 10
PLAYER_CLASSES = ["Virat_Kohli", "Rohit_Sharma", "MS_Dhoni", "Shubman_Gill", "Hardik_Pandya", "KL_Rahul", "Jasprit_Bumrah", "Ravindra_Jadeja", "Suryakumar_Yadav", "Rishabh_Pant"]
TRAINING_CLASSES = [name for name in PLAYER_CLASSES if (DATASET_DIR / name.replace("_", " ")).is_dir()]
