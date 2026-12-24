import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import os
from config import MODEL_DIR
MODEL_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("KERAS_HOME", str(MODEL_DIR / "keras_cache"))
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from config import DATASET_DIR, MODEL_DIR, OUTPUT_DIR, MODEL_PATH, CLASS_NAMES_PATH, MIN_IMAGES_PER_CLASS, BATCH_SIZE, EPOCHS, LEARNING_RATE
from modules.dataset_loader import load_dataset
from modules.model_builder import build_model
from modules.evaluation import save_evaluation

def main():
    source = Path(sys.argv[1]) if len(sys.argv)>1 else DATASET_DIR
    x, y, names, report = load_dataset(source, MIN_IMAGES_PER_CLASS)
    if len(names) < 2:
        raise ValueError(f"At least two configured player folders are required. Found: {names}")
    print("Usable image counts:", json.dumps(report, indent=2))
    x=np.asarray(x,dtype=np.float32); y=np.asarray(y,dtype=np.int32)
    # Split train/validation/test with stratification; fixed seed makes runs reproducible.
    x_train,x_temp,y_train,y_temp=train_test_split(x,y,test_size=.30,random_state=42,stratify=y)
    x_val,x_test,y_val,y_test=train_test_split(x_temp,y_temp,test_size=.50,random_state=42,stratify=y_temp)
    model=build_model(len(names),LEARNING_RATE)
    MODEL_DIR.mkdir(exist_ok=True); OUTPUT_DIR.mkdir(exist_ok=True)
    augment=tf.keras.Sequential([tf.keras.layers.RandomFlip("horizontal"),tf.keras.layers.RandomRotation(.04),tf.keras.layers.RandomZoom(.08),tf.keras.layers.RandomTranslation(.04,.04),tf.keras.layers.RandomBrightness(.08,value_range=(0,1))],name="augmentation")
    train=tf.data.Dataset.from_tensor_slices((x_train,y_train)).shuffle(len(y_train)).batch(BATCH_SIZE).map(lambda a,b:(augment(a,training=True),b),num_parallel_calls=tf.data.AUTOTUNE).prefetch(tf.data.AUTOTUNE)
    valid=tf.data.Dataset.from_tensor_slices((x_val,y_val)).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
    callbacks=[tf.keras.callbacks.EarlyStopping(patience=5,restore_best_weights=True),tf.keras.callbacks.ModelCheckpoint(str(MODEL_PATH),save_best_only=True),tf.keras.callbacks.ReduceLROnPlateau(patience=2,factor=.3)]
    hist=model.fit(train,validation_data=valid,epochs=EPOCHS,callbacks=callbacks)
    model.save(MODEL_PATH)
    CLASS_NAMES_PATH.write_text(json.dumps(names,indent=2),encoding='utf-8')
    result=save_evaluation(model,x_test,y_test,names,OUTPUT_DIR)
    (OUTPUT_DIR/'history.json').write_text(json.dumps({k:[float(v) for v in vals] for k,vals in hist.history.items()},indent=2))
    print('Test metrics:',result)
if __name__=='__main__': main()
