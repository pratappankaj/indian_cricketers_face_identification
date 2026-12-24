import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, ConfusionMatrixDisplay

def save_evaluation(model, x, y, names, output_dir):
    out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
    metrics = model.evaluate(x, y, verbose=0, return_dict=True)
    pred = np.argmax(model.predict(x, verbose=0), axis=1)
    report = classification_report(y, pred, target_names=names, output_dict=True, zero_division=0)
    pd.DataFrame(report).T.to_csv(out / "classification_report.csv")
    ConfusionMatrixDisplay.from_predictions(y, pred, display_labels=names, xticks_rotation=45)
    plt.tight_layout(); plt.savefig(out / "confusion_matrix.png"); plt.close()
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics
