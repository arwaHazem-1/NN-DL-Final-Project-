"""Gradio demo: upload a brain MRI slice (or an Arabic letter image) -> predicted class with probabilities.

Run:  python app/app.py        then open http://127.0.0.1:7860
The image goes through exactly the training preprocessing (grayscale, 64x64, /255).
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import cv2
import gradio as gr
import numpy as np
import tensorflow as tf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from config import DATASETS, IMG_SIZE  # noqa: E402

# Each model: committed copy in models/ first, else the run folder in results/ (not committed).
MODEL_SPECS = {
    "Brain MRI - Arch6 (paper model)": ("brain", "arch6"),
    "Brain MRI - Arch6 + augmentation (bonus)": ("brain", "arch6_aug"),
    "Arabic letters (AHCD) - Arch6 (paper model)": ("arabic", "arch6"),
    "Arabic letters (AHCD) - Arch6 + augmentation, no flip (bonus)": ("arabic", "arch6_aug_noflip"),
}


def find_weights(dataset, model):
    for p in [ROOT / "models" / f"{dataset}_{model}.keras",
              ROOT / "results" / dataset / f"{model}_s42_final" / "model.keras"]:
        if p.exists():
            return p
    return None


MODEL_SPECS = {name: {"path": find_weights(ds, m), "classes": DATASETS[ds]["classes"],
                      "img_size": IMG_SIZE}
               for name, (ds, m) in MODEL_SPECS.items() if find_weights(ds, m)}
if not MODEL_SPECS:
    raise FileNotFoundError("No trained model found: run ./run_experiments.sh 3 first.")
_loaded = {}


def get_model(name):
    if name not in _loaded:
        _loaded[name] = tf.keras.models.load_model(MODEL_SPECS[name]["path"])
    return _loaded[name]


def predict(image, model_name):
    if image is None:
        return {}
    spec = MODEL_SPECS[model_name]
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image
    x = cv2.resize(gray, (spec["img_size"], spec["img_size"])).astype("float32") / 255.0
    probs = get_model(model_name).predict(x[np.newaxis, ..., np.newaxis], verbose=0)[0]
    return {c: float(p) for c, p in zip(spec["classes"], probs)}


examples = []
test_dir = ROOT / "data" / "brain_tumor_mri" / "Testing"
for c in DATASETS["brain"]["classes"]:
    files = sorted((test_dir / c).glob("*.jpg"))[:1]
    examples += [[str(f), list(MODEL_SPECS)[0]] for f in files]

demo = gr.Interface(
    fn=predict,
    inputs=[gr.Image(type="numpy", label="Brain MRI slice or Arabic letter image"),
            gr.Radio(list(MODEL_SPECS), value=list(MODEL_SPECS)[0], label="Model")],
    outputs=gr.Label(num_top_classes=28, label="Prediction"),
    examples=examples or None,
    title="Compact CNN (Alonso-Ramirez et al., 2024) - brain MRI and Arabic letters",
    description=("Re-implementation of the compact CNN of Alonso-Ramirez et al. (Technologies, 2024), "
                 "trained on the Brain Tumor MRI dataset (glioma / meningioma / no tumour / pituitary) and on "
                 "the Arabic Handwritten Characters dataset (28 letters). Pick the model that matches the image. "
                 "Educational project - not a medical device."),
)

if __name__ == "__main__":
    demo.launch()
