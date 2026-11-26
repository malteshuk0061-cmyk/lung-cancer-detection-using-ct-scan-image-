"""Step 7: web demo. Upload a CT slice, get the class, probabilities and a heatmap.

Run from the project folder:
    streamlit run app/app.py
"""
import sys
from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from src.model import BACKBONES  # noqa: E402
from src.predict import predict  # noqa: E402
from src.gradcam import overlay  # noqa: E402

st.set_page_config(page_title="Lung CT classifier (research prototype)", layout="centered")
st.title("Lung CT slice classifier")
st.warning(
    "Research prototype only. Not a medical device. Not for diagnosis. "
    "A radiologist or oncologist must review every result."
)


@st.cache_resource
def load(model_path):
    backbone = next(k for k in BACKBONES if k in Path(model_path).name)
    _, pre = BACKBONES[backbone]
    return tf.keras.models.load_model(model_path), pre


models_found = sorted(config.MODELS_DIR.glob("*.keras"))
if not models_found:
    st.error("No trained model found in models/. Run src.train first.")
    st.stop()

choice = st.selectbox("Model", models_found, format_func=lambda p: p.name)
file = st.file_uploader("Upload a CT slice (JPG or PNG)", type=["jpg", "jpeg", "png"])

if file is not None:
    model, pre = load(str(choice))
    result = predict(model, pre, file.getvalue(), with_heatmap=True)

    st.image(result["image"], caption="Input (resized)", width=280)
    st.subheader(f"Prediction: {result['label']} ({result['confidence']:.0%})")
    if result["low_confidence"]:
        st.info(
            f"Low confidence (below {config.LOW_CONFIDENCE:.0%}). "
            "The model is unsure. Do not rely on this result."
        )
    st.bar_chart(result["probabilities"])
    st.image(overlay(result["image"].astype(np.uint8), result["heatmap"]),
             caption="Grad-CAM: where the model looked", width=280)
