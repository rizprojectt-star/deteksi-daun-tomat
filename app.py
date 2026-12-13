# Aplikasi web klasifikasi penyakit daun tomat (versi TFLite - ringan)
# Jalankan:  streamlit run app.py
# Butuh file di folder yang sama: model.tflite dan class_names.json (atau labels.txt)

import json
import os

import numpy as np
import streamlit as st
from PIL import Image

try:
    from ai_edge_litert.interpreter import Interpreter
except ImportError:                      # fallback kalau yang terpasang tensorflow
    import tensorflow as tf
    Interpreter = tf.lite.Interpreter

st.set_page_config(page_title="Deteksi Penyakit Daun Tomat", page_icon="🍅", layout="centered")


@st.cache_resource
def load_model():
    interp = Interpreter(model_path="model.tflite")
    interp.allocate_tensors()
    if os.path.exists("class_names.json"):
        with open("class_names.json") as f:
            names = json.load(f)
    else:
        with open("labels.txt") as f:
            names = [l.strip() for l in f if l.strip()]
    return interp, names


def predict(interp, img):
    inp = interp.get_input_details()[0]
    out = interp.get_output_details()[0]
    h, w = int(inp["shape"][1]), int(inp["shape"][2])
    img = img.convert("RGB").resize((w, h), Image.BILINEAR)
    x = np.expand_dims(np.asarray(img, dtype=np.float32), 0)  # piksel 0-255, preprocessing ada di dalam model
    interp.set_tensor(inp["index"], x)
    interp.invoke()
    return interp.get_tensor(out["index"])[0]


st.title("🍅 Deteksi Penyakit Daun Tomat")
st.caption("Upload foto satu daun tomat (usahakan daun memenuhi gambar).")

interp, CLASS_NAMES = load_model()

src = st.radio("Sumber gambar", ["Upload file", "Kamera"], horizontal=True)
file = st.file_uploader("Pilih gambar", type=["jpg", "jpeg", "png"]) if src == "Upload file" else st.camera_input("Ambil foto")

if file is not None:
    img = Image.open(file)
    st.image(img, caption="Gambar input", use_container_width=True)

    probs = predict(interp, img)
    top = int(np.argmax(probs))

    st.subheader(f"Hasil: **{CLASS_NAMES[top]}**")
    st.metric("Keyakinan", f"{probs[top]:.1%}")

    st.write("Probabilitas tiap kelas:")
    for i in np.argsort(probs)[::-1]:
        st.progress(float(probs[i]), text=f"{CLASS_NAMES[i]} — {probs[i]:.1%}")
