import streamlit as st
from fastai.vision.all import load_learner, PILImage
from fastai.vision.all import *
from PIL import Image
import io

st.set_page_config(page_title="Food Classifier", layout="centered")

def extract_food(path):
    path_parts_list = str(path).split("/")
    return path_parts_list[-2]

@st.cache_resource
def get_model():
    return load_learner("models/food_classifier_model_fastai_2_7_19.pkl")

learn = get_model()

st.title("Food Classifier")
st.write("Upload an image and I’ll predict what food it is.")

uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

if uploaded is not None:
    img_bytes = uploaded.read()
    pil_img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    st.image(pil_img, caption="Uploaded image", use_container_width=True)

    fastai_img = PILImage.create(pil_img)
    pred_class, pred_idx, probs = learn.predict(fastai_img)

    conf = float(probs[int(pred_idx)]) * 100.0
    st.subheader("Prediction")
    st.write(f"**{pred_class}**")
    st.write(f"Confidence: **{conf:.2f}%**")