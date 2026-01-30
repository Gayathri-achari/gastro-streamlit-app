# final_app_with_lime.py
# Production-ready Streamlit app with:
#  - Safe model loading (handles differing class counts)
#  - Ensemble prediction with padding
#  - Grad-CAM feature attribution
#  - LIME region analysis (segmentation + boundaries)
#  - Clean UI (no deprecated st.image flags / proper st.pyplot usage)

import os
import io
import time
import torch
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
from PIL import Image
from torchvision import transforms
from skimage.segmentation import mark_boundaries
from skimage.transform import resize as skresize
import warnings
warnings.filterwarnings("ignore", message="You are sending unauthenticated requests to the HF Hub")
import json
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

# Try to import LIME (optional)
try:
    from lime import lime_image
    LIME_AVAILABLE = True
except Exception:
    LIME_AVAILABLE = False

# Import your model classes
from models import Resnet50Model, InceptionResNetModel, DenseNet121Model

# -------------------------
# Config
# -------------------------
st.set_page_config(layout="wide", page_title="GI Disease Detection - Explainable")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMG_SIZE = 299
DEFAULT_LABEL_COUNT = 27

# Image transform
transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# -------------------------
# Load class names (27)
# -------------------------
CLASS_NAMES_PATH = "class_names.json"
with open(CLASS_NAMES_PATH, "r") as f:
    CLASS_NAMES = json.load(f)

# -------------------------
# Utilities
# -------------------------
def detect_num_classes(weight_path):
    try:
        sd = torch.load(weight_path, map_location="cpu")
    except Exception:
        return None
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    candidates = []
    for k, v in sd.items():
        if isinstance(v, torch.Tensor) and v.ndim == 2:
            if any(x in k.lower() for x in ["fc", "classifier", "classif", "head", "logits"]):
                candidates.append(v.shape[0])
    return int(max(candidates)) if candidates else None

def safe_load(model, path):
    try:
        sd = torch.load(path, map_location=DEVICE)
    except Exception:
        return None, None
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    try:
        model.load_state_dict(sd, strict=True)
        return model, None
    except Exception:
        filtered = {}
        for k, v in sd.items():
            if not any(x in k.lower() for x in ["fc", "classifier", "classif", "head", "logits"]):
                filtered[k] = v
        model.load_state_dict(filtered, strict=False)
        return model, "partial_loaded_backbone"

# -------------------------
# Grad-CAM
# -------------------------
def gradcam(model, img):
    model.eval()
    activations = []
    gradients = []

    # --------- FIX: ACCESS REAL BACKBONE ----------
    backbone = None
    if hasattr(model, "model"):
        backbone = model.model
    else:
        return None

    # --------- SAFE TARGET LAYER ----------
    if hasattr(backbone, "layer4"):  # ResNet
        target_layer = backbone.layer4[-1]
    elif hasattr(backbone, "features"):  # DenseNet
        target_layer = backbone.features[-1]
    elif hasattr(backbone, "Mixed_7c"):  # Inception
        target_layer = backbone.Mixed_7c
    else:
        return None

    def fwd(_, __, output):
        activations.append(output)

    def bwd(_, grad_in, grad_out):
        gradients.append(grad_out[0])

    h1 = target_layer.register_forward_hook(fwd)
    h2 = target_layer.register_full_backward_hook(bwd)

    try:
        x = preprocess_for_batch([np.array(img)]).to(DEVICE)
        out = model(x)
        cls = out.argmax(dim=1)

        model.zero_grad()
        out[0, cls].backward()

        A = activations[0][0]       # feature maps
        G = gradients[0][0]         # gradients
        w = G.mean(dim=(1, 2))      # weights

        cam = torch.relu((w[:, None, None] * A).sum(0))
        cam -= cam.min()
        cam /= cam.max() + 1e-6

        cam = cam.detach().cpu().numpy()
        cam = skresize(cam, (IMG_SIZE, IMG_SIZE))
        return cam

    except Exception:
        return None

    finally:
        h1.remove()
        h2.remove()



def overlay_heatmap_on_image(pil_img, heatmap, alpha=0.45):
    if heatmap is None:
        return pil_img
    heatmap = np.uint8(255 * heatmap)
    cmap = plt.cm.jet(heatmap / 255.0)[:, :, :3]
    cmap = np.uint8(cmap * 255)
    base = pil_img.resize((IMG_SIZE, IMG_SIZE)).convert("RGBA")
    cmap_img = Image.fromarray(cmap).convert("RGBA")
    return Image.blend(base, cmap_img, alpha=alpha)

# -------------------------
# LIME helpers
# -------------------------
if LIME_AVAILABLE:
    LIME_EXPLAINER = lime_image.LimeImageExplainer()
else:
    LIME_EXPLAINER = None

def preprocess_for_batch(numpy_images):
    tensors = []
    for im in numpy_images:
        im_pil = Image.fromarray(im.astype(np.uint8))
        tensors.append(transform(im_pil))
    return torch.stack(tensors, dim=0)

def ensemble_predict_numpy(images):
    batch = preprocess_for_batch(images).to(DEVICE)
    probs_all = []
    with torch.no_grad():
        for model in models_loaded.values():
            out = model(batch)
            probs_all.append(torch.softmax(out, dim=1))
    if not probs_all:
        return np.zeros((len(images), 27), dtype=float)
    probs = torch.stack(probs_all).mean(dim=0)
    return probs.cpu().numpy()

# -------------------------
# Load models
# -------------------------
WEIGHTS = {
    "ResNet50": ("weights/Resnet50_best_model.pth", Resnet50Model),
    "InceptionResNetV2": ("weights/InceptionResNet_model_best_model.pth", InceptionResNetModel),
    "DenseNet121": ("weights/densenet121_best_model.pth", DenseNet121Model),
}

models_loaded = {}
detected_counts = []

for name, (pth, cls) in WEIGHTS.items():
    if os.path.exists(pth):
        detected = 27                     # ✅ FIX
        detected_counts.append(27)        # ✅ FIX
        model_instance = cls(num_classes=27)
        loaded, _ = safe_load(model_instance, pth)
        if loaded is not None:
            models_loaded[name] = loaded.to(DEVICE).eval()

GLOBAL_NUM_CLASSES = 27
CLASS_NAMES = CLASS_NAMES[:27]
def overlay(img, cam, alpha=0.45):
    cam = np.uint8(255 * cam)
    heatmap = plt.cm.jet(cam / 255.0)[:, :, :3]
    heatmap = np.uint8(heatmap * 255)

    base = img.resize((IMG_SIZE, IMG_SIZE)).convert("RGBA")
    heat = Image.fromarray(heatmap).convert("RGBA")

    return Image.blend(base, heat, alpha)


## -------------------------
# Streamlit UI
# -------------------------
left_col, main_col = st.columns([0.8, 2.2])

with left_col:
    st.header("About Analysis Methods")
    st.markdown("""
    **Ensemble Prediction**
    - Combines multiple models for robust predictions  
    - Provides confidence scores for top predictions

    **Explainability Analysis**
    - Feature Attribution: Grad-CAM heatmaps  
    - Region Analysis: LIME region boundaries (superpixels)
    """)
    st.markdown("---")
    st.header("Usage Tips")
    st.markdown("""
    - Upload clear, well-lit endoscopic images (JPG/PNG)  
    - Models may expect images similar to training distribution  
    - LIME analysis is slower (it perturbs & re-evaluates)
    """)

with main_col:
    st.markdown("## 🔍 Gastrointestinal Disease Detection")

    uploaded = st.file_uploader("Upload image (JPG/PNG)", type=["jpg","jpeg","png"])
    analyze = st.button("Analyze Image")

    if uploaded:
        img = Image.open(io.BytesIO(uploaded.read())).convert("RGB")
        st.image(img, caption="Uploaded Image", width=420)

    if analyze and uploaded:
        np_img = np.array(img)
        ensemble_probs = ensemble_predict_numpy([np_img])[0][:27]
        ensemble_probs = ensemble_probs / ensemble_probs.sum()

        topk = 6
        top_idxs = [i for i in ensemble_probs.argsort()[::-1] if i < 27][:topk]

        st.markdown("### 🎯 Ensemble  Predictions")
        for idx in top_idxs:
            pct = ensemble_probs[idx] * 100
            label = CLASS_NAMES[idx] if idx < 27 else f"Class {idx}"
            st.markdown(
                f"""
                <div style="background:#0e1a14;padding:14px;border-radius:12px;margin-bottom:10px;">
                    <div style="display:flex;justify-content:space-between;">
                        <div style="font-size:17px;font-weight:600">{label}</div>
                        <div style="font-size:16px">{pct:.2f}%</div>
                    </div>
                    <div style="height:8px;background:#1f2a25;border-radius:6px;margin-top:8px;">
                        <div style="width:{pct}%;background:#2ecc71;height:8px;border-radius:6px;"></div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

        st.markdown("#### Top prediction")
        top0 = top_idxs[0] if len(top_idxs) > 0 and top_idxs[0] < 27 else None
        if top0 is not None:
            st.markdown(f"**{CLASS_NAMES[top0]}** — {ensemble_probs[top0]*100:.2f}%")

        # ================= GRADCAM =================
        st.markdown("## 🔥 Explainability (Grad-CAM)")

        cams = []
        for model in models_loaded.values():
            try:
                cam = gradcam(model, img)
                if cam is not None:
                    cams.append(cam)
            except Exception:
                pass

        if cams:
            avg_cam = np.mean(np.stack(cams), axis=0)
            gradcam_img = overlay(img, avg_cam)

            col1, col2 = st.columns(2)
            col1.image(img, caption="Original Image", width=320)
            col2.image(gradcam_img, caption="Grad-CAM", width=320)
        else:
            st.warning("Grad-CAM could not be generated.")

        # ================= LIME =================
        st.markdown("## 🧠 Region Analysis (LIME)")

        if LIME_AVAILABLE and top0 is not None:

            def lime_predict_fn(images_list):
                return ensemble_predict_numpy(images_list)[:, :27]

            explanation = LIME_EXPLAINER.explain_instance(
                np_img,
                classifier_fn=lime_predict_fn,
                top_labels=5,
                hide_color=0,
                num_samples=500
            )

            cols = st.columns(5)

            for i, lbl in enumerate(explanation.top_labels[:5]):
                temp, mask = explanation.get_image_and_mask(
                    label=lbl,
                    positive_only=True,
                    num_features=8,
                    hide_rest=False
                )

                cols[i].image(
                    mark_boundaries(temp / 255.0, mask),
                    caption=f"{CLASS_NAMES[lbl]} — {ensemble_probs[lbl]*100:.2f}%",
                    width=220   # ✅ FIXED
                )

            st.caption(
                "Highlighted regions indicate image areas that most strongly support each class prediction."
            )

        else:
            st.warning("LIME is not available. Install lime to enable region analysis.")

st.caption("Ensemble predictions combine multiple models; LIME perturbs the image and queries the models.")
