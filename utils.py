import torch
import torch.nn.functional as F
import numpy as np
import cv2
from PIL import Image
import matplotlib.pyplot as plt
from lime import lime_image
from skimage.segmentation import mark_boundaries
# Add to the end of utils.py

def plot_multiple_gradcams(image, models, names, layers, class_names, device='cpu'):
    """
    Backwards-compatible wrapper: returns the same matplotlib Figure that
    plot_gradcams currently produces.
    """
    return plot_gradcams(
        image=image,
        models=models,
        names=names,
        layers=layers,
        class_names=class_names,
        device=device
    )

class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model.eval()
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        target_layer.register_forward_hook(self._forward_hook)
        target_layer.register_backward_hook(self._backward_hook)

    def _forward_hook(self, _, __, output):
        self.activations = output.detach()

    def _backward_hook(self, _, grad_in, grad_out):
        self.gradients = grad_out[0].detach()

    def generate(self, x, target_class=None):
        x = x.requires_grad_(True)
        logits = self.model(x)
        if target_class is None:
            target_class = logits.argmax(dim=1).item()
        self.model.zero_grad()
        one_hot = torch.zeros_like(logits)
        one_hot[0, target_class] = 1
        logits.backward(gradient=one_hot, retain_graph=True)
        weights = self.gradients.mean(dim=(2,3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1)[0]
        cam = torch.relu(cam).cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        h, w = x.shape[2], x.shape[3]
        cam = cv2.resize(cam, (w, h))
        return cam, target_class

def plot_gradcams(image, models, names, layers, class_names, device='cpu'):
    image = image.convert('RGB').resize((224,224))
    img_np = np.array(image) / 255.0
    x = torch.tensor(img_np).permute(2,0,1).unsqueeze(0).float().to(device)
    rows = len(models)
    fig, axes = plt.subplots(rows, 2, figsize=(12, 5*rows))
    if rows == 1:
        axes = [axes]
    for i, (m, name, layer) in enumerate(zip(models, names, layers)):
        cam, pred = GradCAM(m, layer).generate(x)
        heatmap = cv2.applyColorMap((cam*255).astype('uint8'), cv2.COLORMAP_JET)
        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB) / 255.0
        overlay = 0.6 * img_np + 0.4 * heatmap
        axes[i][0].imshow(cam, cmap='jet')
        axes[i][0].set_title(f"{name} — Heatmap")
        axes[i][0].axis('off')
        axes[i][1].imshow(overlay)
        axes[i][1].set_title(f"{name}\nPredicted: {class_names[pred]}")
        axes[i][1].axis('off')
    plt.tight_layout()
    return fig

class LimeExplainer:
    def __init__(self, model, class_names, device='cpu'):
        self.model = model.eval().to(device)
        self.class_names = class_names
        self.device = device

    def batch_predict(self, imgs):
        imgs = imgs.astype('float32') / 255.0
        t = torch.tensor(imgs).permute(0,3,1,2).float().to(self.device)
        with torch.no_grad():
            probs = F.softmax(self.model(t), dim=1)
        return probs.cpu().numpy()

    def explain(self, img_np, samples=800, top=4):
        explainer = lime_image.LimeImageExplainer()
        explanation = explainer.explain_instance(img_np, self.batch_predict, top_labels=top, num_samples=samples)
        preds = self.batch_predict(img_np[np.newaxis,...])[0]
        return explanation, preds

def plot_lime(explanation, preds, image, class_names, features=5, save_path=None):
    plt.figure(figsize=(20,4))
    plt.subplot(1,5,1)
    plt.imshow(image); plt.title('Original'); plt.axis('off')
    for idx, cls in enumerate(explanation.top_labels[:4], start=2):
        temp, mask = explanation.get_image_and_mask(cls, positive_only=True, num_features=features)
        plt.subplot(1,5,idx)
        plt.imshow(mark_boundaries(temp, mask))
        plt.title(f"{class_names[cls]} — {preds[cls]:.3f}"); plt.axis('off')
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
