# app.py
import os
import io
import zipfile
import base64
import numpy as np
import torch
import pydicom
from flask import Flask, request, jsonify, render_template
from matplotlib import pyplot as plt

app = Flask(__name__)

# --- Your model loading (replace with your actual model class and weights) ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class DummyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        # dummy layers for example
    def forward(self, x):
        # dummy prediction: random probability for malignancy
        return torch.rand(x.size(0), 2, device=x.device)

model = DummyModel().to(device)
model.eval()

def load_dicom_series_from_bytes(zip_bytes):
    # Extract dicoms from ZIP bytes
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as archive:
        dicom_files = [f for f in archive.namelist() if f.endswith('.dcm')]
        slices = []
        for dcm_file in dicom_files:
            with archive.open(dcm_file) as f:
                ds = pydicom.dcmread(f)
                slices.append(ds)
        slices = sorted(slices, key=lambda s: float(s.ImagePositionPatient[2]))
        return slices

def preprocess_volume(slices):
    # Convert slices to numpy array volume (D, H, W)
    volume = np.stack([s.pixel_array for s in slices])
    # Simple normalization
    volume = (volume - np.min(volume)) / (np.max(volume) - np.min(volume))
    return volume.astype(np.float32)

def dummy_nodule_detection(volume):
    # Placeholder: randomly pick 3 coordinates for nodules
    D, H, W = volume.shape
    coords = []
    for _ in range(3):
        z = np.random.randint(10, D-10)
        y = np.random.randint(20, H-20)
        x = np.random.randint(20, W-20)
        coords.append((z,y,x))
    return coords

def extract_patch(volume, center, size=32):
    z,y,x = center
    half = size // 2
    patch = volume[z-half:z+half, y-half:y+half, x-half:x+half]
    if patch.shape != (size, size, size):
        # Pad if needed (edges)
        patch = np.pad(patch, [(0, max(0,size-patch.shape[0])), 
                               (0, max(0,size-patch.shape[1])),
                               (0, max(0,size-patch.shape[2]))], mode='constant')
    return patch

def classify_and_gradcam(patch):
    # Convert to tensor batch (1,1,D,H,W)
    input_tensor = torch.tensor(patch).unsqueeze(0).unsqueeze(0).to(device)
    
    # Dummy classification probabilities (malignant prob = softmax)
    with torch.no_grad():
        logits = model(input_tensor)
        probs = torch.softmax(logits, dim=1)
    malignant_prob = probs[0,1].item()

    # Dummy Grad-CAM image (random heatmap)
    heatmap = np.random.rand(patch.shape[0], patch.shape[1])
    heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min())
    
    # Create overlay image for visualization
    fig, ax = plt.subplots(figsize=(4,4))
    ax.imshow(patch[patch.shape[0]//2], cmap='gray')  # middle slice
    ax.imshow(heatmap, cmap='jet', alpha=0.4)
    ax.axis('off')
    buf = io.BytesIO()
    plt.savefig(buf, format='png')
    plt.close(fig)
    buf.seek(0)
    img_bytes = buf.read()
    img_base64 = base64.b64encode(img_bytes).decode('utf-8')
    
    return malignant_prob, img_base64

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload():
    if 'dicomzip' not in request.files:
        return jsonify({"error": "No file part"}), 400
    file = request.files['dicomzip']
    if file.filename == '':
        return jsonify({"error": "No selected file"}), 400
    zip_bytes = file.read()

    slices = load_dicom_series_from_bytes(zip_bytes)
    volume = preprocess_volume(slices)
    nodules = dummy_nodule_detection(volume)

    results = []
    for center in nodules:
        prob, img = classify_and_gradcam(extract_patch(volume, center))
        if prob > 0.5:  # only malignant
            results.append({"probability": prob, "image": img})

    return jsonify(results)

if __name__ == '__main__':
    app.run(debug=True)
