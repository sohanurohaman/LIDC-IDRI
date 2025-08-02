import os
import io
import zipfile
import base64
import numpy as np
import torch
import pydicom
import matplotlib.pyplot as plt
import shap
from flask import Flask, request, jsonify, render_template

app = Flask(__name__)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Dummy model for demonstration
class DummyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self, image_patch, clinical_vec):
        batch_size = clinical_vec.shape[0]
        return torch.rand(batch_size, 2, device=clinical_vec.device)

model = DummyModel().to(device)
model.eval()

feature_names = ["size_mm", "spiculation", "texture", "margin", "sphericity", "lobulation", "malignancy/fuzzy"]

def get_pixels_hu(slices):
    volume = np.stack([s.pixel_array for s in slices]).astype(np.float32)
    return volume

def parse_nodules_with_roi(xml_path=None):
    # Dummy nodules
    return [
        {"rois": [{"coords": np.array([[50,50],[60,50],[60,60],[50,60]]), "z": 20}]},
        {"rois": [{"coords": np.array([[30,30],[40,30],[40,40],[30,40]]), "z": 40}]},
    ]

def decide_label_with_fuzzy(nodule, spacing=None):
    return 1  # All malignant for demo

def extract_fuzzy_vector(nodule, spacing=None):
    return np.array([10.0, 2.0, 0.5, 0.1, 0.2, 0.3, 0.7])

def generate_combined_shap_plot(dicom_slice, coords, center_x, center_y, dicom_filename, nodule_index, fuzzy_vec, shap_vals, feature_names):
    fig, axes = plt.subplots(1, 2, figsize=(15,7))

    axes[0].imshow(dicom_slice, cmap='gray')
    axes[0].scatter(coords[:,0], coords[:,1], c='yellow', s=10, label='ROI (XML)')
    axes[0].scatter(center_x, center_y, c='red', marker='x', s=100, label='Nodule Center')
    axes[0].set_title(f"{dicom_filename}\nMalignant Nodule #{nodule_index+1} | Center: ({center_x:.1f}, {center_y:.1f})")
    axes[0].axis('off')
    axes[0].legend(loc='upper right')

    shap.summary_plot(shap_vals, np.array(fuzzy_vec).reshape(1,-1),
                      feature_names=feature_names,
                      plot_type="bar",
                      show=False,
                      color_bar=False,
                      plot_size=(6,5),
                      max_display=len(feature_names),
                      ax=axes[1])
    axes[1].set_title("SHAP Explanation (clinical features)")

    plt.tight_layout()
    buf = io.BytesIO()
    plt.savefig(buf, format='png')
    plt.close(fig)
    buf.seek(0)
    img_bytes = buf.read()
    img_base64 = base64.b64encode(img_bytes).decode('utf-8')
    return img_base64

def load_dicom_series_from_bytes(zip_bytes):
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as archive:
        dicom_files = [f for f in archive.namelist() if f.endswith('.dcm')]
        slices = []
        for f in dicom_files:
            with archive.open(f) as file:
                ds = pydicom.dcmread(file)
                slices.append(ds)
        slices = sorted(slices, key=lambda s: float(s.ImagePositionPatient[2]))
        return slices

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload():
    try:
        if 'dicomzip' not in request.files:
            return jsonify({"error": "No file part"}), 400
        file = request.files['dicomzip']
        if file.filename == '':
            return jsonify({"error": "No selected file"}), 400
        zip_bytes = file.read()

        slices = load_dicom_series_from_bytes(zip_bytes)
        if not slices:
            return jsonify({"error": "No DICOM files found in ZIP"}), 400

        image_hu = get_pixels_hu(slices)
        nodules = parse_nodules_with_roi()
        results = []

        for i, nodule in enumerate(nodules):
            label = decide_label_with_fuzzy(nodule)
            if label != 1:
                continue

            best_roi = max(nodule['rois'], key=lambda r: len(r['coords']))
            coords = best_roi['coords']
            slice_idx = int(best_roi['z'])
            if slice_idx >= image_hu.shape[0]:
                slice_idx = 0
            dicom_slice = image_hu[slice_idx]
            dicom_filename = f"Slice {slice_idx}"

            center_x, center_y = np.mean(coords, axis=0)
            fuzzy_vec = extract_fuzzy_vector(nodule)

            def model_clinonly(X):
                X_torch = torch.tensor(X, dtype=torch.float32).to(device)
                dummy_patch = torch.zeros((X.shape[0], 1, 32, 32, 32), dtype=torch.float32).to(device)
                out = model(dummy_patch, X_torch)
                return torch.softmax(out, dim=1)[:,1].detach().cpu().numpy()

            explainer = shap.KernelExplainer(model_clinonly, np.zeros((1,len(fuzzy_vec))))
            shap_vals = explainer.shap_values(np.array(fuzzy_vec).reshape(1,-1))

            img_base64 = generate_combined_shap_plot(dicom_slice, coords, center_x, center_y,
                                                     dicom_filename, i, fuzzy_vec, shap_vals, feature_names)

            results.append({"image": img_base64})

        return jsonify(results)

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True)
