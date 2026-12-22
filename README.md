# Multi-Region AI-Based Bone Fracture Detection Using X-Ray Images

An end-to-end Computer-Aided Diagnosis (CAD) educational application combining **7-region automatic body-part classification**, **YOLOv8 bounding-box fracture localization**, **FAISS medical RAG**, **Google Gemini AI (English & Telugu)**, and **ReportLab PDF reporting**.

## Supported Body Regions
1. **Hand** — Body-Part Classifier + Preserved 7-class YOLOv8n Detector (`models/hand_best.pt` / `best.pt`)
2. **Wrist** — Body-Part Classifier + ClearWrist YOLOv8n Detector (`models/wrist_best.pt`)
3. **Shoulder** — Body-Part Classifier (`MultiBoneX` + `FracAtlas`; awaiting additional bounding-box data for YOLO validation)
4. **Knee** — Body-Part Classifier (`MultiBoneX`; detector hook ready in `models/detector_registry.json`)
5. **Elbow** — Body-Part Classifier (`MultiBoneX`; detector hook ready in `models/detector_registry.json`)
6. **Arm (Forearm + Humerus)** — Body-Part Classifier (`MultiBoneX`; detector hook ready in `models/detector_registry.json`)
7. **Ankle** — Body-Part Classifier (`MultiBoneX`; detector hook ready in `models/detector_registry.json`)

*(Preserved legacy leg detector `models/leg_best.pt` remains intact in `models/`.)*

## Setup & Installation
Use the project virtual environment:
```powershell
D:\Major Project\.venv\Scripts\Activate.ps1
cd "D:\Major Project\Bone_Fracture_Detection_App"
pip install -r requirements.txt
```

## Training & Evaluation Workflows (CPU-Compatible & Resumable)
1. **Prepare & Audit Datasets:**
   ```powershell
   & "D:\Major Project\.venv\Scripts\python.exe" dataset_preparation.py --audit
   ```
2. **Train 7-Class Body-Part Classifier (MobileNetV3-Large):**
   ```powershell
   & "D:\Major Project\.venv\Scripts\python.exe" train_body_classifier.py --epochs 8 --batch-size 16
   ```
3. **Train Region YOLOv8 Fracture Detector (e.g., Wrist):**
   ```powershell
   & "D:\Major Project\.venv\Scripts\python.exe" train_fracture_detector.py --region wrist --epochs 12 --imgsz 512 --batch 4
   ```
4. **Import Additional Manual YOLO Datasets (`D:\Major Project\Datasets\manual_downloads\`):**
   ```powershell
   & "D:\Major Project\.venv\Scripts\python.exe" import_manual_dataset.py --source "D:\Major Project\Datasets\manual_downloads\knee_yolo" --region knee
   ```
5. **Evaluate All Validated Models:**
   ```powershell
   & "D:\Major Project\.venv\Scripts\python.exe" evaluate_models.py
   ```

## Run the Application
```powershell
cd "D:\Major Project\Bone_Fracture_Detection_App"
& "D:\Major Project\.venv\Scripts\streamlit.exe" run app.py
```

## Medical Disclaimer
This application is strictly for **educational and research purposes**. Model predictions and Gemini AI explanations are **not** a confirmed medical diagnosis. Always consult a qualified radiologist or orthopedic specialist.
