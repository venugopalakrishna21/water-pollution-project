# 💧 Smart Wastewater Monitor

**AI-powered industrial wastewater quality classification system**
*Team Pootugallu — CINTEL & NWC*

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-green?logo=fastapi&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-ML-orange?logo=xgboost)
![License](https://img.shields.io/badge/License-MIT-yellow)

## 🚀 Overview

Smart Wastewater Monitor is a full-stack web application that uses machine learning to classify industrial wastewater quality into three categories — **Safe**, **Moderate**, and **Critical** — and provides actionable treatment recommendations in real-time.

### Key Features

- 🧠 **XGBoost ML Model** — Trained on 6 water quality parameters (pH, TDS, DO, Temperature, BOD, COD)
- ⚡ **Real-time Predictions** — Sub-millisecond inference via FastAPI backend
- 📊 **Interactive Dashboard** — Beautiful dark-mode UI with Chart.js visualizations
- 🚨 **Critical Alerts** — Instant visual alerts for dangerous water quality readings
- 💊 **Treatment Recommendations** — AI-generated treatment suggestions per classification
- 📈 **Parameter History** — Live tracking charts for all 6 water parameters

## 🛠️ Tech Stack

| Layer       | Technology       |
|-------------|-----------------|
| Frontend    | HTML5, CSS3, JavaScript, Chart.js |
| Backend     | FastAPI, Uvicorn |
| ML Model    | XGBoost, scikit-learn |
| Data        | Pandas, NumPy   |

## 📁 Project Structure

```
wastewater_monitor/
├── main.py              # FastAPI backend + API endpoints
├── train.py             # XGBoost training pipeline
├── generate_data.py     # Synthetic dataset generator
├── index.html           # Frontend dashboard (served by FastAPI)
├── model.pkl            # Trained XGBoost model
├── scaler.pkl           # StandardScaler for feature normalization
├── requirements.txt     # Python dependencies
├── Procfile             # Deployment process file
├── render.yaml          # Render deployment blueprint
└── runtime.txt          # Python version specification
```

## ⚡ Quick Start

### 1. Clone the repository

```bash
git clone https://github.com/venugopalakrishna21/smart-wastewater-monitor.git
cd smart-wastewater-monitor
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Generate data & train model (if model.pkl doesn't exist)

```bash
python generate_data.py
python train.py
```

### 4. Run the application

```bash
python main.py
```

Open **http://localhost:8000** in your browser.

## 🌐 API Endpoints

| Method | Endpoint   | Description                        |
|--------|------------|-------------------------------------|
| GET    | `/`        | Serves the dashboard UI            |
| GET    | `/health`  | Health check + model status        |
| POST   | `/predict` | Classify water quality from params |
| GET    | `/docs`    | Swagger API documentation          |

### Example Prediction Request

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"pH": 7.2, "TDS": 350, "DO": 6.5, "Temperature": 25, "BOD": 3, "COD": 45}'
```

### Example Response

```json
{
  "classification": "Safe",
  "probabilities": {"Critical": 0.12, "Moderate": 2.35, "Safe": 97.53},
  "treatment": "Standard filtration — water quality is within safe limits.",
  "inference_time_ms": 0.45
}
```

## 🚀 Deployment (Render)

1. Push this repo to GitHub
2. Go to [render.com](https://render.com) → **New Web Service**
3. Connect your GitHub repo
4. Render will auto-detect `render.yaml` and configure everything
5. Click **Deploy** — your app will be live!

## 📊 Model Performance

The XGBoost classifier achieves **~99%+ accuracy** on the test set across all three classes (Safe, Moderate, Critical), with balanced precision and recall.

## 👥 Team Pootugallu

Built with ❤️ for CINTEL & NWC

---

*© 2026 Team Pootugallu. All rights reserved.*
