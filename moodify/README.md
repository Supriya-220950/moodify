# Moodify — Mood and Focus Playlist Recommender

Moodify is a full-stack machine learning music recommendation app built with **Python**, **Flask**, **Scikit-learn** (`StandardScaler`, `KMeans`, `cosine_similarity`), and **Vue.js 3**.

## Project Structure (14 Files)

```text
moodify/
├── backend/
│   ├── .env.example
│   ├── app.py               # Flask REST API + RecommendationService
│   ├── ml_pipeline.py       # Preprocessing, EDA, StandardScaler, K-Means & Cosine Similarity
│   ├── requirements.txt
│   └── test_moodify.py      # Pytest suite (ML + API + Integration)
├── frontend/
│   ├── index.html
│   ├── package.json
│   ├── vite.config.js
│   └── src/
│       ├── App.vue          # Complete Vue 3 UI (Home, Discover, Playlists, Favorites, About)
│       ├── api.js           # Fetch API client for Flask endpoints
│       ├── main.js
│       └── style.css
├── .gitignore
└── README.md
```

## Setup & Run Instructions

### 1. Install Dependencies
```bash
# Backend
python3 -m venv backend/.venv
backend/.venv/bin/pip install -r backend/requirements.txt

# Frontend
cd frontend
npm install
cd ..
```

### 2. Preprocess Dataset & Train ML Model
Download the [Spotify Tracks Dataset (Kaggle)](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset) and place the CSV inside `backend/dataset/` (e.g., `backend/dataset/dataset.csv`):

```bash
backend/.venv/bin/python -m backend.ml_pipeline --mode inspect
backend/.venv/bin/python -m backend.ml_pipeline --mode preprocess
backend/.venv/bin/python -m backend.ml_pipeline --mode train
```

### 3. Run Backend & Frontend
```bash
# Terminal 1: Flask API (http://127.0.0.1:5000)
backend/.venv/bin/python -m backend.app

# Terminal 2: Vue 3 Frontend (http://localhost:5173)
cd frontend && npm run dev
```

### 4. Run Tests
```bash
backend/.venv/bin/python -m pytest backend/test_moodify.py -v
```
