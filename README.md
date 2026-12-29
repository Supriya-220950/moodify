# Moodify — Mood and Focus Playlist Recommender

Moodify is a full-stack, machine-learning-powered music discovery application that recommends songs based on a user's **mood**, **activity**, and **audio feature preferences** using **StandardScaler**, **K-Means Clustering**, and **Cosine Similarity**.

---

## 1. Problem Statement

Finding music that fits a specific mental state or task—such as deep studying, late-night coding, or a high-intensity workout—often requires manual searching or relying on opaque black-box feeds. Moodify bridges human-readable moods and activities with quantitative Spotify audio features (`tempo`, `energy`, `acousticness`, `danceability`, `valence`) to generate transparent, feature-driven recommendations.

## 2. Project Objectives

- Build a real, reproducible unsupervised machine learning recommendation pipeline (no hardcoded song lists or random outputs).
- Clean and analyze the Kaggle Spotify Tracks dataset before model training.
- Group tracks using `StandardScaler` and `KMeans` clustering without assuming fixed cluster IDs correspond to moods.
- Rank candidate tracks using `cosine_similarity` against blended mood, activity, and custom slider preferences.
- Expose recommendations through a validated Flask REST API and a responsive, accessible Vue.js 3 frontend.

## 3. Key Features

- **Data Inspection, Cleaning & EDA**: Automated inspection (`explore_dataset.py`), range/duplicate cleaning (`preprocess.py`), and 10 total EDA/evaluation visualizations saved to `backend/eda/`.
- **ML Recommendation Engine**: Silhouette-evaluated `KMeans` clustering + `StandardScaler` + `cosine_similarity` ranking persisted via `joblib`.
- **Mood & Activity Mapping**: Supports 6 moods (*Happy, Sad, Calm, Energetic, Relaxed, Motivated*) and 6 activities (*Studying, Coding, Deep Focus, Workout, Relaxation, Entertainment*), plus optional custom slider overrides.
- **Flask REST API**: Standardized `{ success, message, data }` responses, strict input validation, and environment-configurable CORS.
- **Vue.js 3 Dashboard**: Dark violet/blue streaming-inspired UI with Home, Discover, My Playlists, Favorites, and About sections, loading/empty/error states, and `localStorage` persistence for Favorites and Playlists.

---

## 4. Technology Stack

| Layer | Technologies |
| :--- | :--- |
| **Frontend** | Vue.js 3 (Composition API), Vite, JavaScript, CSS3, Lucide Icons (`lucide-vue-next`) |
| **Backend** | Python 3.10+, Flask, Flask-CORS |
| **Machine Learning & Data** | Pandas, NumPy, Scikit-learn (`StandardScaler`, `KMeans`, `cosine_similarity`, `silhouette_score`), Joblib, Matplotlib, Seaborn |
| **Testing** | Pytest, Flask Test Client |

---

## 5. System Architecture

```mermaid
flowchart LR
    U["User (Browser)"] --> V["Vue 3 + Vite Frontend (:5173)"]
    V -->|"HTTP /api/* (Vite Proxy)"| F["Flask REST API (:5000)"]
    F -->|"Validates JSON & Bounds"| S["RecommendationService"]
    S -->|"Reuses Loaded Artifacts"| M["MoodifyRecommender"]
    M -->|"1. Build Target Vector"| P["mood_mapping.py"]
    M -->|"2. Scale Features"| SC["StandardScaler (Joblib)"]
    M -->|"3. Predict Cluster"| KM["K-Means Model (Joblib)"]
    M -->|"4. Rank Tracks"| CS["Cosine Similarity"]
    CS -->|"Top-N Tracks + Scores"| F
    F -->|"{ success, message, data }"| V
    V -->|"Save Favorites & Playlists"| LS["Browser localStorage"]
```

For deeper architectural notes, see [docs/architecture.md](docs/architecture.md).

---

## 6. Machine Learning Workflow

### Dataset Information & Source
- **Dataset**: [Spotify Tracks Dataset by Maharshi Pandya (Kaggle)](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset)
- **Target Location**: Place the downloaded CSV inside `backend/dataset/` (e.g., `backend/dataset/dataset.csv`).
- **Selected Audio Features**: `tempo`, `energy`, `acousticness`, `danceability`, `valence`.
- **Preserved Metadata**: `track_name`, `artists`, `track_id`, `album_name`, `track_genre`, `popularity`, `duration_ms` (where present).

### Data Preprocessing Steps (`backend/ml/preprocess.py`)
1. Removes unnamed index columns and trims whitespace on `track_name` and `artists`.
2. Coerces the 5 audio features to numeric and converts `+/-inf` to `NaN`.
3. Drops rows missing essential fields (`track_name`, `artists`, or any of the 5 audio features) rather than blindly imputing `0`.
4. Filters out invalid ranges (`0 < tempo <= 250` BPM; `0.0 <= energy, acousticness, danceability, valence <= 1.0`).
5. Deduplicates by `track_id` (when present) and case-insensitive `(track_name, artists)`.
6. Saves `backend/dataset/spotify_cleaned.csv` and generates 6 EDA plots in `backend/eda/`.

### Why `StandardScaler`?
`tempo` spans roughly `30–250` BPM, whereas `energy`, `acousticness`, `danceability`, and `valence` lie in `[0.0, 1.0]`. `StandardScaler` standardizes every feature to zero mean and unit variance so `tempo` does not dominate distance and similarity calculations. The fitted scaler is saved to `backend/models/scaler.joblib` and reused at inference time.

### K-Means Clustering & Silhouette Selection
`train_model.py` tests candidate cluster counts (`k = 3..8`, `random_state=42`, `n_init=10`) using the **Silhouette Score** and selects the highest-scoring `k`. Each cluster's inverse-transformed centroid and mean audio values are analyzed dynamically to produce approximate, human-readable labels (such as *Deep Focus & Study* or *High-Energy Workout*) saved in `backend/models/cluster_summary.json`.

### Cosine Similarity Ranking
At query time, `MoodifyRecommender` scales the user's target feature vector with the saved `StandardScaler`, predicts the closest K-Means cluster, and computes `cosine_similarity` against tracks in that cluster (expanding to adjacent clusters only if `limit` exceeds the primary cluster size), returning deduplicated tracks sorted by descending similarity.

### Mood and Activity Preference Mapping (`backend/ml/mood_mapping.py`)
- **Moods**: `Happy`, `Sad`, `Calm`, `Energetic`, `Relaxed`, `Motivated`
- **Activities**: `Studying`, `Coding`, `Deep Focus`, `Workout`, `Relaxation`, `Entertainment`
- Selecting both blends their target audio profiles (50/50); enabling **Fine-tune sliders** lets users override any of the 5 features before querying.

---

## 7. Project Folder Structure

```text
moodify/
├── backend/
│   ├── app/
│   │   ├── routes/
│   │   │   ├── __init__.py
│   │   │   └── recommendation_routes.py
│   │   ├── services/
│   │   │   ├── __init__.py
│   │   │   └── recommendation_service.py
│   │   ├── __init__.py
│   │   └── config.py
│   ├── dataset/               # Place Kaggle CSV here; outputs spotify_cleaned.csv
│   ├── eda/                   # Generated EDA & cluster evaluation plots (.png)
│   ├── ml/
│   │   ├── clustering.py
│   │   ├── config.py
│   │   ├── evaluate_model.py
│   │   ├── explore_dataset.py
│   │   ├── mood_mapping.py
│   │   ├── preprocess.py
│   │   ├── recommender.py
│   │   └── train_model.py
│   ├── models/                # Saved Joblib artifacts & cluster_summary.json
│   ├── tests/
│   ├── .env.example
│   ├── requirements.txt
│   └── run.py
├── docs/
│   ├── screenshots/
│   ├── RESUME_DESCRIPTION.md
│   ├── api_reference.md
│   ├── architecture.md
│   ├── ml_workflow.md
│   └── testing.md
├── frontend/
│   ├── src/
│   │   ├── components/        # Navbar, HeroSection, MoodSelector, ActivitySelector, etc.
│   │   ├── services/api.js
│   │   ├── App.vue
│   │   ├── main.js
│   │   └── style.css
│   ├── index.html
│   ├── package.json
│   └── vite.config.js
├── .gitignore
├── pytest.ini
└── README.md
```

---

## 8. Installation & Startup Instructions

### 1. Backend Setup
```bash
cd /home/user/Desktop/moodify
python3 -m venv backend/.venv
backend/.venv/bin/pip install -r backend/requirements.txt
```

### 2. Dataset Preprocessing & Model Training (Required Once)
Download the Kaggle CSV and place it in `backend/dataset/` (e.g., `backend/dataset/dataset.csv`), then run:
```bash
# Inspect raw dataset
backend/.venv/bin/python -m backend.ml.explore_dataset

# Clean dataset -> backend/dataset/spotify_cleaned.csv & generate EDA plots
backend/.venv/bin/python -m backend.ml.preprocess

# Train StandardScaler + K-Means -> backend/models/ & generate cluster plots
backend/.venv/bin/python -m backend.ml.train_model
```

### 3. Start the Flask Backend (Terminal 1)
```bash
cd /home/user/Desktop/moodify
backend/.venv/bin/python -m backend.run
```
Runs on `http://127.0.0.1:5000` (see `backend/.env.example` for `PORT`, `FLASK_ENV`, `CORS_ORIGINS`, and `MODELS_DIR`).

### 4. Start the Vue.js 3 Frontend (Terminal 2)
```bash
cd /home/user/Desktop/moodify/frontend
npm install
npm run dev
```
Open `http://localhost:5173`. Vite proxies `/api/*` requests to Flask on port `5000`.

---

## 9. API Endpoint Documentation

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Returns API status and `model_loaded` flag |
| `GET` | `/api/moods` | Returns supported moods and target audio features |
| `GET` | `/api/activities` | Returns supported activities and target audio features |
| `GET` | `/api/genres` | Returns distinct dataset genres if `track_genre` exists |
| `POST` | `/api/recommend` | Validates `{ mood, activity, preferences, limit }` and returns ranked tracks |

Full request/response schemas and status codes are documented in [docs/api_reference.md](docs/api_reference.md).

---

## 10. Testing Instructions

```bash
# Run all 25 backend, ML, and integration tests
cd /home/user/Desktop/moodify
backend/.venv/bin/pytest -v

# Verify frontend production build
cd /home/user/Desktop/moodify/frontend
npm run build
```

See [docs/testing.md](docs/testing.md) for the full test breakdown and manual verification checklist.

---

## 11. Screenshots

See [docs/screenshots/README.md](docs/screenshots/README.md). Genuine screenshots should be captured after placing the Kaggle Spotify Tracks CSV in `backend/dataset/` and running `preprocess.py` and `train_model.py`.

---

## 12. Current Limitations

- **Audio-Only Signals**: Recommendations rely on 5 acoustic features and do not analyze lyrics, vocal language, or user listening history.
- **No Audio Playback**: Track cards display metadata and audio characteristics; no external streaming playback or Spotify OAuth sync is integrated.
- **Local Storage Only**: Favorites and custom playlists are stored in the browser's `localStorage` rather than a backend database.
- **Dataset Prerequisite**: The Kaggle CSV is not bundled in the repository and must be downloaded before training.

## 13. Future Improvements

*(Proposed enhancements, not yet implemented)*
- Optional streaming provider API integration (subject to API access and licensing) for track previews and playlist export.
- User authentication and database-backed playlists.
- Feedback loop (re-ranking based on liked/skipped tracks) and richer NLP/lyric embeddings.
- Additional clustering validation metrics (e.g., Davies-Bouldin index, elbow plots).

---

## 14. Credits & Dataset Attribution

- **Dataset**: [Spotify Tracks Dataset](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset) by Maharshi Pandya on Kaggle.
- **Libraries**: Scikit-learn, Pandas, NumPy, Joblib, Matplotlib, Seaborn, Flask, Flask-CORS, Vue.js 3, Vite, Lucide Icons.
