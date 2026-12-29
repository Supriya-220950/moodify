"""Consolidated ML pipeline for Moodify (Phases 1 & 2).

Supports:
- Phase 1: Dataset inspection, cleaning, and EDA visualization (--mode inspect | preprocess)
- Phase 2: StandardScaler, K-Means clustering with silhouette evaluation,
           mood/activity preference mapping, and Cosine Similarity recommendations (--mode train)
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler

BACKEND_DIR = Path(__file__).resolve().parent
DATASET_DIR = BACKEND_DIR / "dataset"
CLEANED_DATASET_PATH = DATASET_DIR / "spotify_cleaned.csv"
MODELS_DIR = BACKEND_DIR / "models"
EDA_DIR = BACKEND_DIR / "eda"

AUDIO_FEATURES = ["tempo", "energy", "acousticness", "danceability", "valence"]
METADATA_COLUMNS = ["track_id", "track_name", "artists", "album_name", "track_genre", "popularity", "duration_ms"]
FEATURE_BOUNDS = {
    "tempo": (30.0, 250.0),
    "energy": (0.0, 1.0),
    "acousticness": (0.0, 1.0),
    "danceability": (0.0, 1.0),
    "valence": (0.0, 1.0),
}

MOOD_PREFERENCES: Dict[str, Dict[str, Any]] = {
    "happy": {
        "label": "Happy",
        "rationale": "High valence and danceability with upbeat tempo and energetic brightness.",
        "features": {"tempo": 122.0, "energy": 0.76, "acousticness": 0.18, "danceability": 0.76, "valence": 0.84},
    },
    "sad": {
        "label": "Sad",
        "rationale": "Low valence and lower energy paired with slower tempo and acoustic warmth.",
        "features": {"tempo": 82.0, "energy": 0.30, "acousticness": 0.68, "danceability": 0.40, "valence": 0.20},
    },
    "calm": {
        "label": "Calm",
        "rationale": "Low energy, high acousticness, and unhurried tempo for a peaceful soundscape.",
        "features": {"tempo": 78.0, "energy": 0.24, "acousticness": 0.78, "danceability": 0.42, "valence": 0.45},
    },
    "energetic": {
        "label": "Energetic",
        "rationale": "Very high energy, fast tempo, low acousticness, and strong rhythmic drive.",
        "features": {"tempo": 134.0, "energy": 0.88, "acousticness": 0.08, "danceability": 0.74, "valence": 0.68},
    },
    "relaxed": {
        "label": "Relaxed",
        "rationale": "Moderate-low energy, balanced acousticness, and smooth mid-tempo groove.",
        "features": {"tempo": 92.0, "energy": 0.38, "acousticness": 0.58, "danceability": 0.56, "valence": 0.52},
    },
    "motivated": {
        "label": "Motivated",
        "rationale": "High energy, positive valence, and driving tempo to sustain momentum.",
        "features": {"tempo": 126.0, "energy": 0.82, "acousticness": 0.12, "danceability": 0.70, "valence": 0.72},
    },
}

ACTIVITY_PREFERENCES: Dict[str, Dict[str, Any]] = {
    "studying": {
        "label": "Studying",
        "rationale": "Lower energy and higher acousticness with moderate tempo to minimize distraction.",
        "features": {"tempo": 88.0, "energy": 0.32, "acousticness": 0.70, "danceability": 0.46, "valence": 0.42},
    },
    "coding": {
        "label": "Coding",
        "rationale": "Steady mid-tempo flow and moderate energy to support sustained problem-solving.",
        "features": {"tempo": 106.0, "energy": 0.52, "acousticness": 0.36, "danceability": 0.60, "valence": 0.48},
    },
    "deep_focus": {
        "label": "Deep Focus",
        "rationale": "Minimal energy, slow tempo, and high acousticness for deep concentration.",
        "features": {"tempo": 76.0, "energy": 0.22, "acousticness": 0.84, "danceability": 0.38, "valence": 0.36},
    },
    "workout": {
        "label": "Workout",
        "rationale": "Fast tempo, peak energy, and high danceability for physical intensity.",
        "features": {"tempo": 138.0, "energy": 0.90, "acousticness": 0.06, "danceability": 0.76, "valence": 0.70},
    },
    "relaxation": {
        "label": "Relaxation",
        "rationale": "Soft dynamics, slow pacing, and warm acoustic textures for unwinding.",
        "features": {"tempo": 80.0, "energy": 0.25, "acousticness": 0.76, "danceability": 0.44, "valence": 0.46},
    },
    "entertainment": {
        "label": "Entertainment",
        "rationale": "High danceability, upbeat tempo, and bright valence for casual enjoyment.",
        "features": {"tempo": 120.0, "energy": 0.74, "acousticness": 0.20, "danceability": 0.80, "valence": 0.78},
    },
}


class ModelNotTrainedError(FileNotFoundError):
    """Raised when saved ML model artifacts are not found."""


def find_raw_csv(dataset_dir: Path = DATASET_DIR, explicit_path: Optional[Path] = None) -> Path:
    if explicit_path is not None:
        path = Path(explicit_path)
        if not path.exists():
            raise FileNotFoundError(
                f"Dataset file not found at '{path}'. Download the Spotify Tracks Dataset from "
                "https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset"
            )
        return path
    if not dataset_dir.exists():
        raise FileNotFoundError(f"Dataset directory '{dataset_dir}' does not exist.")
    candidates = sorted(p for p in dataset_dir.glob("*.csv") if p.name != "spotify_cleaned.csv")
    if not candidates:
        raise FileNotFoundError(
            f"No raw CSV file found in '{dataset_dir}'. Place the Kaggle Spotify Tracks CSV there."
        )
    return candidates[0]


def load_dataset(csv_path: Path) -> pd.DataFrame:
    if not Path(csv_path).exists():
        raise FileNotFoundError(f"Dataset file not found at '{csv_path}'.")
    try:
        df = pd.read_csv(csv_path)
    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"The CSV file '{csv_path}' is empty.") from exc
    if df.empty:
        raise ValueError(f"The CSV file '{csv_path}' contains 0 rows.")
    return df


def inspect_dataset(df: pd.DataFrame, csv_path: Path) -> None:
    print(f"Dataset: {csv_path.name} | Shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
    print("First 5 rows:\n", df.head(5).to_string())
    print("\nMissing values:\n", df.isna().sum().to_string())
    print("\nNumeric summary:\n", df.describe().round(4).to_string())


def clean_spotify_dataset(raw_df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Clean missing values, invalid audio ranges, and duplicate tracks."""
    if raw_df is None or raw_df.empty:
        raise ValueError("Cannot clean an empty dataset.")
    df = raw_df.copy()
    original_count = len(df)

    unnamed_cols = [c for c in df.columns if str(c).startswith("Unnamed:")]
    if unnamed_cols:
        df = df.drop(columns=unnamed_cols)
    if "artists" not in df.columns and "artist" in df.columns:
        df = df.rename(columns={"artist": "artists"})

    required_cols = ["track_name", "artists", *AUDIO_FEATURES]
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Dataset is missing required columns: {', '.join(missing_cols)}")

    df["track_name"] = df["track_name"].astype("string").str.strip()
    df["artists"] = df["artists"].astype("string").str.strip()
    df.loc[df["track_name"] == "", "track_name"] = pd.NA
    df.loc[df["artists"] == "", "artists"] = pd.NA

    for feat in AUDIO_FEATURES:
        df[feat] = pd.to_numeric(df[feat], errors="coerce")
    df[AUDIO_FEATURES] = df[AUDIO_FEATURES].replace([np.inf, -np.inf], np.nan)

    before_incomplete = len(df)
    df = df.dropna(subset=required_cols)
    incomplete_removed = before_incomplete - len(df)

    valid_mask = (df["tempo"] > 0.0) & (df["tempo"] <= 250.0)
    for unit_feat in ["energy", "acousticness", "danceability", "valence"]:
        valid_mask &= (df[unit_feat] >= 0.0) & (df[unit_feat] <= 1.0)

    before_invalid = len(df)
    df = df.loc[valid_mask].copy()
    invalid_removed = before_invalid - len(df)

    before_dedup = len(df)
    if "track_id" in df.columns:
        df["track_id"] = df["track_id"].astype("string").str.strip()
        has_id = df["track_id"].notna() & (df["track_id"] != "")
        df = pd.concat(
            [df[has_id].drop_duplicates(subset=["track_id"], keep="first"), df[~has_id]],
            ignore_index=True,
        )

    df["_norm_track"] = df["track_name"].str.lower()
    df["_norm_artist"] = df["artists"].str.lower()
    df = df.drop_duplicates(subset=["_norm_track", "_norm_artist"], keep="first")
    df = df.drop(columns=["_norm_track", "_norm_artist"]).reset_index(drop=True)
    duplicates_removed = before_dedup - len(df)

    if df.empty:
        raise ValueError("No valid records remain after cleaning.")

    selected = [c for c in METADATA_COLUMNS if c in df.columns] + [
        f for f in AUDIO_FEATURES if f not in METADATA_COLUMNS
    ]
    cleaned_df = df[selected].copy()
    summary = {
        "original_records": original_count,
        "duplicates_removed": duplicates_removed,
        "invalid_or_incomplete_removed": incomplete_removed + invalid_removed,
        "incomplete_removed": incomplete_removed,
        "invalid_range_removed": invalid_removed,
        "final_records": len(cleaned_df),
    }
    return cleaned_df, summary


def generate_eda_plots(cleaned_df: pd.DataFrame, eda_dir: Path = EDA_DIR) -> List[Path]:
    eda_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="darkgrid")
    saved: List[Path] = []

    specs = [
        ("tempo", "Distribution of Tempo (BPM)", "Tempo (BPM)", "#1db954", "tempo_distribution.png"),
        ("energy", "Distribution of Energy", "Energy (0.0 - 1.0)", "#f59e0b", "energy_distribution.png"),
        ("valence", "Distribution of Valence", "Valence (0.0 - 1.0)", "#06b6d4", "valence_distribution.png"),
        ("danceability", "Distribution of Danceability", "Danceability (0.0 - 1.0)", "#8b5cf6", "danceability_distribution.png"),
    ]
    for col, title, xlabel, color, fname in specs:
        fig, ax = plt.subplots(figsize=(8, 4.6))
        sns.histplot(cleaned_df[col], bins=35, kde=True, color=color, ax=ax)
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Track Count")
        fig.tight_layout()
        out = eda_dir / fname
        fig.savefig(out, dpi=150)
        plt.close(fig)
        saved.append(out)

    fig, ax = plt.subplots(figsize=(7.5, 6))
    sns.heatmap(cleaned_df[AUDIO_FEATURES].corr(), annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, square=True, ax=ax)
    ax.set_title("Correlation Heatmap of Selected Audio Features")
    fig.tight_layout()
    hm = eda_dir / "audio_features_correlation.png"
    fig.savefig(hm, dpi=150)
    plt.close(fig)
    saved.append(hm)

    fig, ax = plt.subplots(figsize=(8.5, 5))
    sns.boxplot(data=cleaned_df[["energy", "acousticness", "danceability", "valence"]], palette="viridis", ax=ax)
    ax.set_title("Comparison of Unit-Scale Audio Features")
    fig.tight_layout()
    comp = eda_dir / "audio_features_comparison.png"
    fig.savefig(comp, dpi=150)
    plt.close(fig)
    saved.append(comp)
    return saved


def build_preference_vector(
    mood: Optional[str] = None,
    activity: Optional[str] = None,
    audio_preferences: Optional[Dict[str, Any]] = None,
) -> Dict[str, float]:
    """Translate mood, activity, and optional slider overrides into a validated target profile."""
    norm_mood = mood.strip().lower() if isinstance(mood, str) and mood.strip() else None
    norm_activity = activity.strip().lower().replace(" ", "_") if isinstance(activity, str) and activity.strip() else None

    if norm_mood and norm_mood not in MOOD_PREFERENCES:
        raise ValueError(f"Unsupported mood '{mood}'. Valid moods: {', '.join(MOOD_PREFERENCES.keys())}")
    if norm_activity and norm_activity not in ACTIVITY_PREFERENCES:
        raise ValueError(f"Unsupported activity '{activity}'. Valid activities: {', '.join(ACTIVITY_PREFERENCES.keys())}")

    if norm_mood and norm_activity:
        m_feats = MOOD_PREFERENCES[norm_mood]["features"]
        a_feats = ACTIVITY_PREFERENCES[norm_activity]["features"]
        target = {feat: round((m_feats[feat] + a_feats[feat]) / 2.0, 4) for feat in AUDIO_FEATURES}
    elif norm_mood:
        target = dict(MOOD_PREFERENCES[norm_mood]["features"])
    elif norm_activity:
        target = dict(ACTIVITY_PREFERENCES[norm_activity]["features"])
    else:
        target = {"tempo": 105.0, "energy": 0.50, "acousticness": 0.40, "danceability": 0.55, "valence": 0.50}

    if audio_preferences is not None:
        if not isinstance(audio_preferences, dict):
            raise ValueError("audio_preferences must be a dictionary.")
        for feat, raw_val in audio_preferences.items():
            if feat not in AUDIO_FEATURES:
                raise ValueError(f"Unknown audio feature '{feat}'. Allowed: {', '.join(AUDIO_FEATURES)}")
            if raw_val is None:
                continue
            try:
                val = float(raw_val)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Audio feature '{feat}' must be numeric.") from exc
            if np.isnan(val) or np.isinf(val):
                raise ValueError(f"Audio feature '{feat}' cannot be NaN or Inf.")
            low, high = FEATURE_BOUNDS[feat]
            if val < low or val > high:
                raise ValueError(f"Audio feature '{feat}' must be between {low} and {high}.")
            target[feat] = round(val, 4)
    return target


def _describe_level(z_score: float, low_label: str, mid_label: str, high_label: str) -> str:
    if z_score >= 0.45:
        return high_label
    if z_score <= -0.45:
        return low_label
    return mid_label


def analyze_and_label_clusters(
    labeled_df: pd.DataFrame, scaler: StandardScaler, kmeans: KMeans
) -> List[Dict[str, Any]]:
    total_tracks = len(labeled_df)
    global_means = labeled_df[AUDIO_FEATURES].mean()
    global_stds = labeled_df[AUDIO_FEATURES].std(ddof=0).replace(0.0, 1.0)
    centroids_original = scaler.inverse_transform(kmeans.cluster_centers_)
    used_labels: set[str] = set()
    profiles: List[Dict[str, Any]] = []

    for cid in range(kmeans.n_clusters):
        subset = labeled_df[labeled_df["cluster"] == cid]
        if subset.empty:
            continue
        means = {f: float(subset[f].mean()) for f in AUDIO_FEATURES}
        z_means = {f: float((means[f] - global_means[f]) / global_stds[f]) for f in AUDIO_FEATURES}
        e, a, d, v, t = means["energy"], means["acousticness"], means["danceability"], means["valence"], means["tempo"]

        candidates = [
            ("Deep Focus & Study", (1 - e) * 1.4 + a * 1.3 + (1 - d) * 0.6 + (1 - min(t, 160) / 160) * 0.5, ["Deep Focus", "Studying", "Calm"]),
            ("Calm Acoustic & Relaxation", a * 1.5 + (1 - e) * 1.1 + v * 0.4, ["Relaxation", "Calm", "Relaxed"]),
            ("High-Energy Workout", e * 1.5 + (min(t, 180) / 180) + (1 - a) * 0.8 + d * 0.5, ["Workout", "Energetic", "Motivated"]),
            ("Upbeat & Happy Vibes", v * 1.4 + d * 1.2 + e * 0.8 + (1 - a) * 0.4, ["Happy", "Entertainment", "Motivated"]),
            ("Coding & Steady Flow", (1 - abs(e - 0.55)) * 1.1 + d * 0.8 + (1 - abs(v - 0.48)) * 0.7, ["Coding", "Studying", "Relaxed"]),
            ("Melancholic & Reflective", (1 - v) * 1.5 + (1 - e) * 0.8 + a * 0.7, ["Sad", "Relaxation", "Calm"]),
        ]
        candidates.sort(key=lambda item: item[1], reverse=True)
        label, _, tags = candidates[0]
        for cand_label, _, cand_tags in candidates:
            if cand_label not in used_labels:
                label, tags = cand_label, cand_tags
                break
        if label in used_labels:
            idx = 2
            while f"{label} ({idx})" in used_labels:
                idx += 1
            label = f"{label} ({idx})"
        used_labels.add(label)

        desc = (
            f"Characterized by {_describe_level(z_means['energy'], 'low energy', 'moderate energy', 'high energy')} (mean {e:.2f}), "
            f"{_describe_level(z_means['acousticness'], 'electronic texture', 'balanced instrumentation', 'strong acoustic character')} (mean {a:.2f}), "
            f"{_describe_level(z_means['valence'], 'moody tone', 'neutral tone', 'bright valence')} (mean {v:.2f}), "
            f"and average tempo {t:.0f} BPM."
        )
        profiles.append({
            "cluster_id": int(cid),
            "label": label,
            "description": desc,
            "suggested_uses": tags,
            "track_count": int(len(subset)),
            "percentage": round(float(len(subset) / total_tracks * 100.0), 2),
            "mean_features": {k: round(val, 4) for k, val in means.items()},
            "centroid": {f: round(float(centroids_original[cid][i]), 4) for i, f in enumerate(AUDIO_FEATURES)},
        })
    return profiles


def evaluate_cluster_counts(
    scaled_features: np.ndarray,
    k_values: Iterable[int] = (3, 4, 5, 6, 7, 8),
    random_state: int = 42,
    n_init: int = 10,
) -> Tuple[int, List[Dict[str, float]]]:
    n_samples = len(scaled_features)
    if n_samples < 3:
        return max(1, n_samples), []
    valid_ks = sorted({k for k in k_values if 2 <= k < n_samples}) or [2]
    sample_n = min(10000, n_samples) if n_samples > 10000 else None
    results: List[Dict[str, float]] = []
    for k in valid_ks:
        model = KMeans(n_clusters=k, random_state=random_state, n_init=n_init)
        labels = model.fit_predict(scaled_features)
        score = -1.0 if len(set(labels)) < 2 else float(
            silhouette_score(scaled_features, labels, sample_size=sample_n, random_state=random_state)
        )
        results.append({"k": int(k), "silhouette_score": round(score, 4), "inertia": round(float(model.inertia_), 2)})
    best = max(results, key=lambda r: r["silhouette_score"])
    return int(best["k"]), results


def generate_cluster_visualizations(
    profiles: List[Dict[str, Any]],
    eval_results: Optional[List[Dict[str, float]]] = None,
    eda_dir: Path = EDA_DIR,
) -> List[Path]:
    eda_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="darkgrid")
    saved: List[Path] = []

    if eval_results:
        ks = [r["k"] for r in eval_results]
        scores = [r["silhouette_score"] for r in eval_results]
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.plot(ks, scores, marker="o", linewidth=2, color="#8b5cf6")
        ax.set_title("Silhouette Score Across Tested Cluster Counts")
        ax.set_xlabel("k")
        ax.set_ylabel("Silhouette Score")
        fig.tight_layout()
        p = eda_dir / "silhouette_scores.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        saved.append(p)

    dist_df = pd.DataFrame([{"Cluster": f"C{p['cluster_id']}: {p['label']}", "Tracks": p["track_count"]} for p in profiles])
    fig, ax = plt.subplots(figsize=(9, 4.8))
    sns.barplot(data=dist_df, x="Tracks", y="Cluster", hue="Cluster", palette="viridis", legend=False, ax=ax)
    ax.set_title("Track Distribution Across K-Means Clusters")
    fig.tight_layout()
    p_dist = eda_dir / "cluster_distribution.png"
    fig.savefig(p_dist, dpi=150)
    plt.close(fig)
    saved.append(p_dist)

    means_df = pd.DataFrame([p["mean_features"] for p in profiles], index=[f"C{p['cluster_id']}: {p['label']}" for p in profiles])[AUDIO_FEATURES]
    norm_df = (means_df - means_df.min()) / (means_df.max() - means_df.min()).replace(0.0, 1.0)
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.heatmap(norm_df, annot=means_df.round(2), fmt=".2f", cmap="YlGnBu", ax=ax)
    ax.set_title("Cluster-Wise Audio Feature Averages")
    fig.tight_layout()
    p_avg = eda_dir / "cluster_feature_averages.png"
    fig.savefig(p_avg, dpi=150)
    plt.close(fig)
    saved.append(p_avg)
    return saved


def train_and_save_models(
    dataset_path: Path = CLEANED_DATASET_PATH,
    models_dir: Path = MODELS_DIR,
    eda_dir: Path = EDA_DIR,
    k_candidates: Iterable[int] = (3, 4, 5, 6, 7, 8),
    fixed_k: Optional[int] = None,
    random_state: int = 42,
    n_init: int = 10,
) -> Dict[str, Any]:
    df = load_dataset(dataset_path)
    missing = [c for c in ["track_name", "artists", *AUDIO_FEATURES] if c not in df.columns]
    if missing:
        raise ValueError(f"Cleaned dataset is missing required columns: {', '.join(missing)}")

    matrix = df[AUDIO_FEATURES].to_numpy(dtype=np.float64)
    if np.isnan(matrix).any() or np.isinf(matrix).any():
        raise ValueError("Audio features contain NaN or Inf values.")

    scaler = StandardScaler()
    scaled = scaler.fit_transform(matrix)
    if fixed_k is not None:
        selected_k, eval_results = max(1, min(int(fixed_k), len(df))), []
    else:
        selected_k, eval_results = evaluate_cluster_counts(scaled, k_values=k_candidates, random_state=random_state, n_init=n_init)

    kmeans = KMeans(n_clusters=selected_k, random_state=random_state, n_init=n_init)
    labeled_df = df.copy()
    labeled_df["cluster"] = kmeans.fit_predict(scaled).astype(int)
    profiles = analyze_and_label_clusters(labeled_df, scaler, kmeans)

    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler, models_dir / "scaler.joblib")
    joblib.dump(kmeans, models_dir / "kmeans_model.joblib")
    joblib.dump(profiles, models_dir / "cluster_profiles.joblib")
    joblib.dump(labeled_df, models_dir / "tracks_processed.joblib")
    (models_dir / "cluster_summary.json").write_text(
        json.dumps({"selected_k": selected_k, "total_tracks": len(labeled_df), "evaluation_results": eval_results, "clusters": profiles}, indent=2),
        encoding="utf-8",
    )
    plots = generate_cluster_visualizations(profiles, eval_results, eda_dir)
    return {"selected_k": selected_k, "total_tracks": len(labeled_df), "evaluation_results": eval_results, "profiles": profiles, "plot_paths": [str(p) for p in plots]}


class MoodifyRecommender:
    """Recommends songs using persisted StandardScaler, K-Means, and Cosine Similarity."""

    def __init__(self, scaler: StandardScaler, kmeans: KMeans, tracks_df: pd.DataFrame, cluster_profiles: List[Dict[str, Any]]) -> None:
        self.scaler = scaler
        self.kmeans = kmeans
        self.tracks_df = tracks_df.reset_index(drop=True)
        self.cluster_profiles = cluster_profiles
        self.profile_by_id = {p["cluster_id"]: p for p in cluster_profiles}

        raw_features = self.tracks_df[AUDIO_FEATURES].to_numpy(dtype=np.float64)
        self.scaled_features = self.scaler.transform(raw_features)
        cluster_col = self.tracks_df["cluster"].to_numpy(dtype=int)
        self.cluster_indices: Dict[int, List[int]] = {
            int(cid): np.flatnonzero(cluster_col == cid).tolist() for cid in np.unique(cluster_col)
        }

    @classmethod
    def from_artifacts(cls, models_dir: Path = MODELS_DIR) -> "MoodifyRecommender":
        paths = [models_dir / f for f in ("scaler.joblib", "kmeans_model.joblib", "cluster_profiles.joblib", "tracks_processed.joblib")]
        if any(not p.exists() for p in paths):
            raise ModelNotTrainedError("Trained ML model artifacts are missing. Run: python -m backend.ml_pipeline --mode train")
        return cls(joblib.load(paths[0]), joblib.load(paths[1]), joblib.load(paths[3]), joblib.load(paths[2]))

    def recommend(
        self,
        mood: Optional[str] = None,
        activity: Optional[str] = None,
        audio_preferences: Optional[Dict[str, Any]] = None,
        top_k: int = 10,
    ) -> Dict[str, Any]:
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
            raise ValueError("top_k must be a positive integer.")
        effective_top_k = min(top_k, len(self.tracks_df))

        target_features = build_preference_vector(mood=mood, activity=activity, audio_preferences=audio_preferences)
        scaled_target = self.scaler.transform(np.array([[target_features[f] for f in AUDIO_FEATURES]], dtype=np.float64))

        primary_cluster = int(self.kmeans.predict(scaled_target)[0])
        centroid_distances = np.linalg.norm(self.kmeans.cluster_centers_ - scaled_target, axis=1)
        candidate_indices: List[int] = []
        for cid in [int(c) for c in np.argsort(centroid_distances)]:
            indices = self.cluster_indices.get(cid, [])
            if indices:
                candidate_indices.extend(indices)
            if len(candidate_indices) >= effective_top_k:
                break

        similarities = cosine_similarity(scaled_target, self.scaled_features[candidate_indices])[0]
        ranked_pairs = sorted(zip(candidate_indices, similarities), key=lambda pair: pair[1], reverse=True)

        seen: set[tuple[str, str]] = set()
        recommendations: List[Dict[str, Any]] = []
        for idx, sim in ranked_pairs:
            row = self.tracks_df.iloc[idx]
            key = (str(row["track_name"]).lower(), str(row["artists"]).lower())
            if key in seen:
                continue
            seen.add(key)
            cid = int(row["cluster"])
            recommendations.append({
                "track_id": str(row["track_id"]) if "track_id" in row and pd.notna(row["track_id"]) else None,
                "track_name": str(row["track_name"]),
                "artists": str(row["artists"]),
                "track_genre": str(row["track_genre"]) if "track_genre" in row and pd.notna(row["track_genre"]) else None,
                "cluster_id": cid,
                "cluster_label": self.profile_by_id.get(cid, {}).get("label", f"Cluster {cid}"),
                "cosine_similarity": round(float(sim), 4),
                "similarity_score": round(float(((sim + 1.0) / 2.0) * 100.0), 1),
                "audio_features": {f: round(float(row[f]), 4) for f in AUDIO_FEATURES},
            })
            if len(recommendations) >= effective_top_k:
                break

        primary_profile = self.profile_by_id.get(primary_cluster, {})
        return {
            "target_features": target_features,
            "matched_cluster": {
                "cluster_id": primary_cluster,
                "label": primary_profile.get("label", f"Cluster {primary_cluster}"),
                "description": primary_profile.get("description", ""),
            },
            "explanation": (
                f"K-Means routed your preferences to '{primary_profile.get('label', primary_cluster)}', "
                f"and Cosine Similarity ranked the closest tracks."
            ),
            "count": len(recommendations),
            "recommendations": recommendations,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Moodify ML Pipeline CLI (inspect, preprocess, train).")
    parser.add_argument("--mode", choices=["inspect", "preprocess", "train"], required=True)
    parser.add_argument("--csv", type=Path, default=None)
    args = parser.parse_args()

    try:
        if args.mode == "inspect":
            raw_path = find_raw_csv(DATASET_DIR, args.csv)
            inspect_dataset(load_dataset(raw_path), raw_path)
        elif args.mode == "preprocess":
            raw_path = find_raw_csv(DATASET_DIR, args.csv)
            cleaned, summary = clean_spotify_dataset(load_dataset(raw_path))
            CLEANED_DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
            cleaned.to_csv(CLEANED_DATASET_PATH, index=False)
            plots = generate_eda_plots(cleaned, EDA_DIR)
            print(f"Saved {summary['final_records']:,} cleaned tracks to {CLEANED_DATASET_PATH} and {len(plots)} EDA plots.")
        elif args.mode == "train":
            res = train_and_save_models(dataset_path=args.csv or CLEANED_DATASET_PATH)
            print(f"Trained k={res['selected_k']} on {res['total_tracks']:,} tracks. Artifacts saved to {MODELS_DIR}.")
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}")
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
