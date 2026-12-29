"""Consolidated Pytest suite for Moodify ML pipeline, Flask API, and integration."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from backend.app import create_app
from backend.ml_pipeline import (
    ACTIVITY_PREFERENCES,
    AUDIO_FEATURES,
    MOOD_PREFERENCES,
    ModelNotTrainedError,
    MoodifyRecommender,
    build_preference_vector,
    clean_spotify_dataset,
    generate_eda_plots,
    inspect_dataset,
    load_dataset,
    train_and_save_models,
)


def _sample_df() -> pd.DataFrame:
    rows = [
        ("t1", "Weightless", "Marconi Union", "Ambient", "ambient", 60, 240000, 65.0, 0.15, 0.92, 0.25, 0.20),
        ("t2", "Nuvole Bianche", "Ludovico Einaudi", "In a Time Lapse", "classical", 72, 357000, 72.0, 0.18, 0.95, 0.30, 0.28),
        ("t3", "Clair de Lune", "Claude Debussy", "Suite Bergamasque", "classical", 75, 300000, 68.0, 0.12, 0.97, 0.22, 0.24),
        ("t4", "Midnight City", "M83", "Hurry Up", "synthpop", 80, 243000, 105.0, 0.62, 0.18, 0.60, 0.48),
        ("t5", "Resonance", "HOME", "Odyssey", "chillwave", 78, 212000, 100.0, 0.54, 0.25, 0.62, 0.45),
        ("t6", "Intro", "The xx", "xx", "indie", 74, 127000, 100.0, 0.42, 0.45, 0.58, 0.40),
        ("t7", "Happy", "Pharrell Williams", "G I R L", "pop", 88, 232000, 160.0, 0.82, 0.22, 0.85, 0.96),
        ("t8", "Levitating", "Dua Lipa", "Future Nostalgia", "pop", 90, 203000, 103.0, 0.83, 0.05, 0.80, 0.91),
        ("t9", "Uptown Funk", "Mark Ronson", "Uptown Special", "funk", 89, 269000, 115.0, 0.78, 0.08, 0.86, 0.93),
        ("t10", "Till I Collapse", "Eminem", "The Eminem Show", "hip-hop", 87, 297000, 171.0, 0.89, 0.06, 0.65, 0.45),
        ("t11", "Stronger", "Kanye West", "Graduation", "hip-hop", 85, 311000, 104.0, 0.91, 0.03, 0.70, 0.58),
        ("t12", "Eye of the Tiger", "Survivor", "Eye of the Tiger", "rock", 82, 245000, 109.0, 0.86, 0.09, 0.68, 0.62),
    ]
    return pd.DataFrame(
        rows,
        columns=["track_id", "track_name", "artists", "album_name", "track_genre", "popularity", "duration_ms", *AUDIO_FEATURES],
    )


def test_phase1_inspect_clean_and_eda(tmp_path: Path, capsys) -> None:
    df = _sample_df()
    dirty = pd.concat([
        df,
        pd.DataFrame([("t1", "Weightless", "Marconi Union", "Ambient", "chill", 60, 240000, 65.0, 0.15, 0.92, 0.25, 0.20)], columns=df.columns),
        pd.DataFrame([("t13", "Broken", "Artist", "Alb", "pop", 10, 1000, 110.0, None, 0.5, 0.5, 0.5)], columns=df.columns),
        pd.DataFrame([("t14", "BadTempo", "Artist", "Alb", "pop", 10, 1000, 0.0, 0.5, 0.5, 0.5, 0.5)], columns=df.columns),
    ], ignore_index=True)
    raw_csv = tmp_path / "raw.csv"
    dirty.to_csv(raw_csv, index=False)

    loaded = load_dataset(raw_csv)
    inspect_dataset(loaded, raw_csv)
    assert "15 rows x 12 columns" in capsys.readouterr().out

    cleaned, summary = clean_spotify_dataset(loaded)
    assert summary["original_records"] == 15
    assert summary["duplicates_removed"] == 1
    assert summary["invalid_or_incomplete_removed"] == 2
    assert summary["final_records"] == 12

    plots = generate_eda_plots(cleaned, tmp_path / "eda")
    assert len(plots) == 6 and all(p.exists() for p in plots)


def test_phase2_train_save_load_and_recommend(tmp_path: Path) -> None:
    cleaned_csv = tmp_path / "spotify_cleaned.csv"
    _sample_df().to_csv(cleaned_csv, index=False)
    models_dir, eda_dir = tmp_path / "models", tmp_path / "eda"

    res = train_and_save_models(dataset_path=cleaned_csv, models_dir=models_dir, eda_dir=eda_dir, k_candidates=(3, 4))
    assert res["selected_k"] in (3, 4)
    assert (models_dir / "cluster_summary.json").exists()
    assert len(res["plot_paths"]) == 3

    rec = MoodifyRecommender.from_artifacts(models_dir)
    out = rec.recommend(mood="calm", activity="deep_focus", top_k=50)
    assert out["count"] == 12
    scores = [r["cosine_similarity"] for r in out["recommendations"]]
    assert scores == sorted(scores, reverse=True)


def test_preference_validation_and_missing_artifacts(tmp_path: Path) -> None:
    with pytest.raises(ModelNotTrainedError):
        MoodifyRecommender.from_artifacts(tmp_path / "none")
    with pytest.raises(ValueError, match="Unsupported mood"):
        build_preference_vector(mood="angry")
    with pytest.raises(ValueError, match="must be between"):
        build_preference_vector(audio_preferences={"energy": 1.5})


def test_flask_api_end_to_end(tmp_path: Path) -> None:
    cleaned_csv = tmp_path / "spotify_cleaned.csv"
    _sample_df().to_csv(cleaned_csv, index=False)
    models_dir = tmp_path / "models"
    train_and_save_models(dataset_path=cleaned_csv, models_dir=models_dir, eda_dir=tmp_path / "eda", fixed_k=4)

    app = create_app(models_dir=models_dir)
    app.config["TESTING"] = True
    client = app.test_client()

    health = client.get("/api/health", headers={"Origin": "http://localhost:5173"})
    assert health.status_code == 200 and health.get_json()["data"]["model_loaded"] is True
    assert health.headers.get("Access-Control-Allow-Origin") == "http://localhost:5173"

    blocked = client.get("/api/health", headers={"Origin": "https://evil.example.com"})
    assert blocked.headers.get("Access-Control-Allow-Origin") is None

    assert len(client.get("/api/moods").get_json()["data"]["moods"]) == 6
    assert len(client.get("/api/activities").get_json()["data"]["activities"]) == 6
    assert client.get("/api/genres").get_json()["data"]["available"] is True

    for mood in MOOD_PREFERENCES:
        r = client.post("/api/recommend", json={"mood": mood, "activity": "studying", "limit": 5})
        assert r.status_code == 200 and r.get_json()["data"]["count"] == 5

    for activity in ACTIVITY_PREFERENCES:
        r = client.post("/api/recommend", json={"mood": "calm", "activity": activity, "limit": 4})
        assert r.status_code == 200 and r.get_json()["data"]["count"] == 4

    assert client.post("/api/recommend", json={}).status_code == 400
    assert client.post("/api/recommend", json={"mood": "bad", "activity": "coding"}).status_code == 400
    assert client.get("/api/unknown").status_code == 404


def test_corrupted_models_return_503_safely(tmp_path: Path) -> None:
    models_dir = tmp_path / "corrupt"
    models_dir.mkdir(parents=True, exist_ok=True)
    for f in ("scaler.joblib", "kmeans_model.joblib", "cluster_profiles.joblib", "tracks_processed.joblib"):
        (models_dir / f).write_bytes(b"corrupt")
    client = create_app(models_dir=models_dir).test_client()
    res = client.post("/api/recommend", json={"mood": "happy", "activity": "coding"})
    assert res.status_code == 503 and "/home/" not in res.get_json()["message"]
