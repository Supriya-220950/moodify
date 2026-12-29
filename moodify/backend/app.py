"""Consolidated Flask REST API backend for Moodify (Phase 3)."""

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from flask import Blueprint, Flask, current_app, jsonify, request
from flask_cors import CORS

from backend.ml_pipeline import (
    ACTIVITY_PREFERENCES,
    AUDIO_FEATURES,
    FEATURE_BOUNDS,
    MODELS_DIR,
    MOOD_PREFERENCES,
    ModelNotTrainedError,
    MoodifyRecommender,
)


def get_cors_origins() -> List[str]:
    raw = os.environ.get("CORS_ORIGINS", "http://localhost:5173")
    origins = [o.strip() for o in raw.split(",") if o.strip()]
    return origins or ["http://localhost:5173"]


class RecommendationService:
    """Loads persisted ML artifacts once at startup and serves recommendation queries."""

    def __init__(self, recommender: Optional[MoodifyRecommender] = None, models_dir: Optional[Path] = None) -> None:
        self.recommender = recommender
        self.load_error: Optional[str] = None
        if self.recommender is None and models_dir is not None:
            try:
                self.recommender = MoodifyRecommender.from_artifacts(models_dir)
            except ModelNotTrainedError:
                self.load_error = (
                    "The ML recommendation engine is not ready yet. "
                    "Please preprocess the dataset and train the ML model first."
                )
            except Exception:
                self.load_error = "Failed to load saved ML model artifacts. Please retrain the model."

    @property
    def is_ready(self) -> bool:
        return self.recommender is not None

    def get_available_genres(self) -> Dict[str, Any]:
        if self.recommender is None:
            raise RuntimeError(self.load_error or "ML engine is not loaded.")
        df = self.recommender.tracks_df
        if "track_genre" not in df.columns:
            return {"available": False, "genres": []}
        genres = sorted({str(g).strip() for g in df["track_genre"].dropna().tolist() if str(g).strip()})
        return {"available": len(genres) > 0, "genres": genres}


api_bp = Blueprint("api", __name__)


def _success(message: str, data: Any = None, status_code: int = 200):
    return jsonify({"success": True, "message": message, "data": data if data is not None else {}}), status_code


def _error(message: str, status_code: int = 400):
    return jsonify({"success": False, "message": message}), status_code


def _get_ready_service() -> Tuple[Optional[RecommendationService], Optional[Any]]:
    service: Optional[RecommendationService] = current_app.config.get("RECOMMENDATION_SERVICE")
    if service is None or not service.is_ready:
        return None, _error(service.load_error if service and service.load_error else "ML engine is not ready.", 503)
    return service, None


@api_bp.get("/health")
def health_check():
    service: Optional[RecommendationService] = current_app.config.get("RECOMMENDATION_SERVICE")
    ready = bool(service and service.is_ready)
    return _success(
        message="Moodify API is running and ML engine is ready." if ready else (service.load_error if service else "ML engine is not ready."),
        data={"status": "ok", "model_loaded": ready},
    )


@api_bp.get("/moods")
def get_moods():
    moods = [{"id": k, "label": v["label"], "description": v["rationale"], "features": v["features"]} for k, v in MOOD_PREFERENCES.items()]
    return _success("Supported moods retrieved successfully.", {"moods": moods})


@api_bp.get("/activities")
def get_activities():
    activities = [{"id": k, "label": v["label"], "description": v["rationale"], "features": v["features"]} for k, v in ACTIVITY_PREFERENCES.items()]
    return _success("Supported activities retrieved successfully.", {"activities": activities})


@api_bp.get("/genres")
def get_genres():
    service, err = _get_ready_service()
    if err is not None:
        return err
    return _success("Genre check completed.", service.get_available_genres())


@api_bp.post("/recommend")
def recommend_songs():
    service, err = _get_ready_service()
    if err is not None:
        return err

    payload = request.get_json(silent=True)
    if not isinstance(payload, dict) or len(payload) == 0:
        return _error("Request body must be a non-empty JSON object.", 400)

    mood, activity = payload.get("mood"), payload.get("activity")
    if not isinstance(mood, str) or not mood.strip():
        return _error("Field 'mood' is required and must be a non-empty string.", 400)
    if not isinstance(activity, str) or not activity.strip():
        return _error("Field 'activity' is required and must be a non-empty string.", 400)

    preferences = payload.get("preferences", payload.get("audio_preferences"))
    if preferences is not None and not isinstance(preferences, dict):
        return _error("Field 'preferences' must be a JSON object.", 400)

    limit = payload.get("limit", payload.get("top_k", 10))
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1 or limit > 50:
        return _error("Field 'limit' must be an integer between 1 and 50.", 400)

    try:
        result = service.recommender.recommend(mood=mood, activity=activity, audio_preferences=preferences, top_k=limit)
    except ValueError as exc:
        return _error(str(exc), 400)

    return _success("Recommendations generated successfully", {"mood": mood.strip(), "activity": activity.strip(), **result})


def create_app(recommender: Optional[MoodifyRecommender] = None, models_dir: Optional[Path] = None) -> Flask:
    app = Flask(__name__)
    CORS(app, resources={r"/api/*": {"origins": get_cors_origins()}})
    resolved_dir = Path(models_dir) if models_dir is not None else Path(os.environ.get("MODELS_DIR", MODELS_DIR))
    app.config["RECOMMENDATION_SERVICE"] = RecommendationService(
        recommender=recommender,
        models_dir=None if recommender is not None else resolved_dir,
    )
    app.register_blueprint(api_bp, url_prefix="/api")

    @app.errorhandler(404)
    def handle_404(_err):
        return _error("Requested endpoint was not found.", 404)

    @app.errorhandler(405)
    def handle_405(_err):
        return _error("HTTP method is not allowed for this endpoint.", 405)

    @app.errorhandler(500)
    def handle_500(_err):
        return _error("An unexpected internal server error occurred.", 500)

    return app


if __name__ == "__main__":
    app = create_app()
    port = int(os.environ.get("PORT", 5000))
    debug_mode = os.environ.get("FLASK_ENV", "development").lower() == "development"
    app.run(host="0.0.0.0", port=port, debug=debug_mode)
