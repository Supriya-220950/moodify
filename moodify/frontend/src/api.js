const API_BASE = import.meta.env.VITE_API_BASE_URL || "/api";

async function request(path, options = {}) {
  let response;
  try {
    response = await fetch(`${API_BASE}${path}`, {
      headers: { "Content-Type": "application/json", ...(options.headers || {}) },
      ...options,
    });
  } catch {
    throw new Error(
      "Unable to reach the Moodify Flask backend. Make sure the server is running on http://localhost:5000."
    );
  }

  const payload = await response.json().catch(() => ({}));
  if (!response.ok || payload.success === false) {
    throw new Error(payload.message || `Request failed with status ${response.status}`);
  }
  return payload.data !== undefined ? payload.data : payload;
}

export const fetchHealth = () => request("/health");
export const fetchMoods = () => request("/moods");
export const fetchActivities = () => request("/activities");
export const fetchGenres = () => request("/genres");
export const fetchRecommendations = ({ mood, activity, preferences, limit = 10 }) =>
  request("/recommend", {
    method: "POST",
    body: JSON.stringify({ mood, activity, limit, ...(preferences ? { preferences } : {}) }),
  });
