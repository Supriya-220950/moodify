<template>
  <div class="app-wrapper">
    <header class="navbar">
      <div class="container nav-inner">
        <a href="#home" class="brand" @click.prevent="activeSection = 'home'">
          <span class="brand-icon" aria-hidden="true"><Disc3 :size="22" /></span>
          <span class="brand-text">Moodify</span>
        </a>
        <nav class="nav-links" aria-label="Main navigation">
          <button
            v-for="item in navItems"
            :key="item.id"
            type="button"
            class="nav-link"
            :class="{ active: activeSection === item.id }"
            :aria-current="activeSection === item.id ? 'page' : undefined"
            @click="activeSection = item.id"
          >
            <span>{{ item.label }}</span>
            <span v-if="item.count > 0" class="count-pill">{{ item.count }}</span>
          </button>
        </nav>
        <div class="status-pill" :class="modelLoaded ? 'ready' : 'pending'" role="status">
          <span class="dot" aria-hidden="true"></span>
          <span>{{ modelLoaded ? "ML Engine Ready" : "API Connected" }}</span>
        </div>
      </div>
    </header>

    <main class="main-area">
      <div class="container">
        <div v-if="backendError" class="alert alert-error" role="alert">
          <strong>Backend Unavailable:</strong> {{ backendError }}
        </div>
        <div v-else-if="healthChecked && !modelLoaded" class="alert alert-warn" role="status">
          <strong>ML Model Not Ready:</strong> {{ healthMessage }}
        </div>

        <!-- Home & About -->
        <div v-if="activeSection === 'home'" class="stack">
          <section class="hero panel" aria-labelledby="hero-heading">
            <div class="hero-content">
              <span class="badge">AI-Powered Music Discovery</span>
              <h1 id="hero-heading" class="hero-title">Music that moves with your mood.</h1>
              <p class="hero-desc">
                Select how you feel, choose your current activity, and fine-tune audio features.
                Moodify uses K-Means clustering and Cosine Similarity on real Spotify track data
                to surface tracks tailored to your moment.
              </p>
              <div class="hero-actions">
                <button type="button" class="btn btn-primary" @click="activeSection = 'discover'">
                  <Compass :size="18" /> Start Discovering Music
                </button>
                <button type="button" class="btn btn-secondary" @click="activeSection = 'about'">
                  How Moodify Works
                </button>
              </div>
            </div>
            <div class="hero-highlights">
              <div class="highlight-card">
                <span class="highlight-num mono">01</span>
                <h2>Mood &amp; Activity Mapping</h2>
                <p>6 moods and 6 focus or leisure activities translated into audio targets.</p>
              </div>
              <div class="highlight-card">
                <span class="highlight-num mono">02</span>
                <h2>5 Audio DNA Controls</h2>
                <p>Fine-tune energy, valence, acousticness, danceability, and tempo (BPM).</p>
              </div>
              <div class="highlight-card">
                <span class="highlight-num mono">03</span>
                <h2>Local Collections</h2>
                <p>Save favorites and organize custom playlists directly in your browser.</p>
              </div>
            </div>
          </section>
        </div>

        <!-- Discover -->
        <div v-else-if="activeSection === 'discover'" class="stack">
          <section class="panel" aria-labelledby="mood-heading">
            <h2 id="mood-heading" class="panel-title">1. Select Your Mood</h2>
            <p class="panel-desc">Choose one mood to set your emotional audio baseline.</p>
            <div class="choice-grid" role="radiogroup" aria-label="Mood selection">
              <button
                v-for="mood in moods"
                :key="mood.id"
                type="button"
                role="radio"
                class="choice-card"
                :class="{ selected: selectedMood === mood.id }"
                :aria-checked="selectedMood === mood.id"
                @click="selectedMood = mood.id"
              >
                <div class="choice-icon violet" aria-hidden="true">
                  <component :is="moodIcons[mood.id] || Sun" :size="20" />
                </div>
                <div class="choice-body">
                  <span class="choice-name">{{ mood.label }}</span>
                  <span class="choice-desc">{{ mood.description }}</span>
                </div>
              </button>
            </div>
          </section>

          <section class="panel" aria-labelledby="activity-heading">
            <h2 id="activity-heading" class="panel-title">2. Select Your Activity</h2>
            <p class="panel-desc">Choose what you are doing to balance tempo, focus, and rhythm.</p>
            <div class="choice-grid" role="radiogroup" aria-label="Activity selection">
              <button
                v-for="act in activities"
                :key="act.id"
                type="button"
                role="radio"
                class="choice-card"
                :class="{ selected: selectedActivity === act.id, blue: selectedActivity === act.id }"
                :aria-checked="selectedActivity === act.id"
                @click="selectedActivity = act.id"
              >
                <div class="choice-icon blue" aria-hidden="true">
                  <component :is="activityIcons[act.id] || Headphones" :size="20" />
                </div>
                <div class="choice-body">
                  <span class="choice-name">{{ act.label }}</span>
                  <span class="choice-desc">{{ act.description }}</span>
                </div>
              </button>
            </div>
          </section>

          <section class="panel" aria-labelledby="audio-heading">
            <div class="row-between">
              <div>
                <h2 id="audio-heading" class="panel-title">3. Audio Preferences (Optional Fine-Tuning)</h2>
                <p class="panel-desc">Use Mood &amp; Activity defaults or enable sliders to customize.</p>
              </div>
              <div class="row-actions">
                <label class="toggle-label">
                  <input v-model="useCustomPreferences" type="checkbox" />
                  <span>Fine-tune sliders</span>
                </label>
                <button type="button" class="btn btn-secondary" @click="syncDefaultSliders">
                  <RotateCcw :size="15" /> Reset to Default
                </button>
              </div>
            </div>
            <div class="sliders-grid" :class="{ muted: !useCustomPreferences }">
              <div v-for="feat in featureSpecs" :key="feat.id" class="slider-card">
                <div class="slider-top">
                  <label :for="`audio-${feat.id}`" class="slider-name">{{ feat.label }}</label>
                  <span class="slider-val mono">
                    {{ feat.id === "tempo" ? `${Math.round(audioPreferences[feat.id])} BPM` : Number(audioPreferences[feat.id]).toFixed(2) }}
                  </span>
                </div>
                <input
                  :id="`audio-${feat.id}`"
                  v-model.number="audioPreferences[feat.id]"
                  type="range"
                  class="slider-range"
                  :min="feat.min"
                  :max="feat.max"
                  :step="feat.step"
                  :disabled="!useCustomPreferences"
                />
                <p class="slider-help">{{ feat.explanation }}</p>
              </div>
            </div>
          </section>

          <section class="panel" aria-labelledby="rec-heading">
            <div class="row-between">
              <div>
                <h2 id="rec-heading" class="panel-title">4. Recommended Tracks</h2>
                <p class="panel-desc">
                  {{ recommendationMeta?.explanation || "Request ML recommendations from the Flask backend." }}
                </p>
              </div>
              <div class="row-actions">
                <label class="limit-label">
                  <span>Tracks:</span>
                  <select v-model.number="recommendationLimit" class="limit-select" aria-label="Number of recommendations">
                    <option v-for="n in [5, 10, 15, 20, 30]" :key="n" :value="n">{{ n }}</option>
                  </select>
                </label>
                <button v-if="recommendations.length" type="button" class="btn btn-secondary" :disabled="recommendLoading || !modelLoaded" @click="requestRecommendations">
                  <RefreshCw :size="16" /> Refresh
                </button>
                <button type="button" class="btn btn-primary" :disabled="recommendLoading || !modelLoaded" @click="requestRecommendations">
                  <Sparkles :size="16" /> {{ recommendLoading ? "Generating..." : "Generate Recommendations" }}
                </button>
              </div>
            </div>

            <div v-if="recommendError" class="state-box error-box" role="alert">
              <AlertCircle :size="30" />
              <p>{{ recommendError }}</p>
              <button type="button" class="btn btn-secondary" @click="requestRecommendations">Retry Request</button>
            </div>
            <div v-else-if="recommendLoading" class="state-box" role="status">
              <div class="spinner" aria-hidden="true"></div>
              <p>Querying K-Means cluster and ranking tracks with Cosine Similarity...</p>
            </div>
            <div v-else-if="recommendations.length === 0" class="state-box">
              <Music2 :size="32" />
              <p>{{ modelLoaded ? "Click 'Generate Recommendations' above." : "Waiting for trained ML artifacts in backend/models/." }}</p>
            </div>
            <div v-else class="cards-grid">
              <article v-for="track in recommendations" :key="`${track.track_name}-${track.artists}`" class="song-card">
                <div class="card-top">
                  <div class="artwork-placeholder" aria-hidden="true">
                    <Music2 :size="22" />
                    <span v-if="track.track_genre" class="genre-tag">{{ track.track_genre }}</span>
                  </div>
                  <div class="track-info">
                    <div class="title-row">
                      <h3 class="track-name" :title="track.track_name">{{ track.track_name }}</h3>
                      <span class="score-badge mono">{{ track.similarity_score }}%</span>
                    </div>
                    <p class="track-artist" :title="track.artists">{{ track.artists }}</p>
                    <div class="meta-pills">
                      <span v-if="track.cluster_label" class="badge">{{ track.cluster_label }}</span>
                      <span v-if="track.track_id" class="track-id mono">ID: {{ track.track_id }}</span>
                    </div>
                  </div>
                </div>
                <div class="audio-grid">
                  <div v-for="f in ['energy', 'valence', 'danceability', 'acousticness']" :key="f" class="audio-row">
                    <span>{{ f }}</span>
                    <div class="bar"><div class="fill" :style="{ width: `${Math.round((track.audio_features?.[f] || 0) * 100)}%` }"></div></div>
                    <span class="mono">{{ Number(track.audio_features?.[f] || 0).toFixed(2) }}</span>
                  </div>
                </div>
                <div class="card-footer">
                  <span class="tempo-tag mono">{{ Math.round(track.audio_features?.tempo || 0) }} BPM</span>
                  <div class="row-actions">
                    <button type="button" class="fav-btn" :class="{ active: isFavorite(track) }" :aria-label="`Toggle favorite for ${track.track_name}`" @click="toggleFavorite(track)">
                      <Heart :size="16" :fill="isFavorite(track) ? 'currentColor' : 'none'" />
                    </button>
                    <select class="playlist-select" :aria-label="`Add ${track.track_name} to playlist`" @change="onSelectPlaylist($event, track)">
                      <option value="">+ Playlist</option>
                      <option v-for="pl in playlists" :key="pl.id" :value="pl.id">{{ pl.name }}</option>
                    </select>
                  </div>
                </div>
              </article>
            </div>
          </section>
        </div>

        <!-- Playlists -->
        <section v-else-if="activeSection === 'playlists'" aria-labelledby="pl-heading">
          <div class="section-header">
            <div>
              <h1 id="pl-heading" class="section-title">My Playlists</h1>
              <p class="section-subtitle">Saved in browser localStorage (not synced with Spotify).</p>
            </div>
            <form class="row-actions" @submit.prevent="createPlaylist">
              <input v-model.trim="newPlaylistName" type="text" class="text-input" placeholder="New playlist name..." aria-label="New playlist name" maxlength="50" />
              <button type="submit" class="btn btn-primary" :disabled="!newPlaylistName"><Plus :size="16" /> Create Playlist</button>
            </form>
          </div>
          <div v-if="playlists.length === 0" class="panel state-box"><ListMusic :size="34" /><p>No playlists yet.</p></div>
          <div v-else class="playlists-grid">
            <article v-for="pl in playlists" :key="pl.id" class="panel">
              <div class="row-between">
                <div><h2 class="panel-title">{{ pl.name }}</h2><p class="panel-desc">{{ pl.tracks.length }} track(s)</p></div>
                <button type="button" class="btn btn-ghost" :aria-label="`Delete ${pl.name}`" @click="deletePlaylist(pl.id)"><Trash2 :size="16" /></button>
              </div>
              <ul v-if="pl.tracks.length" class="track-list">
                <li v-for="t in pl.tracks" :key="`${pl.id}-${t.track_name}-${t.artists}`" class="track-row">
                  <div><strong>{{ t.track_name }}</strong> — <span class="muted-text">{{ t.artists }}</span></div>
                  <button type="button" class="btn btn-ghost" :aria-label="`Remove ${t.track_name}`" @click="removeTrackFromPlaylist(pl.id, t)"><X :size="15" /></button>
                </li>
              </ul>
              <p v-else class="muted-text">No tracks added yet.</p>
            </article>
          </div>
        </section>

        <!-- Favorites -->
        <section v-else-if="activeSection === 'favorites'" aria-labelledby="fav-heading">
          <div class="section-header">
            <div><h1 id="fav-heading" class="section-title">Favorites</h1><p class="section-subtitle">Tracks saved locally in your browser.</p></div>
          </div>
          <div v-if="favorites.length === 0" class="panel state-box"><Heart :size="34" /><p>No favorite tracks yet.</p></div>
          <div v-else class="cards-grid">
            <article v-for="track in favorites" :key="`fav-${track.track_name}-${track.artists}`" class="song-card">
              <div class="title-row">
                <h3 class="track-name">{{ track.track_name }}</h3>
                <button type="button" class="fav-btn active" :aria-label="`Remove ${track.track_name}`" @click="toggleFavorite(track)"><Heart :size="16" fill="currentColor" /></button>
              </div>
              <p class="track-artist">{{ track.artists }}</p>
              <span class="tempo-tag mono">{{ Math.round(track.audio_features?.tempo || 0) }} BPM</span>
            </article>
          </div>
        </section>

        <!-- About -->
        <section v-else class="panel" aria-labelledby="about-heading">
          <h1 id="about-heading" class="section-title">About Moodify</h1>
          <p class="section-subtitle">StandardScaler + K-Means Clustering + Cosine Similarity served via Flask &amp; Vue 3.</p>
          <div v-if="genres.length" class="genres-box">
            <h3>Available Dataset Genres ({{ genres.length }})</h3>
            <div class="genre-chips">
              <span v-for="g in genres.slice(0, 24)" :key="g" class="badge badge-blue">{{ g }}</span>
            </div>
          </div>
        </section>
      </div>
    </main>

    <div v-if="toastMessage" class="toast" role="status" aria-live="polite">{{ toastMessage }}</div>

    <footer class="footer">
      <div class="container footer-inner">
        <span>Moodify — Mood &amp; Focus Playlist Recommender</span>
        <span>Powered by Flask, Scikit-learn, and Vue 3</span>
      </div>
    </footer>
  </div>
</template>

<script setup>
import { computed, onMounted, ref, watch } from "vue";
import {
  AlertCircle, BookOpen, CloudRain, Code2, Coffee, Compass, Disc3,
  Dumbbell, Flame, Headphones, Heart, Leaf, ListMusic, Music2,
  PartyPopper, Plus, RefreshCw, RotateCcw, Sparkles, Sun, Target, Trash2, X, Zap,
} from "lucide-vue-next";
import { fetchActivities, fetchGenres, fetchHealth, fetchMoods, fetchRecommendations } from "./api";

const moodIcons = { happy: Sun, sad: CloudRain, calm: Leaf, energetic: Zap, relaxed: Coffee, motivated: Flame };
const activityIcons = { studying: BookOpen, coding: Code2, deep_focus: Target, workout: Dumbbell, relaxation: Headphones, entertainment: PartyPopper };
const featureSpecs = [
  { id: "energy", label: "Energy", min: 0, max: 1, step: 0.01, explanation: "Intensity and loudness (0 = soft, 1 = intense)." },
  { id: "valence", label: "Valence", min: 0, max: 1, step: 0.01, explanation: "Musical positivity (0 = moody, 1 = cheerful)." },
  { id: "acousticness", label: "Acousticness", min: 0, max: 1, step: 0.01, explanation: "Acoustic instruments vs. electronic sound." },
  { id: "danceability", label: "Danceability", min: 0, max: 1, step: 0.01, explanation: "Rhythmic stability and groove." },
  { id: "tempo", label: "Tempo (BPM)", min: 30, max: 250, step: 1, explanation: "Speed in beats per minute (30 - 250)." },
];

const activeSection = ref("home");
const healthChecked = ref(false);
const modelLoaded = ref(false);
const healthMessage = ref("");
const backendError = ref("");
const moods = ref([]);
const activities = ref([]);
const genres = ref([]);
const selectedMood = ref("happy");
const selectedActivity = ref("studying");
const useCustomPreferences = ref(false);
const recommendationLimit = ref(10);
const audioPreferences = ref({ energy: 0.54, valence: 0.63, acousticness: 0.44, danceability: 0.61, tempo: 105 });
const recommendations = ref([]);
const recommendationMeta = ref(null);
const recommendLoading = ref(false);
const recommendError = ref("");
const newPlaylistName = ref("");
const toastMessage = ref("");

const loadStored = (k, fb) => { try { const v = localStorage.getItem(k); return v ? JSON.parse(v) : fb; } catch { return fb; } };
const favorites = ref(loadStored("moodify_favorites_v1", []));
const playlists = ref(loadStored("moodify_playlists_v1", [{ id: "pl-focus", name: "Focus Session", tracks: [] }]));

watch(favorites, (v) => localStorage.setItem("moodify_favorites_v1", JSON.stringify(v)), { deep: true });
watch(playlists, (v) => localStorage.setItem("moodify_playlists_v1", JSON.stringify(v)), { deep: true });

const navItems = computed(() => [
  { id: "home", label: "Home", count: 0 },
  { id: "discover", label: "Discover", count: 0 },
  { id: "playlists", label: "My Playlists", count: playlists.value.length },
  { id: "favorites", label: "Favorites", count: favorites.value.length },
  { id: "about", label: "About", count: 0 },
]);

const trackKey = (t) => `${t.track_name}::${t.artists}`.toLowerCase();
const isFavorite = (t) => favorites.value.some((f) => trackKey(f) === trackKey(t));
const showToast = (msg) => { toastMessage.value = msg; setTimeout(() => { toastMessage.value = ""; }, 2400); };

function toggleFavorite(track) {
  const idx = favorites.value.findIndex((f) => trackKey(f) === trackKey(track));
  if (idx >= 0) { favorites.value.splice(idx, 1); showToast(`Removed "${track.track_name}"`); }
  else { favorites.value.unshift(track); showToast(`Saved "${track.track_name}" to Favorites`); }
}

function createPlaylist() {
  if (!newPlaylistName.value) return;
  playlists.value.push({ id: `pl-${Date.now()}`, name: newPlaylistName.value, tracks: [] });
  newPlaylistName.value = "";
}
function deletePlaylist(id) { playlists.value = playlists.value.filter((p) => p.id !== id); }
function onSelectPlaylist(e, track) {
  const pl = playlists.value.find((p) => p.id === e.target.value);
  if (pl && !pl.tracks.some((t) => trackKey(t) === trackKey(track))) {
    pl.tracks.push(track);
    showToast(`Added "${track.track_name}" to ${pl.name}`);
  }
  e.target.value = "";
}
function removeTrackFromPlaylist(plId, track) {
  const pl = playlists.value.find((p) => p.id === plId);
  if (pl) pl.tracks = pl.tracks.filter((t) => trackKey(t) !== trackKey(track));
}

function syncDefaultSliders() {
  const m = moods.value.find((i) => i.id === selectedMood.value);
  const a = activities.value.find((i) => i.id === selectedActivity.value);
  if (!m || !a) return;
  const next = {};
  for (const f of ["energy", "valence", "acousticness", "danceability", "tempo"]) {
    const avg = (m.features[f] + a.features[f]) / 2;
    next[f] = f === "tempo" ? Math.round(avg) : Number(avg.toFixed(2));
  }
  audioPreferences.value = next;
}

watch([selectedMood, selectedActivity], () => { if (!useCustomPreferences.value) syncDefaultSliders(); });

async function requestRecommendations() {
  recommendLoading.value = true;
  recommendError.value = "";
  try {
    const data = await fetchRecommendations({
      mood: selectedMood.value,
      activity: selectedActivity.value,
      preferences: useCustomPreferences.value ? audioPreferences.value : undefined,
      limit: recommendationLimit.value,
    });
    recommendations.value = data.recommendations || [];
    recommendationMeta.value = data;
  } catch (err) {
    recommendError.value = err.message;
  } finally {
    recommendLoading.value = false;
  }
}

onMounted(async () => {
  try {
    const [health, moodRes, actRes] = await Promise.all([fetchHealth(), fetchMoods(), fetchActivities()]);
    healthChecked.value = true;
    modelLoaded.value = Boolean(health.model_loaded);
    healthMessage.value = "Place Kaggle CSV in backend/dataset/, run preprocess & train, then restart Flask.";
    moods.value = moodRes.moods || [];
    activities.value = actRes.activities || [];
    syncDefaultSliders();
    if (modelLoaded.value) {
      const g = await fetchGenres().catch(() => ({ available: false, genres: [] }));
      if (g.available) genres.value = g.genres || [];
    }
  } catch (err) {
    backendError.value = err.message;
  }
});
</script>

<style scoped>
.navbar { position: sticky; top: 0; z-index: 40; background: rgba(8, 11, 20, 0.88); backdrop-filter: blur(12px); border-bottom: 1px solid var(--border-subtle); }
.nav-inner { display: flex; align-items: center; justify-content: space-between; gap: 16px; min-height: 66px; flex-wrap: wrap; padding: 8px 0; }
.brand { display: inline-flex; align-items: center; gap: 10px; text-decoration: none; color: var(--text-primary); }
.brand-icon { width: 38px; height: 38px; border-radius: 11px; background: linear-gradient(135deg, #8b5cf6, #3b82f6); display: grid; place-items: center; color: #fff; }
.brand-text { font-size: 1.25rem; font-weight: 800; }
.nav-links { display: flex; gap: 6px; flex-wrap: wrap; }
.nav-link { display: inline-flex; align-items: center; gap: 6px; background: transparent; border: 1px solid transparent; color: var(--text-secondary); padding: 8px 13px; border-radius: var(--radius-sm); font-weight: 600; cursor: pointer; }
.nav-link.active { background: rgba(139, 92, 246, 0.16); color: #ede9fe; border-color: rgba(139, 92, 246, 0.35); }
.count-pill { font-size: 0.72rem; padding: 1px 7px; border-radius: 999px; background: rgba(59, 130, 246, 0.22); }
.status-pill { display: inline-flex; align-items: center; gap: 8px; padding: 6px 12px; border-radius: 999px; font-size: 0.78rem; font-weight: 600; border: 1px solid var(--border-subtle); }
.dot { width: 8px; height: 8px; border-radius: 50%; background: #f59e0b; }
.status-pill.ready .dot { background: #38bdf8; }
.stack { display: flex; flex-direction: column; gap: 20px; }
.hero { display: grid; grid-template-columns: 1.25fr 1fr; gap: 24px; align-items: center; }
.hero-title { margin: 14px 0 12px; font-size: clamp(1.8rem, 3vw, 2.5rem); font-weight: 800; line-height: 1.15; }
.hero-desc { margin: 0 0 20px; color: var(--text-secondary); }
.hero-actions, .row-actions { display: flex; gap: 10px; flex-wrap: wrap; align-items: center; }
.hero-highlights { display: flex; flex-direction: column; gap: 12px; }
.highlight-card, .slider-card, .song-card { background: var(--bg-card); border: 1px solid var(--border-subtle); border-radius: var(--radius-md); padding: 14px; }
.highlight-num { font-size: 0.75rem; color: #a78bfa; }
.highlight-card h2 { margin: 4px 0; font-size: 0.98rem; }
.highlight-card p, .panel-desc, .muted-text { margin: 0; font-size: 0.85rem; color: var(--text-muted); }
.panel-title { margin: 0 0 4px; font-size: 1.15rem; }
.choice-grid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 12px; margin-top: 14px; }
.choice-card { display: flex; gap: 12px; padding: 14px; border-radius: var(--radius-md); border: 1px solid var(--border-subtle); background: var(--bg-card); color: var(--text-primary); text-align: left; cursor: pointer; }
.choice-card.selected { border-color: #8b5cf6; background: rgba(139, 92, 246, 0.16); }
.choice-card.selected.blue { border-color: #3b82f6; background: rgba(59, 130, 246, 0.15); }
.choice-icon { width: 38px; height: 38px; border-radius: 10px; display: grid; place-items: center; flex-shrink: 0; background: rgba(139, 92, 246, 0.16); color: #c4b5fd; }
.choice-icon.blue { background: rgba(59, 130, 246, 0.16); color: #93c5fd; }
.choice-body { display: flex; flex-direction: column; gap: 3px; }
.choice-name { font-weight: 700; }
.choice-desc { font-size: 0.78rem; color: var(--text-muted); }
.row-between { display: flex; justify-content: space-between; align-items: center; gap: 14px; flex-wrap: wrap; margin-bottom: 14px; }
.sliders-grid { display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 12px; }
.sliders-grid.muted { opacity: 0.72; }
.slider-top, .title-row, .card-footer { display: flex; justify-content: space-between; align-items: center; gap: 8px; }
.slider-range { width: 100%; accent-color: #8b5cf6; margin: 6px 0; }
.slider-help { margin: 0; font-size: 0.75rem; color: var(--text-muted); }
.cards-grid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 14px; }
.card-top { display: flex; gap: 12px; margin-bottom: 12px; }
.artwork-placeholder { width: 60px; height: 60px; border-radius: 12px; background: linear-gradient(135deg, rgba(139, 92, 246, 0.3), rgba(59, 130, 246, 0.25)); display: grid; place-items: center; position: relative; flex-shrink: 0; }
.genre-tag { position: absolute; bottom: 3px; font-size: 0.56rem; background: rgba(0, 0, 0, 0.7); padding: 1px 4px; border-radius: 4px; }
.track-info { flex: 1; min-width: 0; }
.track-name { margin: 0; font-size: 0.96rem; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.track-artist { margin: 2px 0 6px; font-size: 0.84rem; color: var(--text-secondary); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.score-badge { font-size: 0.74rem; padding: 2px 8px; border-radius: 999px; background: rgba(59, 130, 246, 0.18); color: #bfdbfe; }
.audio-grid { display: flex; flex-direction: column; gap: 6px; margin-bottom: 12px; }
.audio-row { display: grid; grid-template-columns: 78px 1fr 38px; align-items: center; gap: 8px; font-size: 0.74rem; text-transform: capitalize; }
.bar { height: 5px; border-radius: 999px; background: rgba(148, 163, 184, 0.14); overflow: hidden; }
.fill { height: 100%; background: linear-gradient(90deg, #8b5cf6, #3b82f6); }
.tempo-tag { font-size: 0.76rem; background: rgba(148, 163, 184, 0.1); padding: 4px 8px; border-radius: 8px; }
.fav-btn { width: 34px; height: 34px; border-radius: 9px; border: 1px solid var(--border-subtle); background: var(--bg-elevated); color: var(--text-secondary); display: grid; place-items: center; cursor: pointer; }
.fav-btn.active { color: #f43f5e; border-color: rgba(244, 63, 94, 0.45); }
.playlist-select, .limit-select, .text-input { background: var(--bg-elevated); border: 1px solid var(--border-subtle); border-radius: 9px; color: var(--text-primary); padding: 8px 10px; }
.playlists-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 16px; }
.track-list { list-style: none; padding: 0; margin: 12px 0 0; display: flex; flex-direction: column; gap: 8px; }
.track-row { display: flex; justify-content: space-between; align-items: center; padding: 8px 12px; background: var(--bg-card); border-radius: var(--radius-sm); }
.state-box { text-align: center; padding: 36px 20px; color: var(--text-secondary); display: flex; flex-direction: column; align-items: center; gap: 10px; }
.spinner { width: 28px; height: 28px; border: 3px solid rgba(148, 163, 184, 0.2); border-top-color: #8b5cf6; border-radius: 50%; animation: spin 0.8s linear infinite; }
@keyframes spin { to { transform: rotate(360deg); } }
.alert { padding: 12px 16px; border-radius: var(--radius-md); margin-bottom: 18px; }
.alert-warn { background: rgba(245, 158, 11, 0.14); border: 1px solid rgba(245, 158, 11, 0.35); color: #fde68a; }
.alert-error { background: rgba(244, 63, 94, 0.14); border: 1px solid rgba(244, 63, 94, 0.35); color: #fecdd3; }
.toast { position: fixed; bottom: 24px; right: 24px; background: var(--bg-elevated); border: 1px solid #8b5cf6; padding: 10px 16px; border-radius: var(--radius-sm); z-index: 50; }
.footer { border-top: 1px solid var(--border-subtle); padding: 18px 0; font-size: 0.84rem; color: var(--text-muted); }
.footer-inner { display: flex; justify-content: space-between; flex-wrap: wrap; gap: 12px; }
@media (max-width: 1020px) { .hero, .playlists-grid { grid-template-columns: 1fr; } .choice-grid, .cards-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); } .sliders-grid { grid-template-columns: repeat(3, minmax(0, 1fr)); } }
@media (max-width: 640px) { .choice-grid, .cards-grid, .sliders-grid { grid-template-columns: 1fr; } }
</style>
