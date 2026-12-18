# Song recommender.
# Read this file from top to bottom.
# The user searches for a song, the model puts it in a group (a cluster),
# and we suggest three other songs from that same group.

from pathlib import Path

import joblib
import pandas as pd
import requests
import streamlit as st

# The nine numbers the model was trained on. The order has to match the scaler.
FEATURES = [
    "danceability",
    "energy",
    "loudness",
    "speechiness",
    "acousticness",
    "instrumentalness",
    "liveness",
    "valence",
    "tempo",
]

# Ask Deezer for more songs than we show. Some will have no audio features.
DEEZER_LIMIT = 20

# How many songs to recommend from the cluster.
N_RECOMMENDATIONS = 3

# The csv and the saved model live in the context folder from the lessons.
ROOT = Path(__file__).parent
CONTEXT = ROOT / "context"


@st.cache_resource
def load_catalog():
    songs = pd.read_csv(CONTEXT / "gnod_songs.csv")
    scaler = joblib.load(CONTEXT / "models" / "scaler.joblib")
    kmeans = joblib.load(CONTEXT / "models" / "kmeans_k8.joblib")
    songs = songs.copy()
    songs["cluster"] = kmeans.predict(scaler.transform(songs[FEATURES]))
    hot100_path = CONTEXT / "hot100_songs.csv"
    if hot100_path.exists():
        hot100 = pd.read_csv(hot100_path).dropna(subset=FEATURES)
        hot100["cluster"] = kmeans.predict(scaler.transform(hot100[FEATURES]))
    else:
        hot100 = pd.DataFrame()
    return songs, hot100, scaler, kmeans

def search_deezer(query):
    """Ask Deezer for songs that match the text.

    A track without an ISRC is skipped. ReccoBeats needs that code
    to look up audio features.
    """
    response = requests.get(
        "https://api.deezer.com/search",
        params={"q": query, "limit": DEEZER_LIMIT},
        timeout=15,
    )
    response.raise_for_status()

    songs = []
    seen = set()
    for track in response.json().get("data", []):
        isrc = track.get("isrc")
        if not isrc or isrc in seen:
            continue
        seen.add(isrc)
        artist = track.get("artist") or {}
        songs.append(
            {
                "title": track.get("title") or "",
                "artist": artist.get("name") or "",
                "isrc": isrc,
            }
        )
    return songs


def audio_features_by_isrc(isrcs):
    """Audio features from ReccoBeats, one row per ISRC it knows.

    Songs ReccoBeats does not know are missing from the result.
    """
    if not isrcs:
        return {}

    # One request can take up to 40 ISRCs. We never send more than DEEZER_LIMIT.
    response = requests.get(
        "https://api.reccobeats.com/v1/audio-features",
        params={"ids": ",".join(isrcs)},
        timeout=15,
    )
    response.raise_for_status()

    found = {}
    for feature in response.json().get("content", []):
        # One ISRC can come back more than once. Keep the first row.
        code = feature.get("isrc")
        if code and code not in found:
            found[code] = feature
    return found


def songs_with_features(query):
    """Deezer matches that also have all nine audio features.

    Only these songs go in the dropdown. Without the features
    the model cannot choose a cluster.
    """
    deezer_songs = search_deezer(query)
    if not deezer_songs:
        return [], "No songs found. Try another name."

    features_by_isrc = audio_features_by_isrc([song["isrc"] for song in deezer_songs])

    ready = []
    for song in deezer_songs:
        feature = features_by_isrc.get(song["isrc"])
        if feature is None:
            continue

        # Skip the song if any of the nine numbers is missing.
        missing = False
        for name in FEATURES:
            if feature.get(name) is None:
                missing = True
                break
        if missing:
            continue

        # href is a Spotify link. The last part is the id the player needs.
        href = feature.get("href") or ""
        spotify_id = href.split("/")[-1].split("?")[0]
        if not spotify_id:
            continue

        numbers = {}
        for name in FEATURES:
            numbers[name] = feature[name]

        ready.append(
            {
                "title": song["title"],
                "artist": song["artist"],
                "spotify_id": spotify_id,
                "features": numbers,
            }
        )

    if not ready:
        return [], "Those songs have no audio features, so they cannot be clustered. Try another name."
    return ready, ""


def recommend(chosen, catalog, scaler, kmeans):
    row = pd.DataFrame([chosen["features"]])[FEATURES]
    cluster = int(kmeans.predict(scaler.transform(row))[0])
    same_cluster = catalog[catalog["cluster"] == cluster]
    same_cluster = same_cluster[same_cluster["id"] != chosen["spotify_id"]]
    n = min(N_RECOMMENDATIONS, len(same_cluster))
    if n == 0:
        return same_cluster
    return same_cluster.sample(n)
    


def show_player(spotify_id):
    """Spotify's public player. No API key."""
    st.components.v1.iframe(
        "https://open.spotify.com/embed/track/" + spotify_id,
        height=152,
    )


# --- The page ---

st.set_page_config(page_title="Song recommender", page_icon="🎵")
st.title("🎵 Song recommender")
st.caption("K-Means, k = 8")

songs, hot100, scaler, kmeans = load_catalog()

# session_state keeps values after Streamlit reruns the script.
# Without it, the dropdown and the players would disappear on the next click.
if "matches" not in st.session_state:
    st.session_state.matches = []
if "search_note" not in st.session_state:
    st.session_state.search_note = ""
if "recommendations" not in st.session_state:
    st.session_state.recommendations = None

query = st.text_input("Type a song")

if st.button("Search"):
    # A new search should not keep the previous players or the old dropdown choice.
    st.session_state.recommendations = None
    st.session_state.pop("song_choice", None)

    query = query.strip()
    if query == "":
        st.session_state.matches = []
        st.session_state.search_note = "Type a song name, then click Search."
    else:
        try:
            with st.spinner("Looking up songs..."):
                matches, note = songs_with_features(query)
            st.session_state.matches = matches
            st.session_state.search_note = note
        except requests.RequestException:
            st.session_state.matches = []
            st.session_state.search_note = "The song search did not respond. Try again."

if st.session_state.search_note:
    st.info(st.session_state.search_note)

matches = st.session_state.matches
if matches:
    labels = []
    for song in matches:
        labels.append(song["title"] + " — " + song["artist"])

    choice = st.selectbox("Pick a song", labels, key="song_choice")
    chosen = matches[labels.index(choice)]

    popular = st.toggle("Only popular songs (Billboard Hot 100)", disabled=hot100.empty)
    
    if st.button("Recommend"):
        if popular:
            picks = recommend(chosen, hot100, scaler, kmeans)
            if picks.empty:
                st.warning("No Hot 100 song in this cluster, so here are songs from the full catalogue.")
                picks = recommend(chosen, songs, scaler, kmeans)
        else:
            picks = recommend(chosen, songs, scaler, kmeans)
        st.session_state.recommendations = picks[["song", "artist", "id"]].to_dict("records")

recommendations = st.session_state.recommendations
if recommendations is not None:
    if len(recommendations) == 0:
        st.info("No other songs in this cluster.")
    else:
        st.subheader("Songs you might like")
        for song in recommendations:
            st.write("**" + song["song"] + "** — " + song["artist"])
            show_player(song["id"])
