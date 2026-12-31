"""Emotion Music Studio: generate piano clips for a mood, and read the mood of a clip.

Run:  streamlit run app.py
"""
import io
import sys
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
import generate_music
import predict
from features import log_mel

SECONDS = 10
PRESETS = {"Happy": (0.6, 0.6), "Tense": (0.6, -0.6), "Calm": (-0.6, 0.6), "Sad": (-0.6, -0.6)}
SPEC = {"sample_rate": 22050, "n_fft": 2048, "hop_length": 512, "n_mels": 128}

st.set_page_config(page_title="Emotion Music Studio", page_icon="🎹")


@st.cache_resource(show_spinner="Loading the models...")
def load_models():
    """Load both models once. Return a message for each checkpoint that is missing."""
    problems = {}
    for name, load in [("generator", generate_music.load_generator),
                       ("classifier", predict.load_classifier)]:
        try:
            load()
        except FileNotFoundError as e:
            problems[name] = str(e)
    return problems


def missing(name, problems):
    if name in problems:
        st.error(f"{problems[name]}\n\nCopy this file from your Google Drive folder "
                 "emotion-music-generation/checkpoints, then restart the app.")
    return name in problems


def spectrogram_figure(audio):
    fig, ax = plt.subplots(figsize=(7, 2.8), layout="constrained")
    mel = log_mel(audio, SPEC)
    ax.imshow(mel, origin="lower", aspect="auto", cmap="magma", vmin=-60, vmax=40,
              extent=[0, len(audio) / SPEC["sample_rate"], 0, SPEC["n_mels"]])
    ax.set(xlabel="Seconds", ylabel="Mel band")
    return fig


def plane_figure(arousal, valence):
    fig, ax = plt.subplots(figsize=(4.5, 4.5), layout="constrained")
    ax.axhline(0, color="grey", lw=1)
    ax.axvline(0, color="grey", lw=1)
    for x, y, name in [(0.5, 0.9, "Happy"), (-0.5, 0.9, "Tense"), (0.5, -0.95, "Calm"), (-0.5, -0.95, "Sad")]:
        ax.text(x, y, name, ha="center", color="grey")
    ax.scatter([np.clip(valence, -1, 1)], [np.clip(arousal, -1, 1)], s=140, color="#d6336c", zorder=3)
    ax.set(xlim=(-1, 1), ylim=(-1, 1), xlabel="Valence (negative to positive)",
           ylabel="Arousal (calm to energetic)")
    return fig


def show(fig, width="stretch"):
    st.pyplot(fig, width=width)
    plt.close(fig)


def set_mood(arousal, valence):
    st.session_state.arousal, st.session_state.valence = arousal, valence


def generate_tab(problems):
    if missing("generator", problems):
        return
    st.session_state.setdefault("arousal", 0.6)
    st.session_state.setdefault("valence", 0.6)
    for column, (name, values) in zip(st.columns(4), PRESETS.items()):
        column.button(name, on_click=set_mood, args=values, width="stretch")
    arousal = st.slider("Arousal (energy)", -1.0, 1.0, step=0.1, key="arousal")
    valence = st.slider("Valence (positivity)", -1.0, 1.0, step=0.1, key="valence")
    mood = generate_music.quadrant(arousal, valence)
    st.caption(f"Selected mood: **{mood}**. The sliders pick one of four moods, "
               "so values in the same corner give the same kind of music.")
    seed = st.number_input("Seed (another number gives another clip)", 0, 1_000_000, 0)

    if st.button("Generate", type="primary"):
        with st.spinner("Composing. This can take up to a minute on a normal PC..."):
            audio, sr, _ = generate_music.generate(arousal, valence, int(seed), SECONDS)
        wav = io.BytesIO()
        sf.write(wav, audio, sr, format="WAV", subtype="PCM_16")
        st.session_state.clip = {"wav": wav.getvalue(), "audio": audio, "mood": mood, "seed": int(seed)}

    clip = st.session_state.get("clip")
    if clip:
        st.subheader(f"{clip['mood'].capitalize()} clip, seed {clip['seed']}")
        st.audio(clip["wav"], format="audio/wav")
        show(spectrogram_figure(clip["audio"]))
        st.download_button("Download .wav", clip["wav"],
                           f"{clip['mood']}_seed{clip['seed']}.wav", "audio/wav")


def analyse_tab(problems):
    if missing("classifier", problems):
        return
    upload = st.file_uploader("Upload a clip of 5 to 15 seconds", type=["wav", "mp3", "flac", "ogg"])
    if upload is None:
        return
    st.audio(upload)
    if st.session_state.get("analysed_id") != upload.file_id:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / ("clip" + Path(upload.name).suffix)
            path.write_bytes(upload.getvalue())
            try:
                st.session_state.analysis = predict.predict_emotion(path)
            except ValueError as e:
                st.session_state.analysis = str(e)
        st.session_state.analysed_id = upload.file_id

    result = st.session_state.analysis
    if isinstance(result, str):
        st.error(result)
        return
    for column, (label, value) in zip(st.columns([1, 1, 2]), [
            ("Arousal", f"{result['arousal']:+.2f}"), ("Valence", f"{result['valence']:+.2f}"),
            ("Mood", result["mood"])]):
        column.metric(label, value)
    show(plane_figure(result["arousal"], result["valence"]), width="content")
    st.caption("The classifier learned from full songs and piano. Moods near the centre lines are "
               "uncertain, and other solo instruments may be misjudged.")


st.title("Emotion Music Studio")
problems = load_models()
generate, analyse = st.tabs(["Generate", "Analyse"])
with generate:
    generate_tab(problems)
with analyse:
    analyse_tab(problems)
