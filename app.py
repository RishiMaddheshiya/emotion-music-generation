"""Emotion Music Studio: generate piano clips for a mood, and read the mood of a clip.

Run:  streamlit run app.py
"""
import io
import json
import sys
import tempfile
from datetime import datetime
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
from ui import (THEMES, bar, build_css, empty_state, esc, icon, icon_uri, md_html, page_head,
                section, stat_card)

SECONDS = 10
SPEC = {"sample_rate": 22050, "n_fft": 2048, "hop_length": 512, "n_mels": 128}
PAGES = [("overview", "Overview", "layout-dashboard"), ("generate", "Generate", "wand-sparkles"),
         ("analyse", "Analyse", "audio-lines"), ("results", "Model Results", "chart-column")]
MOODS = {   # name: arousal, valence, icon, description
    "happy": (0.6, 0.6, "sun", "High energy, positive"),
    "tense": (0.6, -0.6, "flame", "High energy, negative"),
    "calm": (-0.6, 0.6, "moon", "Low energy, positive"),
    "sad": (-0.6, -0.6, "cloud-rain", "Low energy, negative"),
}

st.set_page_config(page_title="Emotion Music Studio", page_icon="🎹", layout="wide",
                   initial_sidebar_state="expanded")
ss = st.session_state
for name, value in {"page": "overview", "theme": "dark", "arousal": 0.6, "valence": 0.6, "seed": 0,
                    "clip": None, "analysis": None, "activity": []}.items():
    ss.setdefault(name, value)
BUTTON_ICONS = {}


# ---------------------------------------------------------------- models and data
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


@st.cache_data
def read_result(name):
    path = ROOT / "results" / name
    return json.loads(path.read_text()) if path.exists() else None


def ready(name):
    """Show a clear message if this model's checkpoint is missing."""
    problem = load_models().get(name)
    if problem:
        st.error(f"{problem}\n\nCopy this file from your Google Drive folder "
                 "emotion-music-generation/checkpoints, then restart the app.")
    return not problem


# ---------------------------------------------------------------- small helpers
def go(page, mood=None):
    ss.page = page
    if mood:
        set_mood(mood)


def set_mood(mood):
    ss.arousal, ss.valence = MOODS[mood][:2]


def ibutton(label, key, ico, download=False, **kw):
    """A button with an icon. The icon is drawn by CSS through the button's key."""
    BUTTON_ICONS[key] = ico
    make = st.download_button if download else st.button
    return make(label, key=f"ib_{key}", width="stretch", **kw)


def keep(widget, label, name, *args, **kw):
    """A widget whose value survives a visit to another page."""
    key = f"w_{name}"
    ss[key] = ss[name]
    return widget(label, *args, key=key, on_change=lambda: ss.update({name: ss[key]}), **kw)


def log(ico, title, detail):
    ss.activity = [(ico, title, detail, datetime.now().strftime("%H:%M"))] + ss.activity[:5]


def themed_axes(size):
    colours = THEMES[ss.theme]
    fig, ax = plt.subplots(figsize=size, layout="constrained")
    fig.patch.set_alpha(0)
    ax.set_facecolor("none")
    ax.tick_params(colors=colours["muted"], labelsize=8)
    ax.xaxis.label.set_color(colours["muted"])
    ax.yaxis.label.set_color(colours["muted"])
    for side in ax.spines.values():
        side.set_visible(False)
    return fig, ax, colours


def show(fig):
    image = io.BytesIO()
    fig.savefig(image, format="png", dpi=160, transparent=True)
    plt.close(fig)
    st.image(image, width="stretch")


def show_spectrogram(audio):
    fig, ax, _ = themed_axes((8, 2.8))
    ax.imshow(log_mel(audio, SPEC), origin="lower", aspect="auto", cmap="magma", vmin=-60, vmax=40,
              extent=[0, len(audio) / SPEC["sample_rate"], 0, SPEC["n_mels"]])
    ax.set(xlabel="Seconds", ylabel="Mel band")
    show(fig)


def show_plane(arousal, valence):
    fig, ax, c = themed_axes((7, 3.9))
    ax.axhline(0, color=c["muted"], lw=0.8, alpha=0.5)
    ax.axvline(0, color=c["muted"], lw=0.8, alpha=0.5)
    here = generate_music.quadrant(arousal, valence)
    for mood, (a, v, _, _) in MOODS.items():
        ax.fill_between([0, np.sign(v)], 0, np.sign(a), color=c["accent"], alpha=0.16 if mood == here else 0.04, lw=0)
        ax.text(np.sign(v) * 0.5, np.sign(a) * 0.86, mood.capitalize(), ha="center", va="center",
                color=c["text"] if mood == here else c["muted"], fontsize=10)
    x, y = np.clip(valence, -1, 1), np.clip(arousal, -1, 1)
    ax.scatter([x], [y], s=420, color=c["accent"], alpha=0.25, lw=0)
    ax.scatter([x], [y], s=110, color=c["accent"], edgecolor="white", lw=1.5, zorder=3)
    ax.set(xlim=(-1, 1), ylim=(-1, 1), xlabel="Valence (negative to positive)",
           ylabel="Arousal (calm to energetic)")
    show(fig)


# ---------------------------------------------------------------- pages
def page_overview():
    with st.container(key="hero"):
        md_html('<div class="ta-kicker">AI music and emotion</div>'
                '<div class="ta-h1">Emotion Music Studio</div>'
                '<p class="ta-sub">Compose a piano clip for a mood, or find the mood of any short clip.</p>')
        st.write("")
        left, right, _ = st.columns([1, 1, 2])
        with left:
            ibutton("GENERATE MUSIC", "hero_generate", "wand-sparkles", type="primary", on_click=go, args=("generate",))
        with right:
            ibutton("ANALYSE A CLIP", "hero_analyse", "audio-lines", on_click=go, args=("analyse",))

    st.write("")
    test, piano = read_result("classifier_test.json"), read_result("classifier_piano.json")
    right_moods = sum(piano["new"]["generated_right"].values()) if piano else None
    cards = [("songs", "library", "1,744", "Songs used", "DEAM, for reading emotion"),
             ("piano", "music", "1,078", "Piano clips used", "EMOPIA, for composing"),
             ("energy", "gauge", f"{test['arousal']['model']['Pearson']:.2f}" if test else "n/a",
              "Arousal correlation", "On unseen songs, 1 is perfect"),
             ("match", "target", f"{right_moods / 80:.0%}" if piano else "n/a",
              "Mood match", "80 generated clips, chance is 25%")]
    for column, card in zip(st.columns(4), cards):
        with column:
            stat_card(f"s_{card[0]}", *card[1:])

    left, right = st.columns([3, 2], gap="medium")
    with left:
        section("Start with a mood")
        columns = st.columns(2) + st.columns(2)
        for column, (mood, (_, _, ico, text)) in zip(columns, MOODS.items()):
            with column, st.container(key=f"card_mood_{mood}"):
                md_html(f'<div class="ta-mood"><div class="ta-tile-ico">{icon(ico, 20)}</div><div>'
                        f'<div class="ta-h3">{mood.capitalize()}</div><span class="ta-small">{text}</span></div></div>')
                ibutton("Compose", f"start_{mood}", "arrow-right", on_click=go, args=("generate", mood))
    with right:
        section("Recent activity")
        if not ss.activity:
            empty_state("history", "Nothing yet", "Clips you generate or analyse in this session appear here.")
        else:
            with st.container(key="panel_right"):
                md_html("".join(f'<div class="ta-act"><div class="ta-tile-ico">{icon(ico, 16)}</div><div><b>{esc(title)}</b>'
                                f'<span class="ta-small">{esc(detail)} · {when}</span></div></div>'
                                for ico, title, detail, when in ss.activity))


def page_generate():
    page_head("wand-sparkles", "Generate", "Choose a mood and compose a new 10 second piano clip")
    if not ready("generator"):
        return
    left, right = st.columns([2, 3], gap="medium")
    with left, st.container(key="panel_left"):
        for column, mood in zip(st.columns(2) + st.columns(2), MOODS):
            with column:
                ibutton(mood.capitalize(), f"mood_{mood}", MOODS[mood][2], on_click=set_mood, args=(mood,))
        arousal = keep(st.slider, "Arousal (energy)", "arousal", -1.0, 1.0, step=0.1)
        valence = keep(st.slider, "Valence (positivity)", "valence", -1.0, 1.0, step=0.1)
        mood = generate_music.quadrant(arousal, valence)
        md_html(f'<span class="ta-chip accent">{icon(MOODS[mood][2], 14)} Selected mood: {mood.capitalize()}</span>'
                '<p class="ta-small">The sliders pick one of four moods, so values in the same corner '
                'give the same kind of music.</p>')
        seed = int(keep(st.number_input, "Seed (another number gives another clip)", "seed", 0, 1_000_000))
        pressed = ibutton("Generate", "generate", "wand-sparkles", type="primary")

    with right:
        if pressed:
            with st.spinner("Composing. This can take up to a minute on a normal PC..."):
                audio, sr, notes = generate_music.generate(arousal, valence, seed, SECONDS)
            wav = io.BytesIO()
            sf.write(wav, audio, sr, format="WAV", subtype="PCM_16")
            ss.clip = {"wav": wav.getvalue(), "audio": audio, "mood": mood, "seed": seed, "notes": len(notes)}
            log(MOODS[mood][2], f"{mood.capitalize()} clip, seed {seed}", "Generated")
        clip = ss.clip
        if not clip:
            empty_state("music", "Your clip appears here", "Choose a mood, then press Generate.")
            return
        with st.container(key="panel_right"):
            md_html(f'<div class="ta-kicker">New clip</div><div class="ta-h3">{clip["mood"].capitalize()}, '
                    f'seed {clip["seed"]}</div>'
                    f'<span class="ta-small">{SECONDS} seconds · {clip["notes"]} notes</span>')
            st.audio(clip["wav"], format="audio/wav")
            show_spectrogram(clip["audio"])
            ibutton("Download .wav", "download", "download", download=True, data=clip["wav"],
                    file_name=f"{clip['mood']}_seed{clip['seed']}.wav", mime="audio/wav")


def analyse_upload(upload):
    """Score an uploaded clip and keep the answer (or the error message) in the session."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / ("clip" + Path(upload.name).suffix)
        path.write_bytes(upload.getvalue())
        try:
            result = predict.predict_emotion(path)
            log("audio-lines", upload.name, f"Analysed as {result['mood']}")
        except ValueError as e:
            result = str(e)
    ss.analysis = {"id": upload.file_id, "name": upload.name, "wav": upload.getvalue(), "result": result}


def page_analyse():
    page_head("audio-lines", "Analyse", "Upload a short clip to see its energy, positivity and mood")
    if not ready("classifier"):
        return
    left, right = st.columns([2, 3], gap="medium")
    with left, st.container(key="panel_left"):
        upload = st.file_uploader("Clip of 5 to 15 seconds", type=["wav", "mp3", "flac", "ogg"])
        if upload and (not ss.analysis or ss.analysis["id"] != upload.file_id):
            analyse_upload(upload)
        if ss.analysis:
            md_html(f'<span class="ta-small">{esc(ss.analysis["name"])}</span>')
            st.audio(ss.analysis["wav"])
        md_html('<p class="ta-small">The classifier learned from full songs and piano. Moods near the centre lines '
                'are uncertain. A sound that is not music, such as a beep, still gets one of the four moods.</p>')
    with right:
        if not ss.analysis:
            empty_state("audio-lines", "The result appears here", "Upload a wav, mp3, flac or ogg file.")
            return
        result = ss.analysis["result"]
        if isinstance(result, str):
            st.error(result)
            return
        mood = generate_music.quadrant(result["arousal"], result["valence"])
        with st.container(key="panel_right"):
            md_html(f'<div class="ta-mood"><div class="ta-tile-ico">{icon(MOODS[mood][2], 22)}</div><div>'
                    f'<div class="ta-kicker">Predicted mood</div><div class="ta-h2">{esc(result["mood"])}</div></div></div>')
            for column, name in zip(st.columns(2), ("arousal", "valence")):
                with column:
                    md_html(f'<div class="ta-stat"><div class="ta-stat-label">{name.capitalize()}</div>'
                            f'<div class="ta-stat-val">{result[name]:+.2f}</div>{bar(50 * (result[name] + 1))}</div>')
            st.write("")
            show_plane(result["arousal"], result["valence"])


def page_results():
    page_head("chart-column", "Model Results", "Measured on data the models did not train on")
    test, piano = read_result("classifier_test.json"), read_result("classifier_piano.json")
    if not test or not piano:
        st.error("The result files are missing. Copy classifier_test.json and classifier_piano.json into the results folder.")
        return
    left, right = st.columns(2, gap="medium")
    with left:
        section("Reading emotion", f"{test['test_segments']} segments from unseen songs")
        with st.container(key="panel_left"):
            rows = "".join(
                f"<tr><td>{d.capitalize()}</td><td>{test[d]['model']['RMSE']:.3f}</td><td>{test[d]['baseline']['RMSE']:.3f}</td>"
                f"<td>{test[d]['model']['R2']:.2f}</td><td>{test[d]['model']['Pearson']:.2f}</td></tr>"
                for d in ("arousal", "valence"))
            md_html("<table><tr><th></th><th>RMSE</th><th>Baseline RMSE</th><th>R²</th><th>Pearson</th></tr>"
                    f"{rows}</table><p class='ta-small'>Lower RMSE is better. The baseline always predicts the "
                    "training average.</p>")
    with right:
        hits = piano["new"]["generated_right"]
        section("Composing for a mood", f"{sum(hits.values())} of 80 generated clips right")
        with st.container(key="panel_right"):
            md_html("".join(f'<p style="margin:0 0 4px">{m.capitalize()} <span class="ta-small">{hits[m]} of 20</span></p>'
                            f'{bar(hits[m] * 5)}<div style="height:12px"></div>' for m in MOODS)
                    + '<p class="ta-small">Scored by our own classifier. Guessing would give 5 of 20. The generator and the '
                      'classifier both learned from EMOPIA, so this does not replace human listeners.</p>')


# ---------------------------------------------------------------- layout
def sidebar():
    problems = load_models()
    with st.sidebar:
        md_html(f'<div class="ta-brand"><div class="ta-logo">{icon("music", 21)}</div>'
                '<div><b>MUSIC STUDIO</b><small>EMOTION AI</small></div></div>')
        with st.container(key="navgroup"):
            for page, label, _ in PAGES:
                st.button(label, key=f"nav_{page}", on_click=go, args=(page,), width="stretch")
        rows = ""
        for name, title, detail in [("generator", "Composer", "Transformer, piano"),
                                    ("classifier", "Emotion reader", "CNN, spectrograms")]:
            bad = name in problems
            rows += (f'<div class="ta-status-row"><span class="ta-dot {"bad" if bad else "ok"}"></span>'
                     f'<div><b>{title}</b>{"Checkpoint missing" if bad else detail}</div></div>')
        md_html(f'<div class="ta-status">{rows}</div>')
        ss["w_theme"] = ss.theme == "dark"
        st.toggle("Dark mode", key="w_theme",
                  on_change=lambda: ss.update(theme="dark" if ss.w_theme else "light"))


md_html(build_css(ss.theme, tuple((page, ico) for page, _, ico in PAGES), ss.page))
sidebar()
with st.container(key=f"page_{ss.page}"):
    {"overview": page_overview, "generate": page_generate,
     "analyse": page_analyse, "results": page_results}[ss.page]()
md_html("<style>" + "".join(f".st-key-ib_{key}{{--ico:{icon_uri(ico)};}}" for key, ico in BUTTON_ICONS.items())
        + "</style>")
