# Emotionally Classified Music Generation

This project places music on the arousal (energy) and valence (positivity) plane. One Streamlit app does two jobs:

1. **Analyse:** predict the arousal, valence and mood of a 5 to 15 second clip.
2. **Generate:** compose a new 10 second piano clip for a chosen mood.

**Demo video:** ADD_VIDEO_LINK_HERE

## Architecture

```mermaid
flowchart LR
    subgraph Analyse
        A[DEAM songs] --> B[Log-Mel-spectrograms<br>128 x 256] --> C[CNN regressor] --> D[Arousal, valence, mood]
    end
    subgraph Generate
        E[EMOPIA piano MIDI] --> F[4 tokens per note<br>wait, key, hold, strength] --> G[Transformer<br>conditioned on mood] --> H[NumPy piano synthesiser] --> I[.wav]
    end
    D --> J[Streamlit app]
    I --> J
```

## Results

### Emotion classifier (174 unseen DEAM songs, 870 segments)

| | RMSE | R² | Pearson |
|---|---|---|---|
| Arousal, CNN | **0.176** | 0.614 | 0.788 |
| Arousal, always predict the training mean | 0.285 | -0.013 | n/a |
| Valence, CNN | **0.189** | 0.358 | 0.629 |
| Valence, always predict the training mean | 0.240 | -0.030 | n/a |

A CNN + LSTM was also trained. It did not beat the CNN on validation, so the smaller CNN was kept. This was tested with one random seed.

### Music generator (20 clips per mood)

| Judge | Real EMOPIA clips | Generated clips |
|---|---|---|
| Note-based judge (speed, strength, pitch, note length, major or minor) | 82/116 (71%) | **49/80 (61%)** |
| Our DEAM classifier | 27/116 (23%) | 20/80 (25%) |

Guessing at random gives 25%. No generated clip contained a run of 16 notes found in the training data, even after transposing.

### What did not work

A Conditional VAE on spectrograms was tried first. Its clips sounded like noise, and our classifier matched the target mood for only 20 of 80 clips. It had mostly tied mood to loudness, and its spectrograms were blurred. The code is kept in `src/cvae.py`, `src/train_cvae.py` and `src/generate.py`.

## Sample clips

| Mood | Clips |
|---|---|
| Happy | [seed 0](samples/happy_seed0.wav), [seed 1](samples/happy_seed1.wav) |
| Tense | [seed 0](samples/tense_seed0.wav), [seed 1](samples/tense_seed1.wav) |
| Calm | [seed 0](samples/calm_seed0.wav), [seed 1](samples/calm_seed1.wav) |
| Sad | [seed 0](samples/sad_seed0.wav), [seed 1](samples/sad_seed1.wav) |

## Setup and run (Windows)

```bat
python -m venv .venv
.venv\Scripts\activate.bat
python -m pip install -r requirements.txt
streamlit run app.py
```

The app needs `classifier.pt` and `music.pt` in the `checkpoints` folder. They are not stored in Git. Train them with the steps below.

## Train from scratch (Google Colab with a GPU)

```bash
python src/preprocess.py            # DEAM to spectrograms, downloads about 16 GB
python src/train_classifier.py      # CNN and CNN + LSTM, keeps the better one
python src/evaluate_classifier.py
python src/midi_data.py             # EMOPIA to tokens
python src/train_music.py
python src/evaluate_music.py
python verify_project.py            # final checks
```

Training resumes from the last checkpoint if Colab disconnects.

## Limitations

- **The classifier fails on solo piano.** It learned from full songs and labels most synthesised piano clips as sad, including real human pieces. It cannot be used to prove the mood of our generated clips.
- **The sliders choose one of four moods.** EMOPIA labels only the quadrant, so arousal 0.6 and 0.9 give the same kind of music.
- **Valence is harder than arousal.** It depends on harmony, melody and lyrics, which a spectrogram shows less directly.
- **Sad is the weakest mood** for the note-based judge, with 9 of 20 clips right.
- **Happy and tense clips are busier than real ones,** at about 13 notes per second against 9.
- **58 DEAM songs were left out.** They are full-length, but this copy gives them only 30 seconds of labels with unclear timing.
- **The piano sound is a simple synthesiser,** not a recorded piano.

## Datasets and credits

- **DEAM:** Aljanaki, Yang and Soleymani, *Developing a benchmark for emotional analysis of music*, PLOS ONE, 2017. Licence CC BY-NC, non-commercial use only. Copy used: [Rehead/DEAM_continuous_annotations](https://huggingface.co/datasets/Rehead/DEAM_continuous_annotations).
- **EMOPIA:** Hung, Ching, Doh, Kim, Nam and Yang, *EMOPIA: A Multi-Modal Pop Piano Dataset for Emotion Recognition and Emotion-based Music Generation*, ISMIR, 2021. Licence CC BY 4.0. Copy used: [30yu/emopia](https://huggingface.co/datasets/30yu/emopia).
