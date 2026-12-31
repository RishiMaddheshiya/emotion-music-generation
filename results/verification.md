| # | Requirement | Evidence | Status |
|---|---|---|---|
| 1 | Audio becomes labelled spectrograms | 8719 spectrograms from 1744 songs, each with arousal and valence | PASS |
| 2 | No song in two splits | 0 shared songs; train 1396, val 174, test 174 | PASS |
| 3 | Classifier beats the mean baseline | arousal RMSE 0.183 vs 0.285; valence RMSE 0.205 vs 0.240 | PASS |
| 4 | predict_emotion on 5, 10, 15 s | returned arousal, valence and mood for 5, 10 and 15 s clips | PASS |
| 5 | Generated .wav files are valid | 80/80 files valid | PASS |
| 6 | Four moods, seeds differ | 4 moods: same seed gives the same clip, another seed gives a different one | PASS |
| 7a | Mood right above chance, our classifier | 51/80 right (64%), chance is 25% | PASS |
| 7b | High arousal scores above low arousal | high-arousal requests +0.17, low-arousal requests -0.33 | PASS |
| 7c | Mood right above chance, note judge | 49/80 right (61%), chance is 25% | PASS |
| 8 | Listeners recognise moods | 5/8 right from 1 listener(s), chance is 25% | PASS |
| 9 | Generate and Analyse work in the Streamlit app | confirmed by the author on a Windows PC | PASS |
| 10 | GitHub repo with samples and video link | samples for all four moods are in the repo, the video link is not added yet | PENDING |
