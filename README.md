# BreathPrint

A screener that listens to a lung recording and flags whether the breathing sounds healthy or not. I built it for the Veritas AI Hackathon, where it won an Excellence Award. The idea is a cheap first check for clinics that don't have much equipment: record with a digital stethoscope, upload the clip, get a flag and a short triage report.

It's not a diagnosis tool and hasn't been tested anywhere near a clinic.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/FilledDown/BreathPrint/blob/main/BreathPrint.ipynb)

### how it works
The data is the ICBHI Respiratory Sound Database from Kaggle: 920 recordings from 126 patients. Each recording gets cut into 5 second windows, turned into a 128-band mel spectrogram, and fed to a ResNet18 retrained to output healthy or unhealthy. At the end there's a Gradio app where you upload a recording and it scores every clip and writes up a report.

### results, and why they're lower than the first number
The dataset is really lopsided (only 35 of the 920 recordings are healthy), and the same patient shows up in lots of clips. If clips from one patient land in both training and testing, the model just learns to recognize that patient and the score looks amazing. So every split here is by patient, and nobody in the test set was ever seen in training.

| Test | Balanced accuracy | ROC AUC |
|---|---|---|
| 30 held-out patients | 94.4% (95% CI 88.3 to 97.6) | 0.973 |
| 4-fold cross-validation, all 126 patients | 78.0% (95% CI 68.3 to 87.0) | 0.914 |
| Only one stethoscope model (Meditron), 64 patients | 74.4% (95% CI 64.9 to 83.0) | 0.833 |

The first row looks great, but that test set only had 3 healthy clips, so I don't trust it much. Cross-validation over everyone is the honest number. The last row is there because every healthy recording came from one stethoscope model while the unhealthy ones came from several, so the model could partly be learning the device instead of the lungs. With only one device, it still gets 74%, so it is picking up something real, just less than the headline.

Plain accuracy is useless here: always guessing "unhealthy" scores 98% on the held-out set.

### running it
Open the notebook in Colab with a GPU runtime. It downloads the dataset with the Kaggle API, so add `KAGGLE_USERNAME` and `KAGGLE_KEY` as Colab secrets first. Run the cells in order: setup, training, cross-validation, the device check, then the app cell, which prints a Gradio link.
