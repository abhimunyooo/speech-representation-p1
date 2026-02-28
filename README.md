# Speech Representation Lab

## Overview

This project explores how raw speech audio is transformed into machine-understandable representations used in modern speech systems such as ASR (Speech-to-Text) and TTS (Text-to-Speech).

Rather than focusing on modeling, this project builds intuition around the **acoustic feature layer** — the foundation upon which all speech models operate.

The system provides an interactive toolkit to visualize and analyze how different speech representations behave under real-world conditions such as noise and sampling changes.

---

## Objectives

* Understand the transformation pipeline from waveform → features
* Compare robustness of different representations under noise
* Build intuition behind why modern speech systems prefer Log-Mel features
* Simulate real-world audio degradation scenarios

---

## Features

The toolkit allows you to:

* Load and normalize audio

* Resample audio (8kHz vs 16kHz)

* Inject Gaussian noise with adjustable SNR

* Visualize:

  * Waveform
  * Spectrogram
  * Log-Mel Spectrogram
  * MFCC

* Compare clean vs noisy representations

* Quantify representation stability using normalized shift

---

## Project Structure

```
project_1_speech_representation/

├── app/
│   └── streamlit_app.py
│
├── data/
│   └── sample.wav
│
├── notebooks/
│   └── mini_assessment_1.ipynb
│
├── src/
│   ├── __init__.py
│   ├── audio_loader.py
│   ├── noise.py
│   ├── transforms.py
│   └── visualization.py
│
├── requirements.txt
└── test.py
```

---

## Key Concepts Explored

| Representation | Purpose                       |
| -------------- | ----------------------------- |
| Waveform       | Raw signal                    |
| Spectrogram    | Time-frequency energy         |
| Log-Mel        | Perceptual scaling            |
| MFCC           | Spectral envelope compression |

---

## Mini Assessment Insight

We compared representation stability under Gaussian noise using:

**Normalized Shift**

```
shift = mean(|clean - noisy|) / mean(|clean|)
```

### Observations

* Spectrogram is most sensitive to noise
* Log-Mel shows highest robustness
* MFCC shows moderate change due to cepstral redistribution

This supports the design choice in modern ASR systems:

> Log-Mel features are preferred over MFCC for neural modeling due to improved noise robustness.

---

## Running the App

Install dependencies:

```
pip install -r requirements.txt
```

Run Streamlit:

```
streamlit run app/streamlit_app.py
```

---

## Learning Outcome

This project builds foundational understanding of:

* Acoustic feature representations
* Noise impact on speech signals
* Perceptual vs physical signal modeling

It serves as the first step toward building real-world ASR and TTS systems.