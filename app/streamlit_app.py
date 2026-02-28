import streamlit as st
import numpy as np

import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.audio_loader import load_audio, normalize_audio
from src.transforms import (
    compute_spectrogram,
    compute_log_mel_spectrogram,
    compute_mfcc
)
from src.noise import add_gaussian_noise

import matplotlib.pyplot as plt
import librosa.display

st.title("Speech Representation Lab")


uploaded_file = st.file_uploader("Upload WAV file", type=["wav"])

snr = st.slider("Noise Level (SNR dB)", 0, 40, 20)
resample_rate = st.selectbox("Resample Rate", [16000, 8000])

if uploaded_file:

    with open("temp.wav", "wb") as f:
        f.write(uploaded_file.read())

    wave, sr = load_audio("temp.wav", target_sr=resample_rate)
    wave = normalize_audio(wave)

    noisy_wave = add_gaussian_noise(wave, snr_db=snr)

    log_mel_clean = compute_log_mel_spectrogram(wave, sr)
    log_mel_noisy = compute_log_mel_spectrogram(noisy_wave, sr)

    mfcc = compute_mfcc(wave, sr)

    st.subheader("Waveform")

    fig, ax = plt.subplots()
    librosa.display.waveshow(wave, sr=sr, ax=ax)
    st.pyplot(fig)

    st.subheader("Log-Mel (Clean)")

    fig, ax = plt.subplots()
    librosa.display.specshow(log_mel_clean, sr=sr, x_axis="time", y_axis="mel", ax=ax)
    st.pyplot(fig)

    st.subheader("Log-Mel (Noisy)")

    fig, ax = plt.subplots()
    librosa.display.specshow(log_mel_noisy, sr=sr, x_axis="time", y_axis="mel", ax=ax)
    st.pyplot(fig)

    st.subheader("MFCC")

    fig, ax = plt.subplots()
    librosa.display.specshow(mfcc, x_axis="time", ax=ax)
    st.pyplot(fig)