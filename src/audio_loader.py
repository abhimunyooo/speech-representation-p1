import librosa
import numpy as np


def load_audio(file_path, target_sr=16000):
    """
    Loads audio file and resamples to target sampling rate.

    Returns:
        waveform (numpy array)
        sample_rate (int)
    """

    waveform, sr = librosa.load(file_path, sr=None, mono=True)

    # Resample if needed
    if sr != target_sr:
        waveform = librosa.resample(waveform, orig_sr=sr, target_sr=target_sr)
        sr = target_sr

    return waveform, sr


def normalize_audio(waveform):
    """
    Normalize waveform to range [-1, 1]
    """
    max_val = np.max(np.abs(waveform))
    if max_val > 0:
        waveform = waveform / max_val
    return waveform