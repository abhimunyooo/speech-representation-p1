import librosa
import numpy as np


def compute_spectrogram(waveform, sr, n_fft=1024, hop_length=256):
    """
    Computes magnitude spectrogram
    """
    stft = librosa.stft(waveform, n_fft=n_fft, hop_length=hop_length)
    spectrogram = np.abs(stft)
    return spectrogram


def compute_mel_spectrogram(waveform, sr, n_fft=1024, hop_length=256, n_mels=80):
    """
    Computes Mel Spectrogram
    """
    mel_spec = librosa.feature.melspectrogram(
        y=waveform,
        sr=sr,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mels
    )
    return mel_spec


def compute_log_mel_spectrogram(waveform, sr, n_fft=1024, hop_length=256, n_mels=80):
    """
    Computes Log-Mel Spectrogram
    """
    mel_spec = compute_mel_spectrogram(waveform, sr, n_fft, hop_length, n_mels)
    log_mel = librosa.power_to_db(mel_spec)
    return log_mel


def compute_mfcc(waveform, sr, n_mfcc=13):
    """
    Computes MFCCs
    """
    mfcc = librosa.feature.mfcc(
        y=waveform,
        sr=sr,
        n_mfcc=n_mfcc
    )
    return mfcc