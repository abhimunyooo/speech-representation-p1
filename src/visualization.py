import matplotlib.pyplot as plt
import librosa.display


def plot_waveform(waveform, sr, title="Waveform"):
    plt.figure()
    librosa.display.waveshow(waveform, sr=sr)
    plt.title(title)
    plt.xlabel("Time")
    plt.ylabel("Amplitude")
    plt.show()


def plot_spectrogram(spec, sr, hop_length=256, title="Spectrogram"):
    plt.figure()
    librosa.display.specshow(
        spec,
        sr=sr,
        hop_length=hop_length,
        x_axis="time",
        y_axis="log"
    )
    plt.colorbar()
    plt.title(title)
    plt.show()


def plot_mel(mel_spec, sr, hop_length=256, title="Mel Spectrogram"):
    plt.figure()
    librosa.display.specshow(
        mel_spec,
        sr=sr,
        hop_length=hop_length,
        x_axis="time",
        y_axis="mel"
    )
    plt.colorbar()
    plt.title(title)
    plt.show()


def plot_mfcc(mfcc, title="MFCC"):
    plt.figure()
    librosa.display.specshow(
        mfcc,
        x_axis="time"
    )
    plt.colorbar()
    plt.title(title)
    plt.show()