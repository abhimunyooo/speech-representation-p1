import numpy as np


def add_gaussian_noise(waveform, snr_db=20):
    """
    Adds Gaussian noise based on desired SNR (Signal-to-Noise Ratio)
    Lower SNR = noisier signal
    """

    signal_power = np.mean(waveform ** 2)

    snr_linear = 10 ** (snr_db / 10)
    noise_power = signal_power / snr_linear

    noise = np.random.normal(0, np.sqrt(noise_power), waveform.shape)

    noisy_waveform = waveform + noise

    return noisy_waveform