from src.audio_loader import load_audio, normalize_audio
from src.transforms import compute_spectrogram, compute_log_mel_spectrogram, compute_mfcc
from src.visualization import plot_waveform, plot_spectrogram, plot_mel, plot_mfcc
from src.noise import add_gaussian_noise

wave, sr = load_audio("data/sample.wav")
wave = normalize_audio(wave)

noisy_wave = add_gaussian_noise(wave, snr_db=10)

spec = compute_spectrogram(wave, sr)
log_mel = compute_log_mel_spectrogram(wave, sr)
mfcc = compute_mfcc(wave, sr)

noisy_log_mel = compute_log_mel_spectrogram(noisy_wave, sr)

plot_waveform(wave, sr, "Original Waveform")
plot_waveform(noisy_wave, sr, "Noisy Waveform")

plot_spectrogram(spec, sr, title="Spectrogram")
plot_mel(log_mel, sr, title="Log-Mel Clean")
plot_mel(noisy_log_mel, sr, title="Log-Mel Noisy")

plot_mfcc(mfcc, title="MFCC")