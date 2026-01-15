import os
import torch
import torchaudio
import matplotlib.pyplot as plt

# حط هون ملف حقيقي عندك من LibriSpeech
AUDIO_PATH = r"C:\ASR_DATA\LibriSpeech\LibriSpeech\train-clean-360\14\208\14-208-0000.flac"

SAMPLE_RATE = 16000
N_MELS = 80

mel_spec = torchaudio.transforms.MelSpectrogram(
    sample_rate=SAMPLE_RATE,
    n_fft=1024,
    hop_length=256,
    win_length=1024,
    n_mels=N_MELS,
)
to_db = torchaudio.transforms.AmplitudeToDB(stype="power")


def audio_to_mel(path):
    wav, sr = torchaudio.load(path)        # (channels, T)
    if sr != SAMPLE_RATE:
        wav = torchaudio.functional.resample(wav, sr, SAMPLE_RATE)

    wav = wav.mean(0, keepdim=True)        # mono
    wav = wav / (wav.abs().max() + 1e-9)   # normalize

    mel = mel_spec(wav)                    # (1, 80, T')
    mel = to_db(mel).squeeze(0)            # (80, T')
    return mel                             # (80, T')


if __name__ == "__main__":
    print("Using file:", AUDIO_PATH)

    # 1) Waveform
    wav, sr = torchaudio.load(AUDIO_PATH)
    if sr != SAMPLE_RATE:
        wav = torchaudio.functional.resample(wav, sr, SAMPLE_RATE)
    wav = wav.mean(0)  # mono

    t = torch.arange(wav.shape[0]) / SAMPLE_RATE

    plt.figure(figsize=(8, 3))
    plt.plot(t.numpy(), wav.numpy())
    plt.xlabel("Time (s)")
    plt.ylabel("Amplitude")
    plt.title("LibriSpeech waveform")
    plt.tight_layout()
    plt.savefig("waveform_librispeech.png", dpi=200)
    plt.close()

    # 2) Mel spectrogram
    mel = audio_to_mel(AUDIO_PATH)  # (80, T')
    plt.figure(figsize=(8, 3))
    plt.imshow(mel.numpy(), aspect="auto", origin="lower")
    plt.xlabel("Time frames")
    plt.ylabel("Mel bins")
    plt.title("Mel Spectrogram (log power)")
    plt.colorbar()
    plt.tight_layout()
    plt.savefig("mel_spectrogram_librispeech.png", dpi=200)
    plt.close()

    print("Saved: waveform_librispeech.png, mel_spectrogram_librispeech.png")
