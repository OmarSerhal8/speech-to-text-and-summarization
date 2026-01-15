import os
import sys
import string
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio

# ===========================
# CONFIG
# ===========================

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", DEVICE)

BASE_DIR = Path(__file__).resolve().parent

CKPT_PATH = BASE_DIR / "asr_checkpoint.pt"      # ممكن يكون dict فيه model + epoch
BEST_MODEL_PATH = BASE_DIR / "best_asr_model.pt"  # state_dict فقط (من التدريب القديم)

CHARS = list(string.ascii_lowercase + " '")
CHAR2ID = {c: i for i, c in enumerate(CHARS)}
ID2CHAR = {i: c for c, i in CHAR2ID.items()}

NUM_CHARS = len(CHARS)
BLANK_IDX = NUM_CHARS
NUM_CLASSES = NUM_CHARS + 1

N_MELS = 80
SAMPLE_RATE = 16000
USE_AMP = (DEVICE.type == "cuda")


# ===========================
# AUDIO → MEL
# ===========================

mel_spec = torchaudio.transforms.MelSpectrogram(
    sample_rate=SAMPLE_RATE,
    n_fft=1024,
    hop_length=256,
    win_length=1024,
    n_mels=N_MELS,
)
to_db = torchaudio.transforms.AmplitudeToDB(stype="power")


def audio_to_mel(path: str) -> torch.Tensor:
    """اقرأ ملف audio ورجّع log-mel normalized (T, 80)."""
    wav, sr = torchaudio.load(path)  # (channels, T)

    if sr != SAMPLE_RATE:
        wav = torchaudio.functional.resample(wav, sr, SAMPLE_RATE)

    # mono
    wav = wav.mean(0, keepdim=True)

    # normalize amplitude
    wav = wav / (wav.abs().max() + 1e-9)

    mel = mel_spec(wav)                # (1, 80, T')
    mel = to_db(mel).squeeze(0)        # (80, T')
    mel = mel.transpose(0, 1)          # (T', 80)

    mel = (mel - mel.mean()) / (mel.std() + 1e-9)
    return mel


# ===========================
# MODEL
# ===========================

class ASRModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(N_MELS, 256, kernel_size=5, padding=2),
            nn.BatchNorm1d(256),
            nn.ReLU(),

            nn.Conv1d(256, 256, kernel_size=5, padding=2),
            nn.BatchNorm1d(256),
            nn.ReLU(),

            nn.Conv1d(256, 256, kernel_size=5, padding=2),
            nn.BatchNorm1d(256),
            nn.ReLU(),
        )

        self.rnn = nn.GRU(
            input_size=256,
            hidden_size=512,
            num_layers=4,
            batch_first=True,
            bidirectional=True,
            dropout=0.2,
        )

        self.fc = nn.Linear(512 * 2, NUM_CLASSES)

    def forward(self, x):
        # x: (B, T, F)
        x = x.transpose(1, 2)      # (B, F, T)
        x = self.conv(x)           # (B, 256, T)
        x = x.transpose(1, 2)      # (B, T, 256)
        x, _ = self.rnn(x)         # (B, T, 1024)
        x = self.fc(x)             # (B, T, C)
        return F.log_softmax(x, dim=-1)


model = ASRModel().to(DEVICE)


# ===========================
# LOAD WEIGHTS
# ===========================

def load_model_weights():
    """
    تحاول تحمل:
      1) asr_checkpoint.pt لو موجود (dict فيه 'model' و 'epoch')
      2) وإلا best_asr_model.pt (state_dict مباشر)
    """
    if CKPT_PATH.exists():
        ckpt = torch.load(CKPT_PATH, map_location=DEVICE)
        if isinstance(ckpt, dict) and "model" in ckpt:
            model.load_state_dict(ckpt["model"])
            ep = ckpt.get("epoch", "?")
            print(f"✅ Loaded checkpoint from epoch {ep}")
        else:
            # احتياط لو الملف هو state_dict مباشر
            model.load_state_dict(ckpt)
            print("✅ Loaded checkpoint (state_dict only)")
    elif BEST_MODEL_PATH.exists():
        state = torch.load(BEST_MODEL_PATH, map_location=DEVICE)
        # ممكن يكون dict فيه 'model' أو state_dict مباشرة
        if isinstance(state, dict) and "model" in state:
            model.load_state_dict(state["model"])
            print("✅ Loaded best_asr_model.pt (dict with 'model')")
        else:
            model.load_state_dict(state)
            print("✅ Loaded best_asr_model.pt")
    else:
        raise FileNotFoundError("❌ No asr_checkpoint.pt or best_asr_model.pt found.")


# ===========================
# CTC GREEDY DECODER
# ===========================

def ctc_greedy(logp_seq: torch.Tensor) -> str:
    """logp_seq: (T, C) على CPU."""
    idxs = logp_seq.argmax(-1).tolist()
    out, prev = [], BLANK_IDX
    for i in idxs:
        if i != prev and i != BLANK_IDX:
            out.append(ID2CHAR[i])
        prev = i
    return "".join(out)


# ===========================
# PUBLIC API: transcribe_file
# ===========================

def transcribe_file(audio_path: str) -> str:
    """
    استدعِ هالفانكشن من Flask أو من أي سكربت تاني.
    ترجع transcript كنص.
    """
    model.eval()
    mel = audio_to_mel(audio_path).unsqueeze(0).to(DEVICE)  # (1, T, 80)
    with torch.no_grad():
        if USE_AMP and DEVICE.type == "cuda":
            with torch.cuda.amp.autocast():
                logp = model(mel)[0].cpu()  # (T, C)
        else:
            logp = model(mel)[0].cpu()
    text = ctc_greedy(logp)
    return text


# ===========================
# CLI USAGE
# ===========================

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python pred.py path/to/audio.wav")
        sys.exit(1)

    audio_path = sys.argv[1]
    if not os.path.exists(audio_path):
        print(f"File not found: {audio_path}")
        sys.exit(1)

    load_model_weights()
    print("\nTranscribing:", audio_path)
    text = transcribe_file(audio_path)
    print("\n=== TRANSCRIPT ===")
    print(text)
