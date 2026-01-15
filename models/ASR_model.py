import os
import string
import random
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchaudio
from tqdm import tqdm

# ===========================
# CONFIG
# ===========================

LIBRI_DIR = r"C:\ASR_DATA\LibriSpeech\LibriSpeech\train-clean-360" 

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("\nUsing device:", DEVICE)


CHARS = list(string.ascii_lowercase + " '")
CHAR2ID = {c: i for i, c in enumerate(CHARS)}
ID2CHAR = {i: c for c, i in CHAR2ID.items()}

NUM_CHARS = len(CHARS)
BLANK_IDX = NUM_CHARS         
NUM_CLASSES = NUM_CHARS + 1   

N_MELS = 80
SAMPLE_RATE = 16000

BATCH_SIZE = 16
EPOCHS = 50
LR = 3e-4
NUM_WORKERS = 0
STEPS_PER_EPOCH = 2000 

MAX_PAIRS = None           
USE_SPECAUGMENT = True
USE_AMP = (DEVICE.type == "cuda")  # Mixed precision


BEST_MODEL_PATH = "best_asr_model.pt"
CKPT_PATH = "asr_checkpoint.pt"


# ===========================
# TEXT FUNCTIONS
# ===========================

def clean_text(t: str):
    t = t.lower()
    t = "".join(c if c in CHAR2ID else " " for c in t)
    return " ".join(t.split())


def text_to_ids(t):
    return [CHAR2ID[c] for c in t if c in CHAR2ID]


# ===========================
# LOAD LIBRISPEECH
# ===========================

def load_librispeech_pairs(base_dir, max_pairs=None):
    pairs = []
    base_dir = Path(base_dir)

    for root, dirs, files in os.walk(base_dir):
        txt_files = [f for f in files if f.endswith(".txt")]
        if not txt_files:
            continue

       
        with open(os.path.join(root, txt_files[0]), "r", encoding="utf-8") as f:
            for line in f:
                try:
                    fid, text = line.strip().split(" ", 1)
                except ValueError:
                    continue

                flac = os.path.join(root, fid + ".flac")
                if not os.path.exists(flac):
                    continue

                t = clean_text(text)
                ids = text_to_ids(t)
                if not ids:
                    continue

                pairs.append((flac, ids))
                if max_pairs and len(pairs) >= max_pairs:
                    return pairs
    return pairs


print("\nLoading LibriSpeech...")
pairs = load_librispeech_pairs(LIBRI_DIR, MAX_PAIRS)
print("Total pairs:", len(pairs))

random.shuffle(pairs)
split = int(len(pairs) * 0.95)
train_pairs = pairs[:split]
val_pairs = pairs[split:]

print("Train:", len(train_pairs))
print("Val:", len(val_pairs))


# ===========================
# MEL FEATURE EXTRACTOR
# ===========================

mel_spec = torchaudio.transforms.MelSpectrogram(
    sample_rate=SAMPLE_RATE,
    n_fft=1024,
    hop_length=256,
    win_length=1024,
    n_mels=N_MELS,
)
to_db = torchaudio.transforms.AmplitudeToDB(stype="power")


def audio_to_mel(path):
    wav, sr = torchaudio.load(path)      # (channels, T)
    if sr != SAMPLE_RATE:
        wav = torchaudio.functional.resample(wav, sr, SAMPLE_RATE)

    # mono
    wav = wav.mean(0, keepdim=True)      # (1, T)

    # normalize amplitude
    wav = wav / (wav.abs().max() + 1e-9)

    mel = mel_spec(wav)                  # (1, 80, T')
    mel = to_db(mel).squeeze(0).transpose(0, 1)  # (T', 80)

    # mean-variance norm
    mel = (mel - mel.mean()) / (mel.std() + 1e-9)
    return mel  # (T, 80)


# ===========================
# SPECAUGMENT
# ===========================

def spec_augment(x, tmask=40, fmask=15):
    x = x.clone()
    T, F = x.shape

    # time mask
    t = random.randint(0, tmask)
    if T - t > 0 and t > 0:
        t0 = random.randint(0, T - t)
        x[t0:t0+t, :] = 0

    # freq mask
    f = random.randint(0, fmask)
    if F - f > 0 and f > 0:
        f0 = random.randint(0, F - f)
        x[:, f0:f0+f] = 0

    return x


# ===========================
# DATASET + COLLATE
# ===========================

class LibriDataset(Dataset):
    def __init__(self, pairs, train: bool):
        self.pairs = pairs
        self.train = train

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        p, lab = self.pairs[i]
        mel = audio_to_mel(p)
        if self.train and USE_SPECAUGMENT:
            mel = spec_augment(mel)
        return mel, torch.tensor(lab, dtype=torch.long)


def collate(batch):
    mels, labs = zip(*batch)
    in_len = torch.tensor([m.shape[0] for m in mels], dtype=torch.long)
    tg_len = torch.tensor([l.shape[0] for l in labs], dtype=torch.long)

    B = len(batch)
    T = int(in_len.max())
    L = int(tg_len.max())

    mel_pad = torch.zeros(B, T, N_MELS)
    lab_pad = torch.zeros(B, L, dtype=torch.long)

    for i, (m, l) in enumerate(zip(mels, labs)):
        mel_pad[i, :m.shape[0]] = m
        lab_pad[i, :l.shape[0]] = l

    return mel_pad, lab_pad, in_len, tg_len


train_ds = LibriDataset(train_pairs, True)
val_ds = LibriDataset(val_pairs, False)

train_loader = DataLoader(
    train_ds,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS,
    collate_fn=collate,
    pin_memory=(DEVICE.type == "cuda"),
)

val_loader = DataLoader(
    val_ds,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    collate_fn=collate,
    pin_memory=(DEVICE.type == "cuda"),
)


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
        x = x.transpose(1, 2)        # (B, F, T)
        x = self.conv(x)             # (B, 256, T)
        x = x.transpose(1, 2)        # (B, T, 256)
        x, _ = self.rnn(x)           # (B, T, 1024)
        x = self.fc(x)               # (B, T, C)
        return F.log_softmax(x, dim=-1)


model = ASRModel().to(DEVICE)
criterion = nn.CTCLoss(blank=BLANK_IDX, zero_infinity=True)
opt = torch.optim.AdamW(model.parameters(), lr=LR)

print("\nModel params (M):", sum(p.numel() for p in model.parameters()) / 1e6)

scaler = torch.cuda.amp.GradScaler(enabled=USE_AMP)

# ===========================
# RESUME CHECKPOINT
# ===========================

best = float("inf")
start_epoch = 1

if os.path.exists(CKPT_PATH):
    try:
        ckpt = torch.load(CKPT_PATH, map_location=DEVICE)
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["opt"])
        scaler.load_state_dict(ckpt["scaler"])
        best = ckpt.get("best", float("inf"))
        start_epoch = ckpt["epoch"] + 1
        print(f"✅ Resuming from epoch {ckpt['epoch'] + 1} (best val = {best:.3f})")
    except Exception as e:
        print(f"⚠️ Failed to load checkpoint: {e}")
        if os.path.exists(BEST_MODEL_PATH):
            try:
                model.load_state_dict(torch.load(BEST_MODEL_PATH, map_location=DEVICE))
                print("✅ Loaded best model weights (no checkpoint).")
            except Exception as e2:
                print(f"⚠️ Failed to load best model: {e2}")
else:
    
    if os.path.exists(BEST_MODEL_PATH):
        try:
            model.load_state_dict(torch.load(BEST_MODEL_PATH, map_location=DEVICE))
            print("✅ Loaded best model weights (starting training from epoch 1).")
        except Exception as e:
            print(f"⚠️ Failed to load best model: {e}")
    else:
        print("🚀 No checkpoint / best model found. Starting from scratch.")


# ===========================
# CTC GREEDY DECODER
# ===========================

def ctc_greedy(logp_seq):
    # logp_seq: (T, C) على CPU
    idxs = logp_seq.argmax(-1).tolist()
    out, prev = [], BLANK_IDX
    for i in idxs:
        if i != prev and i != BLANK_IDX:
            out.append(ID2CHAR[i])
        prev = i
    return "".join(out)


# ===========================
# VALIDATION
# ===========================

def validate():
    model.eval()
    tot, n = 0.0, 0
    with torch.no_grad():
        for mel, lab, in_len, tg_len in tqdm(val_loader, desc="val"):
            mel = mel.to(DEVICE)
            lab = lab.to(DEVICE)

            with torch.cuda.amp.autocast(enabled=USE_AMP):
                out = model(mel).transpose(0, 1)  # (T,B,C)
                loss = criterion(out, lab, in_len, tg_len)

            tot += loss.item()
            n += 1

    return tot / max(1, n)


# ===========================
# TRAINING LOOP
# ===========================

if __name__ == "__main__":
    for ep in range(start_epoch, EPOCHS + 1):
        print(f"\n===== Epoch {ep}/{EPOCHS} =====")
        model.train()

        tot, steps = 0.0, 0
        pbar = tqdm(train_loader, total=STEPS_PER_EPOCH, desc="train")

        for mel, lab, in_len, tg_len in pbar:
            if steps >= STEPS_PER_EPOCH:
                break

            mel = mel.to(DEVICE)
            lab = lab.to(DEVICE)

            with torch.cuda.amp.autocast(enabled=USE_AMP):
                out = model(mel).transpose(0, 1)  # (T,B,C)
                loss = criterion(out, lab, in_len, tg_len)

            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()

            tot += loss.item()
            steps += 1
            pbar.set_postfix({"loss": f"{tot/steps:.3f}"})

        val_loss = validate()
        print(f"Epoch {ep} | train={tot/steps:.3f} | val={val_loss:.3f}")

        if val_loss < best:
            best = val_loss
            torch.save(model.state_dict(), BEST_MODEL_PATH)
            print("🔥 Saved best model!")

       
        torch.save(
            {
                "epoch": ep,
                "model": model.state_dict(),
                "opt": opt.state_dict(),
                "scaler": scaler.state_dict(),
                "best": best,
            },
            CKPT_PATH,
        )
        print("💾 Saved training checkpoint.")


# ===========================
# INFERENCE FUNCTION
# ===========================

def transcribe(wav_path: str) -> str:
    
    model.eval()
    mel = audio_to_mel(wav_path).unsqueeze(0).to(DEVICE)  # (1, T, 80)
    with torch.no_grad():
        with torch.cuda.amp.autocast(enabled=USE_AMP):
            logp = model(mel)[0].cpu()  # (T, C)
    return ctc_greedy(logp)
