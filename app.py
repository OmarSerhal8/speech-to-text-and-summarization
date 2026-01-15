from flask import Flask, render_template, request, jsonify, send_file
from werkzeug.utils import secure_filename
import os
import random
import torchaudio
import torch


from pred import load_model_weights, transcribe_file as transcribe_ours

# Whisper + summarizer pre-trained
import whisper
from transformers import pipeline
import subprocess
from nltk.tokenize import sent_tokenize
import numpy as np
import joblib

model = joblib.load(r"C:\ASR_DATA\models\ml_sentence_summarizer.pkl")

# ======================
# CONFIG
# ======================

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

app.config["UPLOAD_FOLDER"] = os.path.join(BASE_DIR, "uploads")
os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)

LIBRI_ROOT = r"C:\ASR_DATA\LibriSpeech\LibriSpeech\train-clean-360"

# ======================
# HELPERS
# ======================

def load_audio_for_whisper(path, target_sr=16000):
    wav, sr = torchaudio.load(path)  # (channels, samples)
    if sr != target_sr:
        wav = torchaudio.functional.resample(wav, sr, target_sr)

    # mono
    if wav.shape[0] > 1:
        wav = wav.mean(dim=0, keepdim=True)

    wav = wav.squeeze(0)  # (samples,)
    return wav.numpy()

def convert_to_wav(input_path):
    if input_path.endswith(".wav"):
        return input_path

    wav_path = input_path.rsplit(".", 1)[0] + ".wav"

    try:
        subprocess.run([
            "ffmpeg", "-y",
            "-i", input_path,
            "-ar", "16000",
            "-ac", "1",
            wav_path
        ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        return wav_path
    except Exception as e:
        print("FFMPEG ERROR:", e)
        return input_path

# ======================
# LOAD MODELS)
# ======================

print("Loading your ASR model...")
load_model_weights()
print("✅ Your ASR model loaded.")

print("Loading Whisper model (base)...")
whisper_model = whisper.load_model("base")
print("✅ Whisper loaded.")

print("Loading summarization model (pre-trained DistilBART)...")
summarizer_pretrained = pipeline("summarization", model="sshleifer/distilbart-cnn-12-6")
print("✅ Pre-trained summarizer loaded.")

# ======================
# DATASET FILE LIST
# ======================

DATASET_FILES = []
for root, _, files in os.walk(LIBRI_ROOT):
    for f in files:
        if f.lower().endswith((".flac", ".wav")):
            DATASET_FILES.append(os.path.join(root, f))

if not DATASET_FILES:
    print("⚠️ WARNING: no audio files found in LIBRI_ROOT")

CURRENT_SAMPLE = None  

# ======================
# SUMMARIZERS
# ======================

import numpy as np
from nltk.tokenize import sent_tokenize

# make sure this is loaded once at the top of your file:
# import joblib, os
# SUMMARIZER_MODEL_PATH = os.path.join(BASE_DIR, "models", "ml_sentence_summarizer.pkl")
# summarizer_ours_ml = joblib.load(SUMMARIZER_MODEL_PATH)

def summarize_ours(text: str) -> str:
    text = text.strip()
    if not text:
        return ""

    sentences = sent_tokenize(text)
    if len(sentences) <= 3:
        return text

    # Predict probability that each sentence is important (class = 1)
    probs = model.predict_proba(sentences)[:, 1]

    # How many sentences to keep in the summary
    k = min(4, len(sentences))

    # Take top-k sentences by score
    top_idx = np.argsort(probs)[::-1][:k]

    # Sort back in original order
    top_idx = sorted(top_idx)
    selected = [sentences[i] for i in top_idx]

    return " ".join(selected)

def summarize_pretrained(text: str) -> str:
    text = text.strip()
    if not text:
        return ""

    if len(text) > 1500:
        text = text[:1500]

    out = summarizer_pretrained(
        text,
        max_length=120,
        min_length=40,
        do_sample=False,
    )
    return out[0]["summary_text"]

import subprocess

# ======================
# ROUTES
# ======================

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/process", methods=["POST"])
def process():
    if "audio" not in request.files:
        return jsonify({"error": "No audio file provided"}), 400

    file = request.files["audio"]
    if file.filename == "":
        return jsonify({"error": "Empty filename"}), 400

    filename = secure_filename(file.filename)
    save_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(save_path)

    # convert to wav
    save_path = convert_to_wav(save_path)

    transcript_ours = ""
    transcript_whisper = ""
    summary_ours = ""
    summary_pretrained = ""

    # 1) ASR ours
    try:
        transcript_ours = transcribe_ours(save_path)
    except Exception as e:
        print("ASR error (ours, upload):", e)

    # 2) ASR Whisper
    try:
        audio = load_audio_for_whisper(save_path, target_sr=16000)
        result = whisper_model.transcribe(
            audio,
            language="en",
            fp16=torch.cuda.is_available()
        )
        transcript_whisper = result["text"]
    except Exception as e:
        print("ASR error (whisper, upload):", e)

    # 🔥 base text for summarization = prefer Whisper
    base_text_for_summary = transcript_whisper or transcript_ours

    # 3) our summarizer (TF-IDF + ML) on Whisper text
    try:
        if base_text_for_summary:
            summary_ours = summarize_ours(base_text_for_summary)
    except Exception as e:
        print("Summarizer (ours, upload) error:", e)

    # 4) pre-trained summarizer on Whisper text
    try:
        if base_text_for_summary:
            summary_pretrained = summarize_pretrained(base_text_for_summary)
    except Exception as e:
        print("Summarizer (pretrained, upload) error:", e)

    if not transcript_ours and not transcript_whisper:
        return jsonify({"error": "Both ASR models failed."}), 500

    return jsonify({
        "transcript": transcript_ours,
        "summary": summary_ours,
        "transcript_ours": transcript_ours,
        "transcript_whisper": transcript_whisper,
        "summary_ours": summary_ours,
        "summary_pretrained": summary_pretrained,
    })

@app.route("/upload_asr_ours", methods=["POST"])
def upload_asr_ours():
    if "audio" not in request.files:
        return jsonify({"error": "No audio file provided"}), 400

    file = request.files["audio"]
    if file.filename == "":
        return jsonify({"error": "Empty filename"}), 400

    filename = secure_filename(file.filename)
    save_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(save_path)

    # 🔥 NEW
    save_path = convert_to_wav(save_path)

    try:
        transcript = transcribe_ours(save_path)
    except Exception as e:
        print("ASR error (upload ours):", e)
        return jsonify({"error": "ASR model failed."}), 500

    return jsonify({"transcript": transcript})

@app.route("/upload_asr_whisper", methods=["POST"])
def upload_asr_whisper():
    if "audio" not in request.files:
        return jsonify({"error": "No audio file provided"}), 400

    file = request.files["audio"]
    if file.filename == "":
        return jsonify({"error": "Empty filename"}), 400

    filename = secure_filename(file.filename)
    save_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(save_path)

    # 🔥 NEW
    save_path = convert_to_wav(save_path)

    try:
        audio = load_audio_for_whisper(save_path, target_sr=16000)
        result = whisper_model.transcribe(
            audio,
            language="en",
            fp16=torch.cuda.is_available()
        )
        text = result["text"]
    except Exception as e:
        print("Whisper error (upload):", e)
        return jsonify({"error": "Whisper failed."}), 500

    return jsonify({"transcript": text})

# ===== 2) Pick random audio from LibriSpeech =====
@app.route("/random_sample", methods=["GET"])
def random_sample():
    global CURRENT_SAMPLE
    if not DATASET_FILES:
        return jsonify({"error": "No dataset files found"}), 500

    CURRENT_SAMPLE = random.choice(DATASET_FILES)
    fname = os.path.basename(CURRENT_SAMPLE)
    print("Selected sample:", CURRENT_SAMPLE)

    return jsonify({"filename": fname})

# ===== 3) Serve current audio file (for <audio> tag) =====
@app.route("/current_audio", methods=["GET"])
def current_audio():
    if not CURRENT_SAMPLE:
        return "No sample selected", 404

    ext = os.path.splitext(CURRENT_SAMPLE)[1].lower()
    if ext == ".wav":
        mime = "audio/wav"
    else:
        mime = "audio/flac"  # LibriSpeech FLAC

    return send_file(CURRENT_SAMPLE, mimetype=mime)

# ===== 4) ASR with your model on CURRENT_SAMPLE =====
@app.route("/asr_ours", methods=["GET"])
def asr_ours():
    if not CURRENT_SAMPLE:
        return jsonify({"error": "No sample selected"}), 400

    try:
        text = transcribe_ours(CURRENT_SAMPLE)
    except Exception as e:
        print("ASR error (ours):", e)
        return jsonify({"error": "ASR model failed."}), 500

    return jsonify({"transcript": text})

@app.route("/asr_whisper", methods=["GET"])
def asr_whisper():
    if not CURRENT_SAMPLE:
        return jsonify({"error": "No sample selected"}), 400

    try:
        audio = load_audio_for_whisper(CURRENT_SAMPLE, target_sr=16000)

        result = whisper_model.transcribe(
            audio,
            language="en",
            fp16=torch.cuda.is_available()
        )
        text = result["text"]
    except Exception as e:
        print("Whisper error:", e)
        return jsonify({"error": "Whisper failed."}), 500

    return jsonify({"transcript": text})

# ===== 6) Summarize with OUR model (baseline) =====
@app.route("/summarize_ours", methods=["POST"])
def summarize_ours_route():
    data = request.get_json(force=True)  # JSON: {"text": "..."}
    text = data.get("text", "")
    if not text.strip():
        return jsonify({"error": "No text to summarize"}), 400

    try:
        summary = summarize_ours(text)
    except Exception as e:
        print("Summarizer (ours) error:", e)
        return jsonify({"error": "Summarizer (ours) failed."}), 500

    return jsonify({"summary": summary})

# ===== 7) Summarize with PRE-TRAINED model =====
@app.route("/summarize_pretrained", methods=["POST"])
def summarize_pretrained_route():
    data = request.get_json(force=True)
    text = data.get("text", "")
    if not text.strip():
        return jsonify({"error": "No text to summarize"}), 400

    try:
        summary = summarize_pretrained(text)
    except Exception as e:
        print("Summarizer (pre-trained) error:", e)
        return jsonify({"error": "Summarizer (pre-trained) failed."}), 500

    return jsonify({"summary": summary})

@app.route("/summarize", methods=["POST"])
def summarize_route():
    return summarize_ours_route()

if __name__ == "__main__":
    app.run(debug=True)
