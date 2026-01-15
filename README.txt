Meeting Transcript & Summarization Assistant
===========================================

NLP course – Fall 2025
Instructor: Dr. Nabil Abdoun

1. Project overview
-------------------

This project implements an end-to-end system that:

1. Takes a speech recording (meeting / lecture / any English audio).
2. Transcribes it with **two ASR systems**:
   - Our own CTC-based neural ASR model (CNN + Bi-GRU).
   - OpenAI Whisper (base) as a strong baseline.
3. Summarizes the resulting transcript with **two summarization modules**:
   - A pre-trained abstractive model (DistilBART).
   - Our own classical ML extractive summarizer (TF-IDF + Logistic Regression).
4. Exposes everything through a **web application** (Flask + HTML/CSS/JS)
   where the user can record or upload audio, see both transcripts, and compare summaries.

The goal is to show the complete NLP pipeline:
audio → features → ASR models → text → summarizers → UI.


2. Folder structure
-------------------

At the project root (e.g. `ASR_DATA/`) we use the following structure:

- `app.py`                    – Flask web application (end-to-end demo).
- `pred.py`                   – ASR inference helper (loads our CTC model and transcribes a file).
- `asr_checkpoint.pt`         – training checkpoint for our ASR model (model + optimizer state).
- `best_asr_model.pt`         – best ASR model weights (used by `pred.py` / `app.py`).
- `models/`
    `ml_sentence_summarizer.pkl` – trained TF-IDF + Logistic Regression sentence classifier.
- `dataset/`
    `data.csv`                – news summarization dataset (BBC News Summary: text + headline).
- `static/`
    `script.js`               – frontend JavaScript (record, upload, call backend REST APIs).
    `style.css`               – styling for the web app.
- `templates/`
    `index.html`              – main UI for the web application.
- (optional) `ABSTRACTIVE_SUMMARIZATION/` – extra code for an LSTM-based abstractive summarizer.
  Not required for the final demo, kept only as additional work.


3. Dependencies
---------------

Tested with **Python 3.10+**.

Main Python packages:

- torch, torchaudio, torchvision
- numpy, pandas, tqdm
- Flask, Werkzeug
- openai-whisper
- transformers, datasets, evaluate
- scikit-learn, joblib
- nltk
- rouge-score (or `evaluate`'s ROUGE implementation)

System dependency:

- `ffmpeg` available on the system PATH (used to convert uploaded webm files to 16 kHz mono WAV).

You can install everything in a virtual environment, e.g.:

```bash
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install flask openai-whisper transformers datasets evaluate scikit-learn joblib nltk pandas tqdm rouge-score





We use **LibriSpeech train-clean-360** for training and a small held-out subset for evaluation
and for the “dataset demo” in the web app.

Steps:

1. Download LibriSpeech `train-clean-360` from the official site.
2. Extract it and update the `LIBRI_DIR` constant in the training script
   (e.g. `train_asr.py`) to point to the correct folder, for example:

   ```python
   LIBRI_DIR = r"C:\ASR_DATA\LibriSpeech\LibriSpeech\train-clean-360"
   ```

4.2 News summarization dataset
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For summarization we use the **BBC News Summary** dataset (Kaggle),
containing news articles in 5 categories (business, entertainment, politics, sport, tech),
each with a short headline.

We provide a pre-processed CSV:

- `dataset/data.csv` with columns:
  - `text`     – full article text
  - `headline` – short human-written summary

If you want to rebuild the CSV from the raw folders, use the helper script
(e.g. `build_csv.py`) which reads from `News_Articles/` and writes to `dataset/`.


5. Training (optional)
----------------------

The project already includes trained models (`best_asr_model.pt` and
`models/ml_sentence_summarizer.pkl`), so **training is optional**.
If you want to reproduce the training process:

5.1 Train the ASR model
~~~~~~~~~~~~~~~~~~~~~~~

Script: for example `train_asr.py` (the file that contains the long PyTorch training loop).

This script:

- Walks over LibriSpeech `train-clean-360`,
- Builds 80-dim log-Mel spectrograms,
- Trains a CNN + 4-layer Bi-GRU with CTC loss,
- Periodically evaluates on a validation subset,
- Saves:
  - `asr_checkpoint.pt` – full state (model + optimizer + epoch),
  - `best_asr_model.pt` – best model weights based on validation loss.

Command:

```bash
python train_asr.py
```

Expected training time: tens of hours on a single GPU.
You can adjust batch size, number of epochs, or `STEPS_PER_EPOCH` in the config.

5.2 Train the ML extractive summarizer
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Script: for example `train_ml_summarizer.py` (code using TF-IDF + Logistic Regression).

This script:

- Loads `dataset/data.csv`.
- For each article + headline:
  - splits the article into sentences (`nltk.sent_tokenize`),
  - computes simple word overlap between each sentence and the headline,
  - labels sentences with high overlap as **1 (important)** and others as **0**.
- Trains a pipeline:

  ```python
  Pipeline([
      ("tfidf", TfidfVectorizer(max_features=8000, ngram_range=(1, 2))),
      ("clf",   LogisticRegression(max_iter=400))
  ])
  ```

- Saves the trained pipeline to `models/ml_sentence_summarizer.pkl`.

Command:

```bash
python train_ml_summarizer.py
```


6. Running ASR inference from the command line
----------------------------------------------

`pred.py` loads the best ASR model and transcribes a single audio file.

Usage:

```bash
python pred.py path/to/audio.wav
```

The script:

- Loads the model weights (`asr_checkpoint.pt` or `best_asr_model.pt`),
- Builds the Mel spectrogram,
- Runs the CNN + Bi-GRU + CTC decoder (greedy),
- Prints the transcript to the console.


7. Running the web application (demo)
-------------------------------------

1. Make sure:

   - `best_asr_model.pt` (or `asr_checkpoint.pt`) is present in the project root.
   - `models/ml_sentence_summarizer.pkl` exists.
   - `dataset/data.csv` exists.
   - All Python dependencies and `ffmpeg` are installed.

2. Start the Flask app:

   ```bash
   python app.py
   ```

3. Open a browser and go to:

   - `http://127.0.0.1:5000/`

4. In the UI you can:

   - **Record** audio directly from the browser or **upload** a file.
   - Click **“Transcribe & Summarize (our model)”** to:
     - run our ASR model,
     - run Whisper on the same audio,
     - summarize the transcript with:
       - our ML extractive summarizer, and
       - the pre-trained DistilBART model.
   - View all four outputs:
     - Transcript (our model)
     - Transcript (Whisper)
     - Summary (our model)
     - Summary (pre-trained)
   - Use the **dataset demo section**:
     - sample a random LibriSpeech utterance,
     - listen to the audio,
     - compare our ASR vs Whisper,
     - generate summaries.


8. Evaluation scripts
---------------------

8.1 ASR evaluation (CER / WER)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

We provide a small evaluation script (e.g. `eval_asr.py`) that:

- Loads a CSV file containing reference and hypothesis pairs:

  ```csv
  example_id,ref,hyp,cer,wer
  ...
  ```

- Computes Character Error Rate (CER) and Word Error Rate (WER)
  over the whole test subset.
- Produces an aggregated table (e.g. `results_asr.csv`) used in the slides.

Typical result on our LibriSpeech subset:

- CER ≈ 5 %
- WER ≈ 18 %

8.2 Summarization evaluation (ROUGE)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The script (e.g. `eval_summarizers.py`) runs both summarizers on a sample of
50 news articles from `dataset/data.csv` and computes ROUGE F1 scores
against the gold headlines:

- Our ML summarizer (TF-IDF + Logistic Regression):

  - ROUGE-1 F1 ≈ 0.29
  - ROUGE-2 F1 ≈ 0.10
  - ROUGE-L F1 ≈ 0.19

- Pre-trained DistilBART summarizer:

  - ROUGE-1 F1 ≈ 0.38
  - ROUGE-2 F1 ≈ 0.16
  - ROUGE-L F1 ≈ 0.26

These results are also included in the comparison table in the presentation.


9. Known limitations
--------------------

- Training the ASR model from scratch is computationally expensive
  (tens of hours on a single GPU).
- The ML extractive summarizer uses a very simple word-overlap heuristic
  to generate labels; it is mainly intended as a **baseline** to compare with
  the pre-trained abstractive model.
- For simplicity, the web application currently targets **English only**
  and has been tested mostly on LibriSpeech-style audio and short meeting clips.


10. How to reproduce the demo quickly
-------------------------------------

If you want to run only the final demo (recommended):

1. Install dependencies (Section 3).
2. Make sure the following files exist:

   - `best_asr_model.pt`
   - `models/ml_sentence_summarizer.pkl`
   - `dataset/data.csv`

3. Start the Flask app:

   ```bash
   python app.py
   ```

4. Open the browser at `http://127.0.0.1:5000/`
   and try recording or uploading an audio file.

This should reproduce the same behaviour we show in the presentation.
```
