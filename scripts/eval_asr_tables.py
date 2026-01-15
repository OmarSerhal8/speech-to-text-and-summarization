import os
import random
from pathlib import Path
from pred import load_model_weights, transcribe_file

# ========================
# CONFIG
# ========================


LIBRI_DIR = r"C:\ASR_DATA\LibriSpeech\LibriSpeech\train-clean-360"

N_TEST = 50


RANDOM_SEED = 42


# ========================
# HELPERS: text cleaning
# ========================

def clean_text(t: str) -> str:
  
    import string
    allowed = set(string.ascii_lowercase + " '")
    t = t.lower()
    t = "".join(c if c in allowed else " " for c in t)
    return " ".join(t.split())


def load_librispeech_text_pairs(base_dir, max_pairs=None):
   
    pairs = []
    base_dir = Path(base_dir)

    for root, dirs, files in os.walk(base_dir):
        txt_files = [f for f in files if f.endswith(".txt")]
        if not txt_files:
            continue

        transcript_path = os.path.join(root, txt_files[0])
        with open(transcript_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    fid, text = line.split(" ", 1)
                except ValueError:
                    continue

                flac = os.path.join(root, fid + ".flac")
                if not os.path.exists(flac):
                    continue

                ref = clean_text(text)
                if not ref:
                    continue

                pairs.append((flac, ref))

                if max_pairs is not None and len(pairs) >= max_pairs:
                    return pairs

    return pairs


# ========================
# EDIT DISTANCE + CER/WER
# ========================

def levenshtein(seq1, seq2):
    """
    Levenshtein distance عام:
    بيشتغل مع strings أو lists.
    """
    n, m = len(seq1), len(seq2)
    if n == 0:
        return m
    if m == 0:
        return n

    prev = list(range(m + 1))
    cur = [0] * (m + 1)

    for i in range(1, n + 1):
        cur[0] = i
        c1 = seq1[i - 1]
        for j in range(1, m + 1):
            c2 = seq2[j - 1]
            cost = 0 if c1 == c2 else 1
            cur[j] = min(
                prev[j] + 1,        # deletion
                cur[j - 1] + 1,     # insertion
                prev[j - 1] + cost  # substitution
            )
        prev, cur = cur, prev

    return prev[m]


def compute_cer(ref: str, hyp: str) -> float:
    """
    CER = edit distance / عدد أحرف الـ reference
    (منشيل الspaces للـ CER)
    """
    ref_chars = ref.replace(" ", "")
    hyp_chars = hyp.replace(" ", "")
    if len(ref_chars) == 0:
        return 0.0
    dist = levenshtein(ref_chars, hyp_chars)
    return dist / len(ref_chars)


def compute_wer(ref: str, hyp: str) -> float:
 
    ref_words = ref.split()
    hyp_words = hyp.split()
    if len(ref_words) == 0:
        return 0.0
    dist = levenshtein(ref_words, hyp_words)
    return dist / len(ref_words)


# ========================
# TABLES (Markdown + CSV)
# ========================

def make_examples_markdown_table(rows, avg_cer, avg_wer, out_path="asr_examples_table.md"):
    lines = []
    lines.append("| Example ID | REF | HYP | CER (%) | WER (%) |")
    lines.append("|-----------:|-----|-----|---------|---------|")

    for r in rows:
        ref = r["ref"].replace("|", "\\|")
        hyp = r["hyp"].replace("|", "\\|")
        lines.append(
            f"| {r['id']} | {ref} | {hyp} | {r['cer']*100:.2f} | {r['wer']*100:.2f} |"
        )

    lines.append(
        f"| **Avg** | – | – | **{avg_cer*100:.2f}** | **{avg_wer*100:.2f}** |"
    )

    md = "\n".join(lines)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(md)
    print(f"\nSaved example-level table → {out_path}\n")
    print(md)


def make_global_markdown_table(avg_cer, avg_wer, n_examples, out_path="asr_global_table.md"):
    lines = []
    lines.append("| Model             | Test set size (# utt.) | CER (%) | WER (%) |")
    lines.append("|-------------------|------------------------|---------|---------|")
    lines.append(
        f"| Our ASR (GRU+CTC) | {n_examples}                    | {avg_cer*100:.2f} | {avg_wer*100:.2f} |"
    )
    md = "\n".join(lines)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(md)
    print(f"\nSaved global table → {out_path}\n")
    print(md)


def main():
    print("\n🔹 Loading LibriSpeech pairs...")
    all_pairs = load_librispeech_text_pairs(LIBRI_DIR, max_pairs=None)
    print(f"Total pairs found: {len(all_pairs)}")

    if len(all_pairs) == 0:
        print("❌ No pairs found. Check LIBRI_DIR.")
        return

    random.seed(RANDOM_SEED)
    sampled = random.sample(all_pairs, min(N_TEST, len(all_pairs)))
    print(f"Evaluating on {len(sampled)} utterances.\n")

    print("🔹 Loading ASR model weights...")
    load_model_weights()
    print("✅ Model loaded.\n")

    rows = []
    total_cer = 0.0
    total_wer = 0.0

    for idx, (audio_path, ref) in enumerate(sampled, start=1):
        print(f"[{idx}/{len(sampled)}] {audio_path}")
        hyp = transcribe_file(audio_path)
        hyp = clean_text(hyp)

        cer = compute_cer(ref, hyp)
        wer = compute_wer(ref, hyp)

        total_cer += cer
        total_wer += wer

        rows.append({
            "id": idx,
            "ref": ref,
            "hyp": hyp,
            "cer": cer,
            "wer": wer,
        })

    avg_cer = total_cer / len(rows)
    avg_wer = total_wer / len(rows)

    print("\n==================== RESULTS ====================")
    print(f"Average CER: {avg_cer*100:.2f}%")
    print(f"Average WER: {avg_wer*100:.2f}%")
    print("=================================================\n")

    make_examples_markdown_table(rows, avg_cer, avg_wer, out_path="asr_examples_table.md")
    make_global_markdown_table(avg_cer, avg_wer, len(rows), out_path="asr_global_table.md")

    import csv
    csv_path = "asr_eval_results.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["example_id", "ref", "hyp", "cer", "wer"])
        for r in rows:
            writer.writerow([r["id"], r["ref"], r["hyp"], r["cer"], r["wer"]])

    print(f"Saved raw results → {csv_path}")


if __name__ == "__main__":
    main()
