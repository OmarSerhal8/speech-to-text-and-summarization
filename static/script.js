// =============================
// : Recording / Upload → /process
// =============================
let mediaRecorder = null;
let recordedChunks = [];
let recordedBlob = null;
let timerInterval = null;
let startTime = null;

const recordBtn = document.getElementById("recordBtn");
const fileInput = document.getElementById("fileInput");
const processBtn = document.getElementById("processBtn");
const downloadBtn = document.getElementById("downloadBtn");
const transcriptBox = document.getElementById("transcriptBox"); // Transcript (our model)
const summaryBox = document.getElementById("summaryBox");       // Summary (our model)
const audioPlayer = document.getElementById("audioPlayer");
const timerEl = document.getElementById("timer");

const uploadWhisperTranscriptBox = document.getElementById("uploadWhisperTranscriptBox");
const uploadSummaryPretrainedBox = document.getElementById("uploadSummaryPretrainedBox");

// -------- Timer --------
function startTimer() {
  startTime = Date.now();
  timerInterval = setInterval(() => {
    const diff = Date.now() - startTime;
    const sec = Math.floor(diff / 1000);
    const h = String(Math.floor(sec / 3600)).padStart(2, "0");
    const m = String(Math.floor((sec % 3600) / 60)).padStart(2, "0");
    const s = String(sec % 60).padStart(2, "0");
    if (timerEl) {
      timerEl.textContent = `${h}:${m}:${s}`;
    }
  }, 500);
}

function stopTimer() {
  if (timerInterval) {
    clearInterval(timerInterval);
    timerInterval = null;
  }
}


if(recordBtn) {
  recordBtn.addEventListener("click", async () => {
    if (!mediaRecorder || mediaRecorder.state === "inactive") {
      try {
        const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
        recordedChunks = [];

        mediaRecorder = new MediaRecorder(stream, {
          mimeType: "audio/webm"
        });

        mediaRecorder.ondataavailable = (e) => {
          if (e.data.size > 0) recordedChunks.push(e.data);
        };

        mediaRecorder.onstop = () => {
          recordedBlob = new Blob(recordedChunks, { type: "audio/webm" });
          const url = URL.createObjectURL(recordedBlob);

          if (audioPlayer) {
            audioPlayer.src = url;
            audioPlayer.style.display = "block";
          }
        };

        mediaRecorder.start();
        recordBtn.textContent = "⏹️ Stop Recording";
        recordBtn.classList.add("recording");
        startTimer();

      } catch (err) {
        console.error(err);
        alert("Microphone permission denied or not available.");
      }

    } else if (mediaRecorder.state === "recording") {
      mediaRecorder.stop();
      mediaRecorder.stream.getTracks().forEach((t) => t.stop());
      recordBtn.textContent = "🎙️ Start Recording";
      recordBtn.classList.remove("recording");
      stopTimer();
    }
  });
}


// -------- Upload preview --------
if (fileInput) {
  fileInput.addEventListener("change", () => {
    if (fileInput.files[0]) {
      recordedBlob = null; 
      const file = fileInput.files[0];
      const url = URL.createObjectURL(file);
      if (audioPlayer) {
        audioPlayer.src = url;
        audioPlayer.style.display = "block";
      }
    }
  });
}

// -------- Send to backend (/process) --------
if (processBtn) {
  processBtn.addEventListener("click", async () => {
    const formData = new FormData();

    if (recordedBlob) {
      formData.append("audio", recordedBlob, "recorded.webm");
    } else if (fileInput && fileInput.files[0]) {
      formData.append("audio", fileInput.files[0]);
    } else {
      alert("Please record or upload an audio file first.");
      return;
    }

    processBtn.disabled = true;
    processBtn.textContent = "Processing...";

    if (transcriptBox) transcriptBox.textContent = "";
    if (summaryBox) summaryBox.textContent = "";
    if (uploadWhisperTranscriptBox) uploadWhisperTranscriptBox.textContent = "";
    if (uploadSummaryPretrainedBox) uploadSummaryPretrainedBox.textContent = "";
    if (downloadBtn) downloadBtn.style.display = "none";

    try {
      const res = await fetch("/process", {
        method: "POST",
        body: formData,
      });

      if (!res.ok) {
        let msg = "Error while processing audio.";
        try {
          const err = await res.json();
          if (err.error) msg = err.error;
        } catch {}
        alert(msg);
        return;
      }

      const data = await res.json();

      if (transcriptBox) {
        transcriptBox.textContent =
          data.transcript_ours || data.transcript || "";
      }

      if (uploadWhisperTranscriptBox) {
        uploadWhisperTranscriptBox.textContent = data.transcript_whisper || "";
      }

      if (summaryBox) {
        summaryBox.textContent =
          data.summary_ours || data.summary || "";
      }

      if (uploadSummaryPretrainedBox) {
        uploadSummaryPretrainedBox.textContent =
          data.summary_pretrained || "";
      }


      if (downloadBtn) {
        const summaryForDownload =
          data.summary_pretrained || data.summary_ours || data.summary || "";
        const blob = new Blob([summaryForDownload], { type: "text/plain" });
        const url = URL.createObjectURL(blob);
        downloadBtn.href = url;
        downloadBtn.download = "summary.txt";
        downloadBtn.style.display = "inline-flex";
      }
    } catch (err) {
      console.error(err);
      alert("Network error.");
    } finally {
      processBtn.disabled = false;
      processBtn.textContent = "Transcribe & Summarize (our model)";
    }
  });
}

// =============================
// جزء 2: LibriSpeech (random + our ASR + Whisper + 2 summaries)
// =============================

const randomBtn = document.getElementById("randomBtn");
const sampleName = document.getElementById("sampleName");
const datasetAudio = document.getElementById("datasetAudio");

const ourAsrBtn = document.getElementById("ourAsrBtn");
const whisperBtn = document.getElementById("whisperBtn");

// 
const summarizeOursBtn = document.getElementById("summarizeOursBtn");
const summarizePreBtn = document.getElementById("summarizePreBtn");

// 
const ourTranscriptBox = document.getElementById("ourTranscriptBox");
const whisperTranscriptBox = document.getElementById("whisperTranscriptBox");
const summaryBoxOurs = document.getElementById("summaryBoxOurs");
const summaryBoxPretrained = document.getElementById("summaryBoxPretrained");

// -------- --------
if (randomBtn) {
  randomBtn.addEventListener("click", async () => {
    if (sampleName) sampleName.textContent = "Loading sample...";
    if (ourTranscriptBox) ourTranscriptBox.textContent = "";
    if (whisperTranscriptBox) whisperTranscriptBox.textContent = "";
    if (summaryBoxOurs) summaryBoxOurs.textContent = "";
    if (summaryBoxPretrained) summaryBoxPretrained.textContent = "";

    try {
      const res = await fetch("/random_sample");
      const data = await res.json();
      if (data.error) {
        alert(data.error);
        if (sampleName) sampleName.textContent = "Error";
        return;
      }

      if (sampleName) sampleName.textContent = data.filename || "Sample selected";

      if (datasetAudio) {
        datasetAudio.src = "/current_audio";
        datasetAudio.style.display = "block";
        datasetAudio.load();
      }
    } catch (err) {
      console.error(err);
      if (sampleName) sampleName.textContent = "Error loading sample";
    }
  });
}

// -------- 2.2 ASR --------
if (ourAsrBtn) {
  ourAsrBtn.addEventListener("click", async () => {
    if (ourTranscriptBox) ourTranscriptBox.textContent = "Transcribing with your model...";
    try {
      const res = await fetch("/asr_ours");
      const data = await res.json();
      if (data.error) {
        alert(data.error);
        if (ourTranscriptBox) ourTranscriptBox.textContent = "";
        return;
      }
      if (ourTranscriptBox) ourTranscriptBox.textContent = data.transcript || "";
    } catch (err) {
      console.error(err);
      if (ourTranscriptBox) ourTranscriptBox.textContent = "Error while transcribing.";
    }
  });
}

// -------- 2.3 ASR  Whisper --------
if (whisperBtn) {
  whisperBtn.addEventListener("click", async () => {
    if (whisperTranscriptBox) whisperTranscriptBox.textContent = "Transcribing with Whisper...";
    try {
      const res = await fetch("/asr_whisper");
      const data = await res.json();
      if (data.error) {
        alert(data.error);
        if (whisperTranscriptBox) whisperTranscriptBox.textContent = "";
        return;
      }
      if (whisperTranscriptBox) whisperTranscriptBox.textContent = data.transcript || "";
    } catch (err) {
      console.error(err);
      if (whisperTranscriptBox) whisperTranscriptBox.textContent = "Error while transcribing.";
    }
  });
}


function getCurrentTranscript() {
  const t1 = ourTranscriptBox && ourTranscriptBox.textContent.trim();
  const t2 = whisperTranscriptBox && whisperTranscriptBox.textContent.trim();
  return t2 || t1 || "";
}


if (summarizeOursBtn) {
  summarizeOursBtn.addEventListener("click", async () => {
    const txt = getCurrentTranscript();
    if (!txt) {
      alert("No transcript to summarize yet. Transcribe with one model first.");
      return;
    }

    if (summaryBoxOurs) summaryBoxOurs.textContent = "Summarizing (our model)...";

    try {
      const res = await fetch("/summarize_ours", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: txt }),
      });
      const data = await res.json();
      if (data.error) {
        alert(data.error);
        if (summaryBoxOurs) summaryBoxOurs.textContent = "";
        return;
      }
      if (summaryBoxOurs) summaryBoxOurs.textContent = data.summary || "";
    } catch (err) {
      console.error(err);
      if (summaryBoxOurs) summaryBoxOurs.textContent = "Error while summarizing.";
    }
  });
}


if (summarizePreBtn) {
  summarizePreBtn.addEventListener("click", async () => {
    const txt = getCurrentTranscript();
    if (!txt) {
      alert("No transcript to summarize yet. Transcribe with one model first.");
      return;
    }

    if (summaryBoxPretrained) summaryBoxPretrained.textContent = "Summarizing (pre-trained)...";

    try {
      const res = await fetch("/summarize_pretrained", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: txt }),
      });
      const data = await res.json();
      if (data.error) {
        alert(data.error);
        if (summaryBoxPretrained) summaryBoxPretrained.textContent = "";
        return;
      }
      if (summaryBoxPretrained) summaryBoxPretrained.textContent = data.summary || "";
    } catch (err) {
      console.error(err);
      if (summaryBoxPretrained) summaryBoxPretrained.textContent = "Error while summarizing.";
    }
  });
}
