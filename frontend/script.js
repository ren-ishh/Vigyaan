/* ==========================================================
   Vigyaan AI — frontend behaviour
   ========================================================== */

/* The Python backend serves this frontend and its API from one origin. */
window.VIGYAAN_API_BASE = window.location.origin;

/* ---------- 1. ASK VIGYAAN SEARCH (backend hook) ---------- */

function wireAskForm() {
  const form = document.getElementById("ask-form");
  const input = document.getElementById("ask-input");
  const answerBox = document.getElementById("ask-answer");
  const answerQuestion = document.getElementById("ask-answer-question");
  const answerText = document.getElementById("ask-answer-text");
  const answerClose = document.getElementById("ask-answer-close");
  const imageInput = document.getElementById("ask-images");
  const fileSummary = document.getElementById("file-summary");
  const compatibilityStatus = document.getElementById("compatibility-status");
  const modalityControls = document.getElementById("modality-controls");
  const modalityA = document.getElementById("modality-a");
  const modalityB = document.getElementById("modality-b");
  const confidenceSection = document.getElementById("ask-confidence-section");
  const confidenceText = document.getElementById("ask-confidence-text");
  const evidenceSection = document.getElementById("ask-evidence-section");
  const evidenceImage = document.getElementById("ask-answer-evidence");
  const evidenceEmpty = document.getElementById("ask-evidence-empty");
  const traceWrap = document.getElementById("ask-answer-trace-wrap");
  const traceText = document.getElementById("ask-answer-trace");
  const reportDownload = document.getElementById("ask-report-download");
  if (!form || !input) return;

  let currentReport = null;

  function showAnswer(question, text) {
    if (!answerBox) return;
    answerQuestion.textContent = question;
    answerText.textContent = text;
    confidenceSection.hidden = true;
    evidenceSection.hidden = true;
    evidenceImage.hidden = true;
    evidenceImage.removeAttribute("src");
    evidenceEmpty.hidden = true;
    traceWrap.hidden = true;
    reportDownload.hidden = true;
    currentReport = null;
    answerBox.hidden = false;
  }

  function updateImageCompatibility() {
    const count = imageInput?.files.length || 0;
    const usedCount = Math.min(count, 2);
    const selectedModalities = [modalityA?.value || "Optical", modalityB?.value || "Optical"];

    if (fileSummary) {
      fileSummary.textContent = count === 0
        ? "Upload 1 image, or 2 for change/fusion"
        : `${usedCount} image${usedCount === 1 ? "" : "s"} selected${count > 2 ? " (first two will be used)" : ""}`;
    }
    if (modalityControls) modalityControls.hidden = count < 2;
    if (!compatibilityStatus) return;

    if (count === 0) {
      compatibilityStatus.textContent = "Select an image to see compatible analyses.";
    } else if (count === 1) {
      compatibilityStatus.textContent = `1 ${selectedModalities[0]} image selected — ready for VQA, Captioning, or Grounding.`;
    } else if (selectedModalities.slice(0, 2).includes("Optical")
      && selectedModalities.slice(0, 2).includes("SAR")) {
      compatibilityStatus.textContent = "2 images (Optical + SAR) — ready for Sensor Fusion.";
    } else {
      compatibilityStatus.textContent = "2 images selected — ready for Change Detection. Choose Optical + SAR for Sensor Fusion.";
    }

    if (count > 2) compatibilityStatus.textContent += " The first two selected will be used.";
  }

  if (imageInput) {
    imageInput.addEventListener("change", updateImageCompatibility);
  }
  [modalityA, modalityB].forEach((select) => {
    select?.addEventListener("change", updateImageCompatibility);
  });
  updateImageCompatibility();

  if (answerClose) {
    answerClose.addEventListener("click", () => {
      answerBox.hidden = true;
    });
  }

  if (reportDownload) {
    reportDownload.addEventListener("click", () => {
      if (!currentReport) return;
      const reportBlob = new Blob([JSON.stringify(currentReport, null, 2)], {
        type: "application/json",
      });
      const downloadUrl = URL.createObjectURL(reportBlob);
      const downloadLink = document.createElement("a");
      downloadLink.href = downloadUrl;
      downloadLink.download = "satquery_report.json";
      document.body.appendChild(downloadLink);
      downloadLink.click();
      downloadLink.remove();
      window.setTimeout(() => URL.revokeObjectURL(downloadUrl), 0);
    });
  }

  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    const query = input.value.trim();
    if (!query) return;

    showAnswer(query, "Analyzing image…");
    const submitButton = form.querySelector("button[type='submit']");
    submitButton.disabled = true;

    try {
      const body = new FormData();
      body.append("query", query);
      if (imageInput?.files[0]) body.append("image1", imageInput.files[0]);
      if (imageInput?.files[1]) body.append("image2", imageInput.files[1]);
      body.append("modality1", document.getElementById("modality-a")?.value || "Optical");
      body.append("modality2", document.getElementById("modality-b")?.value || "Optical");
      const res = await fetch(`${window.VIGYAAN_API_BASE}/api/ask`, { method: "POST", body });
      const data = await res.json();

      if (!res.ok) {
        showAnswer(query, data.error || "Something went wrong. Please try again.");
        return;
      }

      const answer = data.answer || "Analysis completed.";
      const confidenceDefinition = data.confidence_definition || "No confidence explanation was returned.";
      showAnswer(query, answer);
      confidenceText.textContent = data.confidence !== null && data.confidence !== undefined
        ? `${Number(data.confidence).toFixed(3)} — ${confidenceDefinition}`
        : `Not reported — ${confidenceDefinition}`;
      confidenceSection.hidden = false;

      evidenceSection.hidden = false;
      if (data.evidence_image) {
        evidenceImage.src = data.evidence_image;
        evidenceImage.hidden = false;
        evidenceEmpty.hidden = true;
      } else {
        evidenceImage.hidden = true;
        evidenceEmpty.textContent = "No visual evidence was returned for this analysis.";
        evidenceEmpty.hidden = false;
      }
      traceText.textContent = data.trace
        ? JSON.stringify(data.trace, null, 2)
        : "No execution trace was returned.";
      traceWrap.hidden = false;

      currentReport = {
        answer,
        confidence: data.confidence ?? null,
        confidence_definition: confidenceDefinition,
        execution_trace: data.trace ?? {},
      };
      reportDownload.hidden = false;
    } catch (err) {
      console.error("Ask Vigyaan request failed:", err);
      showAnswer(
        query,
        "Couldn't reach the backend. Is it running, and is VIGYAAN_API_BASE set correctly in script.js?"
      );
    } finally {
      submitButton.disabled = false;
    }

    input.value = "";
  });
}

/* ---------- 2. SIDEBAR NAV (client-side view switch placeholder) ---------- */

function wireNav() {
  document.querySelectorAll(".nav-link").forEach((link) => {
    link.addEventListener("click", (e) => {
      e.preventDefault();
      document.querySelectorAll(".nav-link").forEach((l) => l.classList.remove("active"));
      link.classList.add("active");
      // TODO(backend/router): swap <main> content based on link.dataset.view
      console.log("Navigate to view:", link.dataset.view);
    });
  });
}

/* ---------- 3. INIT ---------- */

document.addEventListener("DOMContentLoaded", () => {
  wireAskForm();
  wireNav();
});
