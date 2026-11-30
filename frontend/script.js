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
  const modalityControls = document.getElementById("modality-controls");
  const evidenceImage = document.getElementById("ask-answer-evidence");
  const traceWrap = document.getElementById("ask-answer-trace-wrap");
  const traceText = document.getElementById("ask-answer-trace");
  if (!form || !input) return;

  function showAnswer(question, text) {
    if (!answerBox) return;
    answerQuestion.textContent = question;
    answerText.textContent = text;
    evidenceImage.hidden = true;
    evidenceImage.removeAttribute("src");
    traceWrap.hidden = true;
    answerBox.hidden = false;
  }

  if (imageInput) {
    imageInput.addEventListener("change", () => {
      const count = imageInput.files.length;
      fileSummary.textContent = count === 0
        ? "Upload 1 image, or 2 for change/fusion"
        : `${Math.min(count, 2)} image${count === 1 ? "" : "s"} selected${count > 2 ? " (first two will be used)" : ""}`;
      modalityControls.hidden = count < 2;
    });
  }

  if (answerClose) {
    answerClose.addEventListener("click", () => {
      answerBox.hidden = true;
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
      if (imageInput?.files[0]) body.append("image_a", imageInput.files[0]);
      if (imageInput?.files[1]) body.append("image_b", imageInput.files[1]);
      body.append("modality_a", document.getElementById("modality-a")?.value || "Optical");
      body.append("modality_b", document.getElementById("modality-b")?.value || "Optical");
      const res = await fetch(`${window.VIGYAAN_API_BASE}/api/ask`, { method: "POST", body });
      const data = await res.json();

      if (!res.ok) {
        showAnswer(query, data.error || "Something went wrong. Please try again.");
        return;
      }

      let answer = data.answer || "Analysis completed.";
      if (data.confidence !== null && data.confidence !== undefined) {
        answer += `\n\nScore: ${Number(data.confidence).toFixed(3)}. ${data.confidence_definition || ""}`;
      }
      showAnswer(query, answer);
      if (data.evidence_image) {
        evidenceImage.src = data.evidence_image;
        evidenceImage.hidden = false;
      }
      if (data.trace) {
        traceText.textContent = JSON.stringify(data.trace, null, 2);
        traceWrap.hidden = false;
      }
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
