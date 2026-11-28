/* ==========================================================
   Vigyaan AI — frontend behaviour
   ========================================================== */

/* Base URL of your backend. In GitHub Codespaces the frontend and
   backend are served on different forwarded ports/URLs, so this
   can't just be "localhost" once you're not previewing locally —
   change it to your backend's forwarded URL, e.g.:
   "https://<your-codespace-name>-4000.app.github.dev"          */
window.VIGYAAN_API_BASE = "http://localhost:4000";

/* ---------- 1. ASK VIGYAAN SEARCH (backend hook) ---------- */

function wireAskForm() {
  const form = document.getElementById("ask-form");
  const input = document.getElementById("ask-input");
  const answerBox = document.getElementById("ask-answer");
  const answerQuestion = document.getElementById("ask-answer-question");
  const answerText = document.getElementById("ask-answer-text");
  const answerClose = document.getElementById("ask-answer-close");
  if (!form || !input) return;

  function showAnswer(question, text) {
    if (!answerBox) return;
    answerQuestion.textContent = question;
    answerText.textContent = text;
    answerBox.hidden = false;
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

    showAnswer(query, "Thinking…");

    try {
      const res = await fetch(`${window.VIGYAAN_API_BASE}/api/ask`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query }),
      });
      const data = await res.json();

      if (!res.ok) {
        showAnswer(query, data.error || "Something went wrong. Please try again.");
        return;
      }

      showAnswer(query, data.answer);
    } catch (err) {
      console.error("Ask Vigyaan request failed:", err);
      showAnswer(
        query,
        "Couldn't reach the backend. Is it running, and is VIGYAAN_API_BASE set correctly in script.js?"
      );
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