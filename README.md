# SatQuery AI

SatQuery is an interactive assistant for satellite imagery. A query router chooses a specialist for visual question answering, image captioning, zero-shot grounding, bi-temporal change analysis, or optical–SAR fusion. Results should include visual evidence, honest confidence definitions, and an execution trace.

## Current implementation

- Original HTML/CSS/JS frontend is served by the Python API; the layout and styling are retained.
- Semantic query router with keyword fallback, upload validation for GeoTIFF/PNG/JPEG, and modality checks.
- Wired BLIP VQA/captioning, CLIP patch grounding, and CLIP feature-difference change analysis. Model-backed analysis needs the optional AI dependencies and checkpoint downloads.
- Analysis responses include evidence, score definitions, and execution trace. Optical–SAR fusion still needs a trained BigEarthNet checkpoint.

## Run locally

Python 3.10 or newer is recommended. Create and activate a virtual environment, then install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn backend.main:app --reload --port 4000
```

Open `http://localhost:4000`. This serves the existing frontend and its API. The lightweight install can validate uploads and route queries, but model analysis needs the optional stack:

```bash
pip install -r requirements-ai.txt
uvicorn backend.main:app --reload --port 4000
```

The first model-backed request downloads checkpoints from Hugging Face and needs network access. GPU support is optional for basic inference and is most useful for adaptation.

## Execution plan

The attached seven-day manual is the implementation roadmap, not a record of completed work. Current progress is the foundation, initial single-image tools, a first change-analysis path, routing, and UI integration. Continue in this order:

1. **Fusion and adaptation** — implement and train the optical–SAR classifier on a curated BigEarthNet subset, then preserve checkpoints and evaluation evidence.
2. **Tool refinement** — align change handling and descriptions with registered imagery; improve unsupported-query abstention and modality-aware preprocessing.
3. **Evaluation** — held-out RSVQA-LR, VRSBench, and CDVQA measurements with reproducible manifests and no fabricated results.
4. **Demo delivery** — sample inputs, architecture diagram, limitations, and demo runbook.

Model checkpoints download from Hugging Face on first use and can be large. Inference, training, and benchmark execution have not been run in this workspace. Do not report accuracy, training, or benchmark results until the corresponding runs have completed and their artifacts are recorded.

## Team workflow

See [docs/TEAM_WORKFLOW.md](docs/TEAM_WORKFLOW.md) for the three-person ownership split, accelerated milestone gates, GitHub fork/collaboration steps, and a first-session checklist.

## Repository map

- `backend/main.py` — API and static frontend server
- `agent/` — routing, input validation, and trace construction
- `preprocessing/`, `models/`, `evaluation/`, `scripts/`, `docs/` — specialist and reproducibility modules; `models/`, `evaluation/`, and `scripts/` are placeholders for the planned work below
- `frontend/` — existing Vigyaan HTML/CSS/JS interface, now connected to the API

The runtime stack is Python/FastAPI only; the old empty Node scaffold was removed.
