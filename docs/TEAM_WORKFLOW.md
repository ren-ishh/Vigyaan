# Team plan: fastest route to a complete, credible demo

## Who owns what

Keep each person responsible for a small set of files. Agree on interfaces before parallel coding so work can merge without waiting or overwriting each other.

### You — project lead and integration (largest cross-cutting responsibility)

- Own product scope, architecture decisions, `backend/main.py`, `frontend/script.js`, `agent/router.py`, `agent/validation.py`, `agent/trace_logger.py`, and the shared model-loading interface in `agent/tools/model_cache.py`.
- Keep the UI usable from image upload through answer, evidence, score explanation, trace, and report download.
- Integrate the specialist tools and resolve interface mismatches; own the merge queue and final demo.
- Maintain the acceptance checklist and make sure every project claim has evidence.

### Teammate 2 — single-image specialists

- Own `agent/tools/single_image.py` and the VQA, captioning, and grounding behavior.
- Implement BLIP VQA and captioning, CLIP patch grounding, and image overlays. Coordinate any requested changes to the shared model loader with the lead.
- Save sample inputs and record model/checkpoint requirements. Do not claim accuracy without an evaluation run.

### Teammate 3 — paired imagery, data, and evaluation

- Own new files under `agent/tools/paired_image.py`, `models/`, `preprocessing/`, `scripts/`, and `evaluation/` (coordinate changes to existing files first).
- Implement paired-image change analysis and the optical–SAR fusion model/training path using a small, documented BigEarthNet subset.
- Record data provenance, split manifests, metrics, training configuration, and checkpoint location. Do not put datasets or model weights in Git.

## Accelerated workflow and gates

This is milestone-based, not a seven-day schedule. Start independent work in parallel and move on as soon as each gate passes.

### Fast-track timeline

These are effort estimates, not calendar-day promises. They assume the team can access the required data and a GPU; dataset downloads, Hugging Face access, or GPU queues can extend the fusion/evaluation work.

| Target | Focused effort | Exit condition |
| --- | ---: | --- |
| Kickoff | 45–60 min | All three can run the app; file ownership and tool contract agreed |
| Parallel build | 2–4 hrs, concurrently | Single-image specialists and paired-image pipeline each run on sample data; lead integrates continuously |
| End-to-end demo | 2–4 hrs | Four existing analysis paths run in the UI; fusion has a real trained checkpoint or is clearly marked as blocked |
| Evidence and polish | 2–4 hrs plus training runtime | Held-out results, limitations, report export, clean setup, and demo script are recorded |

The team can present a useful prototype before fusion training finishes, but should call it incomplete until the fusion checkpoint and evaluation evidence exist.

1. **Shared setup (all three):** each person installs the lightweight app, launches it, and can upload a sample image. Lead creates the task branches and agrees on the specialist result contract: `answer`, `evidence_image`, `confidence`, and `confidence_definition`.
2. **Parallel build:** Teammate 2 builds single-image tools; Teammate 3 builds paired-image tools/data pipeline; you finish routing, validation, and app integration. Use small PRs and keep interfaces stable.
3. **First end-to-end demo:** wire VQA, captioning, grounding, change, and fusion routes into the UI. Missing data/checkpoints must produce a clear setup message, never a fabricated result.
4. **Evidence gate:** exercise every capability on held-out examples; save exact commands, dataset split manifests, model IDs, and actual results. Mark unavailable capabilities as incomplete until this gate passes.
5. **Release gate:** clean-machine setup works, all five demo paths run, exports and trace are readable, limitations are documented, and the team rehearses once. Then tag or prepare the submission.

## First working session (about 45–60 minutes)

1. Lead confirms everyone can access the code and assigns the three owners above.
2. Everyone runs the quickstart in the project README and reports the first error with its full message.
3. Lead creates the shared task board from the five gates and assigns one owner per task.
4. Teammates agree on function inputs/outputs before coding in parallel. Use separate files where possible.
5. Each person opens a small pull request; lead integrates after reviewing the diff and running the relevant checks.

If none of the three people has started coding yet, first create a fork if you lack upstream write access, invite the other teammates to collaborate on that fork, and ask everyone to clone it. Pick one integration branch (for example `team-integration`); teammates branch from it, push only their feature branches, and open pull requests back into it. Do not have everyone edit or push to the same branch.

## GitHub ownership and safe collaboration

The configured `origin` points to `shanil9074/Vigyaan`, which belongs to someone else. A local branch is already created: `codex/satquery-team-foundation`. The changes in this working tree remain uncommitted on that branch.

- If the repository owner adds you as a collaborator, keep their repository as `upstream`, create your feature branch from the agreed base branch, and push only your branch. Do not push directly to their default branch.
- If you are not a collaborator, create a fork under your GitHub account. Then point `origin` at your fork and add the owner's repository as `upstream`:

```bash
# First save the current local work on this feature branch.
git add README.md .gitignore backend/main.py frontend agent preprocessing requirements.txt requirements-ai.txt docs/TEAM_WORKFLOW.md
git commit -m "Add SatQuery team foundation and workflow"

# After creating your fork in GitHub, connect it as origin.
git remote rename origin upstream
git remote add origin https://github.com/<YOUR_GITHUB_NAME>/Vigyaan.git
git push -u origin codex/satquery-team-foundation
```

- Teammates should work from your fork (or their own forks) and open pull requests into the team integration branch. Merge only reviewed changes.
- Never commit `.env`, access tokens, downloaded datasets, private benchmark data, or model weights.

This environment could not reach GitHub over the network, so the local branch was created but not pushed and a remote fork was not created. The current worktree is uncommitted; the commands above save it on the branch before pushing. Ask the owner for collaborator access or create the fork in GitHub before sharing the branch. Because the network was unavailable, confirm the owner's current default branch before opening a pull request.

## Vibe-coding loop

For each task, give the coding agent one outcome, file ownership, constraints, and acceptance criteria. Ask it to inspect the relevant files first, implement only that task, summarize the diff, and run the named check. Review the diff yourself; keep changes small enough to revert. Do not paste credentials into prompts or commit model/data artifacts.

Suggested task prompt:

> Implement [one capability] in [owned files]. Match the shared tool contract. Validate input shapes and errors, return actual evidence and an honest score definition, and do not invent benchmark results. Avoid edits to files owned by other teammates. Run [specific check] and report changed files, command output, and anything blocked.

## What still needs resources outside this code workspace

- BigEarthNet and benchmark data must be downloaded under their licenses and stored outside Git.
- BigEarthNet adaptation needs a GPU runtime (Kaggle/Colab is suitable) and a saved training run/checkpoint.
- Model checkpoints are downloaded from Hugging Face at first inference and may require a working network connection.
- Results on RSVQA-LR, VRSBench, CDVQA, or hidden ISRO data cannot be claimed until the team has valid access and has run the evaluation.
