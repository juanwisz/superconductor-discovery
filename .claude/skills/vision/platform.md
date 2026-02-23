# Platform Architecture

## Core concept

Centralized platform where everything runs on one server. Nobody downloads or installs anything. People contribute resources (compute credits, Claude tokens, expertise), not execution.

## Two contribution modes

### Web mode (zero setup)
See the candidate table, connect tokens, Claude works on the server. Lowers barrier to zero — any physicist worldwide can contribute.

### Local mode (power users)
Clone repo, work with Claude Code CLI locally, submit PRs. For heavy contributors who want to run their own DFTs or modify the pipeline.

## Two pipelines (same tools, different driver)

### Deterministic pipeline
Queued compute jobs — DFT runs, ML screening batches, phonon calculations. No LLM in the loop. Input goes in, CPU crunches, output comes out. Auto-validated (result is correct or corrupt). Like Folding@home: distribute compute tasks, collect results, verify checksums. These are direct commits with CI.

### Agentic pipeline
Same CPU tools (QE, M3GNet, BEE-NET), but Claude is orchestrating — deciding which candidates to run, interpreting results, proposing next steps, doing literature searches, writing analysis. Non-deterministic because the LLM makes judgment calls. Goes to staging area. Merge/review step filters, deduplicates, reconciles before merging to main table. Essentially a git workflow for science — agentic contributions are PRs that need review.

### The boundary
If a task is "run pw.x on this input file and return the output" — deterministic. If a task is "look at these 10 candidates, decide which 3 deserve DFT, set up the calculations, interpret the results" — agentic. Same tools, different trust model because an LLM is making decisions.

## Task assignment

API exposes `GET /next-task?user_id=X&type=agentic`. Highest-priority unassigned task. If someone wants to work on an already-assigned task, that's fine (their tokens) — but we inform them. For DFT, duplication = cross-validation.

## Merge step

After daily sessions, a process (human or agentic) reviews all agentic outputs, filters failed/irrelevant/malicious sessions, deduplicates, and does a clean merge. No hot-merging of agentic results.

## Layered rollout

1. **Layer 1:** Orchestrator + read-only frontend showing the candidate table (current work)
2. **Layer 2:** GitHub Issues as collaboration backend (scientists comment, Claude reads)
3. **Layer 3:** Task claiming + containerized DFT contributions
4. **Layer 4:** Distributed Claude token pooling (most experimental, most impactful)
