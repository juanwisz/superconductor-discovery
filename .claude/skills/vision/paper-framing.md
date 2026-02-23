# Paper Framing

## What the paper is actually about

The paper is NOT just about superconductors. It's about the platform.

**Title direction:** "Distributed human-AI collaborative platform for accelerated materials discovery"

Superconductors are the first case study that demonstrates the platform works.

## The contribution

- AI-guided adaptive discovery: the agent reasons about mechanisms, searches literature, and adapts strategy — not just automation
- Modular tool architecture: ML models and DFT as composable CLI tools that the agent orchestrates based on context
- Distributed collaboration model: web mode for accessibility, local mode for power users
- Public table with real candidates: demonstrates the platform produces real science

## What must be demonstrated

1. End-to-end results: at least 1 novel DFT-validated candidate as proof the platform produces real science
2. Web mode demonstrates accessibility (zero-setup participation)
3. Local mode demonstrates power (full pipeline control)
4. The candidate table is the living proof — not just a static paper result

## Distinction from GENIUS

GENIUS (Soleymanibrojeni et al., 2025) built infrastructure for automating QE input generation — tested on 295 known materials, 80% first-pass success. That's making DFT accessible.

This project uses LLM intelligence for actual discovery: finding novel superconductors that don't exist in any database. The LLM doesn't just set up calculations — it drives the entire scientific campaign.

## Distinction from static pipelines

A static pipeline runs the same sequence regardless of what it finds. This system adapts:
- If a family is saturated, the agent pivots to unexplored composition spaces
- If a model systematically fails (BEE-NET underestimates MgB2 by 3.6x), the agent accounts for bias
- If literature contradicts a prediction, the agent updates its strategy
- The same tools, used differently based on accumulated knowledge — that's the difference
