---
created: '2025-10-01'
date: '2025-10-01'
description: causal roles, realizers, and actualized work beyond transcript matching
id: functionalism
modified: 2026-12-09 16:55:00 GMT-05:00
seealso:
  - '[[thoughts/chinese room|chinese room]]'
  - '[[thoughts/representations|representations]]'
  - '[[thoughts/emergent behaviour|emergent behaviour]]'
  - '[[thoughts/dualism|dualism]]'
  - '[[thoughts/physicalism|physicalism]]'
  - '[[thoughts/phenomenal consciousness|phenomenal consciousness]]'
  - '[[thoughts/access consciousness|access consciousness]]'
  - '[[thoughts/panpsychism|panpsychism]]'
socials:
  sep: https://plato.stanford.edu/entries/functionalism/
  wikipedia: https://en.wikipedia.org/wiki/Functionalism_(philosophy_of_mind)
tags:
  - philosophy
  - pattern
title: functionalism
---

functionalism individuates a mental state by its causal role inside a system of inputs $I$, internal states $S$, outputs $O$, and state-transition operator $T$ [@levin2024functionalism]:

$$
T : I \times S \to S \times O.
$$

behavioral transcript matching observes only $(I, O)$ pairs, leaving internal state factorization $S$ and the transition mechanism $T$ underdetermined.

> [!summary]
>
> a mental state is individuated by its transition structure $T : I \times S \to S \times O$ under physical intervention on $S$.

## realizer grain and actualized work

Hilary Putnam argued that pain and belief transfer across substrates whenever distinct physics implements the same causal organization [@putnam1967psychological]. multiple realization holds only after fixing the physical grain of $T$: neural signaling couples transition timing directly to metabolic energy budgets (~20 W in human cortex) and molecular kinetics, excluding substrates that cannot match those temporal dynamics [@thagard2021energyrequirements].

Tim Maudlin's _Olympia_ machine shows where purely counterfactual functionalism breaks [@maudlin1989computation]. _Olympia_ replays one active Turing trace along rigid water troughs, surrounded by dormant backup machines behind photocells that never trip on the actual run. the setup satisfies every counterfactual branch on paper and performs near-zero online routing work. a viable functionalism requires **actualized physical-causal work** and interventional invariance [@geiger2025causalabstraction]: surgical edits to internal subspaces $S$ must compose under the same algebra as the high-level role, and any role whose transitions depend on error-driven plasticity requires $T$ itself to update online.

## machine minds

[[thoughts/LLMs|LLM]] serving turns these functionalist edge cases into concrete ablations on $S$ and $T_\theta$. during an uncached forward pass, $T_\theta$ maps discrete token inputs $I$ into high-dimensional residual and KV states $S$ that linearly track factored belief geometry and causal abstractions across languages before projecting back to $O$ [@shai2025transformersrepresentbeliefstate; @geiger2025causalabstraction].

under a 100% prefix-cached KV hit in `vLLM`, the engine skips $T_\theta$ across the prefix and reads precomputed $S$ blocks straight from HBM, approaching Maudlin's _Olympia_ replay. across requests, standard serving locks $T_\theta$ read-only for $B{:}1$ batch bandwidth reuse and evicts $S$ whenever continuous batching reclaims KV blocks. recurrent depth (`Huginn-0125`) widens continuous $S$ across steps and test-time training (`TTT-E2E`) lets context errors update a fast subset of $T_\theta$ [@geiping2025scalingtesttimecomputelatent; @arxiv-251223675], yet passive sequence training still reaches $R^2 > 0.9999$ orbit forecasts without recovering causal force laws that hold under intervention [@vafa2025foundationmodelfoundusing]. paired with [[thoughts/chinese room|chinese room]] and [[stream#against the chinese room argument|against the chinese room argument]], current transformers realize episodic belief geometry inside active passes while lacking interventional invariance and irreversible stakes on $S$ and $T_\theta$ over time.
