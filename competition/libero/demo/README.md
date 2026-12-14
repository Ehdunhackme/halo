---
title: Ministral-3-8B LIBERO Rollout Explorer
emoji: 🤖
colorFrom: green
colorTo: blue
sdk: static
pinned: false
---

# Ministral-3-8B Closed-Loop Robot Control — Interactive Rollout Explorer

Static interactive demo for the **White Circle Halo Competition (`ft-mistral` track)**.

## Features
- **Side-by-Side Dual-Camera Playback**: Synchronized `agentview` (front) + `wrist` (eye-in-hand) frames across 4 paired unseen LIBERO & OOD LIBERO-Pro episodes (`238` real simulator frames, `2.50 MiB` total).
- **Live 8B Spatial Reasoning & Telemetry**: Inspect turn-by-turn `<think>` traces, token budgets (`0–8,192`), and 3D delta actions (`Δx, Δy, Δz, Δyaw, gripper`).
- **Controlled Ablation Charts**: Seed-0 progression, the **Turn-0 vs. Turn-1+ Token Budget Discovery**, teacher reasoning-effort collapse (`xhigh` vs. `medium`/`low`), and Action-Only vs. CoT comparison.
- **Hot-Swappable Data**: Replace `data/benchmarks.json` or `data/rollouts.json` once the final 3-seed submission finishes to update every chart and episode automatically.

## Local Preview
```bash
cd competition/libero/demo
python3 -m http.server 8080
# Open http://localhost:8080
```

## Deploy to Hugging Face Static Space (at submission time)
Upload this directory (`index.html`, `README.md`, `data/`, `frames/`) to a Hugging Face Space with `sdk: static`.
