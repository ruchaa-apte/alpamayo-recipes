# Alpamayo 1.5 SFT Internals

This document explains what happens inside each training stage — from raw sensor data to a loss value — with block diagrams at each level of detail.

---

## High-Level Overview

Both stages share the same data pipeline and VLA processor. They differ only in what part of the model is trained and what loss is used.

```
┌─────────────────────────────────────────────────────────────────────────┐
│                         SFT TRAINING LOOP                               │
│                                                                         │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐              │
│  │     DATA     │    │     VLA      │    │    MODEL     │              │
│  │   PIPELINE   │───▶│  PROCESSOR  │───▶│   FORWARD    │───▶  Loss   │
│  │              │    │              │    │              │              │
│  │ PAI clips +  │    │ Images →     │    │ Stage 1:     │              │
│  │ nav annots   │    │ patch tokens │    │ VLM only     │              │
│  │      ↓       │    │ Trajectories │    │              │              │
│  │ Raw frames + │    │ → bin tokens │    │ Stage 2:     │              │
│  │ egomotion    │    │ Nav text →   │    │ VLM (frozen) │              │
│  │              │    │ text tokens  │    │ + Diffusion  │              │
│  └──────────────┘    └──────────────┘    │   Expert     │              │
│                                          └──────────────┘              │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## Step 1: Data Pipeline

Loads raw sensor data from disk and returns tensors for a single training sample.

**Key classes:** `PAIDatasetWithNav` (`src/alpamayo/data/pai_nav.py`), `PhysicalAIAVDatasetLocalInterface` (`src/alpamayo/data/pai_utils.py`)

```
nav_demo_samples.json                PAI dataset (local disk)
  {clip_id, t0_relative,    ──────▶  camera/  egomotion/
   nav_text, cot}                    calibration/
         │
         ▼
  PAIDatasetWithNav.__getitem__(idx)
         │
         ├─── Camera loading
         │      4 cameras × 4 frames at [t0-0.3s, t0-0.2s, t0-0.1s, t0]
         │      output: (4, 4, 3, H, W)  float32 [0, 1]
         │
         ├─── Egomotion loading
         │      History: 16 waypoints @ 10Hz ending at t0   → (16, 3) xyz + (16, 3, 3) rot
         │      Future:  64 waypoints @ 10Hz starting at t0 → (64, 3) xyz + (64, 3, 3) rot
         │      All positions transformed into ego-local frame at t0
         │
         └─── Nav text passthrough
                e.g. "Turn left in 11m"

         Output dict per sample:
           image_frames:      (4, 4, 3, H, W)
           ego_history_xyz:   (1, 16, 3)
           ego_history_rot:   (1, 16, 3, 3)
           ego_future_xyz:    (1, 64, 3)
           ego_future_rot:    (1, 64, 3, 3)
           nav_text:          str
```

**Why ego-local frame?** All waypoint positions are expressed relative to the vehicle pose at `t0`. This makes the representation pose-invariant — the model always sees motion in the same coordinate system regardless of where in the world the clip was recorded.

---

## Step 2: VLA Processor

Converts the raw sample dict into a token sequence the VLM can consume. Has two sub-steps.

**Key classes:** `QwenProcessor` (`src/alpamayo/processor/qwen_processor.py`), `R1_5ChatTemplate` (`src/alpamayo/chat_template/r1_5.py`)

### 2a. Trajectory Tokenization

Both history and future trajectories go through the same `DeltaTrajectoryTokenizer` (`alpamayo_r1/models/delta_tokenizer.py`):

```
  ego_xyz  (T, 3)    ego_rot  (T, 3, 3)
       │                    │
       ▼                    ▼
  Compute deltas        Extract yaw
  xyz[t] - xyz[t-1]    atan2(rot[0,1], rot[0,0])
       │
       ▼
  Normalize to [0, 1] using fixed bounds
    x, y : [-4m,  +4m] per step
    z    : [-10m, +10m] per step
    yaw  : [-π,   +π]
       │
       ▼
  Quantize to discrete bin
    token = round(normalized × (num_bins - 1))
    num_bins = 768
       │
       ▼
  History output: 48 tokens   (16 waypoints × 3 dims)
  Future output:  192 tokens  (64 waypoints × 3 dims)

  Each token maps to a vocabulary entry <i0> … <i767>
```

**Why deltas, not absolute positions?** Delta encoding keeps values in a small bounded range regardless of the total distance traveled. It also makes the representation shift-invariant along the trajectory.

### 2b. Chat Template Construction

The processor assembles all inputs into a single flat token sequence using the `nav` VLA processor config (`configs/vla_processor/nav.yaml`):

```
  ┌─────────────────────────────────────────────────────────────────┐
  │                    TOKEN SEQUENCE  (nav variant)                │
  ├─────────────────────────────────────────────────────────────────┤
  │ [SYSTEM]  "You are a driving assistant..."                      │
  │                                                                 │
  │ [USER]                                                          │
  │   "Front wide camera, frame 0:"  [patch×N] [patch×N] ...       │
  │   "Cross left camera, frame 0:"  [patch×N] ...                 │
  │   "Cross right camera, frame 0:" [patch×N] ...                 │
  │   "Front tele camera, frame 0:"  [patch×N] ...                 │
  │      ↑ each camera: 4 frames × N patch tokens (from Qwen3-VL)  │
  │                                                                 │
  │   <|traj_history_start|>                                        │
  │     <i423> <i12> <i601> ...  (48 tokens: 16 waypoints × 3)     │
  │   <|traj_history_end|>                                          │
  │                                                                 │
  │   <|route_start|> Turn left in 11m <|route_end|>               │
  │                                                                 │
  │   "output the future trajectory."                               │
  │                                                                 │
  │ [ASSISTANT]                                                     │
  │   <|traj_future_start|>                                         │
  │     <i389> <i501> <i234> ...  (192 tokens: 64 waypoints × 3)   │
  │   <|traj_future_end|>                                           │
  └─────────────────────────────────────────────────────────────────┘

  Label mask: 1 only on the 192 future trajectory tokens
              0 everywhere else (no loss on images, history, or text)
```

The trajectory `<i*>` tokens are substituted into `input_ids` inside the model's `forward()` call, not here. The processor emits placeholder token IDs that get replaced just before the VLM runs.

---

## Step 3: Model Architecture

Alpamayo 1.5 is Qwen3-VL-8B extended with three additions for trajectory prediction.

**Key files:** `alpamayo_r1/models/base_model.py`, `alpamayo_r1/models/alpamayo_r1.py`, `recipes/alpamayo1_5_sft/models/sft_base_model.py`

```
  ┌───────────────────────────────────────────────────────────────┐
  │                      AlpamayoR1 Model                         │
  │                                                               │
  │  ┌─────────────────────────────────────────────────────────┐  │
  │  │                   Qwen3-VL-8B (VLM)                     │  │
  │  │                                                         │  │
  │  │  Vision Encoder              Text Transformer           │  │
  │  │  ┌──────────────┐           ┌──────────────────────┐   │  │
  │  │  │ 16 frames    │           │ Extended vocabulary:  │   │  │
  │  │  │ (4 cam×4fr)  │─patch ──▶│  - standard text      │   │  │
  │  │  │ → patch grid │  embs    │  - <i0> … <i767>      │   │  │
  │  │  └──────────────┘           │  - special traj/route │   │  │
  │  │                             │    boundary tokens    │   │  │
  │  │                             │                       │   │  │
  │  │                             │  Produces KV cache    │   │  │
  │  │                             └──────────────────────┘   │  │
  │  └─────────────────────────────────────────────────────────┘  │
  │                                                               │
  │  ┌──────────────────┐   ┌──────────────────┐                 │
  │  │  action_in_proj  │   │  Action Expert   │  (Stage 2 only) │
  │  │                  │   │                  │                 │
  │  │  Fourier encode  │   │  Same arch as    │                 │
  │  │  noisy action +  │──▶│  VLM text xfmr   │                 │
  │  │  diffusion       │   │  No embeddings   │                 │
  │  │  timestep        │   │  Bidirectional   │                 │
  │  │  → hidden_size   │   │  attention       │                 │
  │  └──────────────────┘   │  Reuses VLM      │                 │
  │                         │  KV cache        │                 │
  │  ┌──────────────────┐   └────────┬─────────┘                 │
  │  │  action_out_proj │◀───────────┘                           │
  │  │  hidden → action │                                        │
  │  └──────────────────┘                                        │
  └───────────────────────────────────────────────────────────────┘
```

**Key design choices:**
- The action expert has the **same transformer architecture** as Qwen3-VL's text decoder but no embedding table — it operates on projected action embeddings, not token IDs.
- The expert uses **bidirectional (non-causal) attention** because all 64 future waypoints are denoised jointly.
- The expert **reuses the VLM's KV cache** rather than reprocessing images/history on each diffusion step, making inference efficient.

---

## Step 4: Forward Pass & Loss

### Stage 1 — VLM fine-tuning

**Key file:** `recipes/alpamayo1_5_sft/models/sft_base_model.py`

```
  Token sequence (from Step 2)
         │
         ▼
  Substitute placeholders in input_ids:
    <|traj_history|> × 48  →  <i423> <i12> ... (encoded history tokens)
    <|traj_future|>  × 192 →  <i389> <i501> ... (encoded future tokens)
         │
         ▼
  Qwen3-VL forward pass
    vision encoder → patch embeddings
    text transformer processes full token sequence
         │
         ▼
  Logits over full vocabulary at every sequence position
         │
         ▼
  Cross-entropy loss, masked to future trajectory positions only:
    Loss = CE( logits[future_pos], target_tokens[future_pos] )

  The model learns to autoregressively predict 192 discrete tokens
  where each token encodes one quantized coordinate delta.
```

### Stage 2 — Diffusion expert training

**Key file:** `recipes/alpamayo1_5_sft/models/sft_alpamayo_r1.py`

```
  Same token sequence
         │
         ▼
  Qwen3-VL forward (frozen Stage-1 weights, no grad)
  → KV cache, cropped at <|traj_future_start|> position
         │
         ▼
  Flow Matching: sample t ~ Uniform(0, 1)
    noisy_action = t × clean_action + (1 - t) × noise
         │
         ▼
  action_in_proj(noisy_action, t)
    Fourier-encode each action dim + timestep → [B, 64, hidden_size]
         │
         ▼
  Action Expert forward
    inputs_embeds = projected action embeddings
    past_key_values = VLM KV cache (visual + history + nav context)
    attention = bidirectional (non-causal)
         │
         ▼
  action_out_proj → predicted velocity field v  [B, 64, 3]
         │
         ▼
  Flow Matching loss:
    target = clean_action - noise
    Loss   = MSE( v, target )

  At inference: 10 Euler steps x_{t+dt} = x_t + dt × v(x_t, t)
  Output: 6 sampled continuous trajectories (B, 6, 64, 3)
```

---

## Stage 1 vs Stage 2 Summary

```
                    ┌──────────────────────┬──────────────────────┐
                    │       Stage 1        │       Stage 2        │
  ┌─────────────────┼──────────────────────┼──────────────────────┤
  │ What's trained  │ Qwen3-VL (VLM)       │ Action Expert        │
  │ What's frozen   │ —                    │ Qwen3-VL (VLM)       │
  │ Output type     │ Discrete tokens      │ Continuous trajectory│
  │ Loss            │ Cross-entropy        │ Flow Matching MSE    │
  │ Trajectory rep  │ 192 bin tokens       │ 64 × 3 floats        │
  │ Nav text        │ Tokenized input      │ Via VLM KV cache     │
  │ Config          │ sft_stage1_nav.yaml  │ sft_stage2_nav.yaml  │
  └─────────────────┴──────────────────────┴──────────────────────┘
```
