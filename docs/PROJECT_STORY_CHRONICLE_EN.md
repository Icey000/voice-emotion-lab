# Voice Emotion Lab — End-to-End Project Chronicle & Technical Report (Day 0 to Final Handoff)

> **For all readers (Teammate A, Teammate B, Teammate C, and course evaluators)**:  
> This document tells the complete chronological story of our Social Robotics Speech Emotion Recognition (SER) project—from initial course goals and team roles, through data preparation, local web prototyping, our first Albator GPU baseline and why its scores raised red flags, to hypothesis-driven Round-2 ablations, the CREMA-D cross-speaker breakthrough, and the final deployment handoff to Teammate C. No prior context is assumed.

---

## 1. Project Origins & Team Division of Labor

Our course objective is to build and deploy a **5-class Speech Emotion Recognition (SER)** system covering **Happy, Neutral, Sad, Disgust, and Anger** that satisfies four requirements:
1. Use at least one public emotional speech dataset;
2. Implement and compare **one from-scratch CNN** against **one transfer-learning CNN**;
3. Evaluate on **speakers unseen during training**;
4. Deliver a **public web application** that records audio, renders its spectrogram, and returns dual-model emotion predictions.

Team responsibilities were divided across three roles:
- **Teammate A (Data Engineering)**: Dataset curation, leakage prevention, Mel-spectrogram preprocessing, balanced epoch sampling, SpecAugment, and checksum verification.
- **Teammate B (Modeling, GPU Training & Ablation Analysis — focus of this chronicle)**: Local preview integration, Albator Slurm GPU training & preemption recovery, bottleneck diagnosis, Round-2 8-config ablations + CREMA-D cross-speaker benchmark, and packaging final weights.
- **Teammate C (Web Integration & Deployment)**: Integrating the inference bundle into the team's public HTTPS web app and conducting live physical-microphone acceptance testing.

---

## 2. How Raw Voice Becomes Model Inputs & What Teammate A Delivered

### 2.1 Deterministic Audio-to-Spectrogram Pipeline (`ser/audio.py`)
Both offline training and live browser recordings pass through the exact same preprocessing (verified elementwise across 25 original M³ED `.wav` clips in `results/wav_parity.json`):
1. **Mono 16 kHz & Duration Bounds**: Audio is resampled to 16 kHz mono; clips shorter than 0.25 s (4,000 samples) are rejected, and clips longer than 3.0 s (48,000 samples) are center-cropped.
2. **Log-Mel Spectrogram**: 25 ms symmetric Hann window (400 samples), 10 ms hop (160 samples), 1024-pt FFT, and 64 HTK Mel bins (0–8000 Hz), converted to dB.
3. **Training-Only Standardization & Right Zero-Padding**: Each frequency band is z-score normalized using mean/std computed strictly from valid training frames, then clips shorter than 2.98 s (298 frames) are **right-padded with `0.0`** to produce a fixed **`1 × 64 × 298`** tensor.

### 2.2 Why UAR Instead of Overall Accuracy?
**UAR (Unweighted Average Recall)** averages recall equally across all 5 classes:

$$\mathrm{UAR} = \frac{1}{5}\sum_{c=1}^{5}\mathrm{Recall}_c$$

Real conversational datasets are heavily skewed: in the M³ED test set (1,894 clips), `Neutral` represents **844 clips (44.6%)**, while `Happy` has 159 (8.4%) and `Disgust` has 140 (7.4%). A degenerate classifier that always predicts `Neutral` achieves **44.6% Accuracy** while scoring **20.0% UAR**—identical to random guessing. UAR forces equal sensitivity across all five emotions.

### 2.3 Two Crucial Findings Hidden in the M³ED Cache
Teammate A delivered `cache_five_class_v2_balanced_epochs.zip` derived from the Chinese **M³ED** TV-dialogue corpus (*AIM3-RUC/RUCM3ED*): 8 balanced/SpecAugmented training epochs (`6,578` rows each from `6,573` unique clips across 33 dramas), `1,393` validation clips (7 dramas), and `1,894` test clips (10 dramas), with **zero** filename, PCM SHA-256, or drama overlap (`results/cache_audit.json`). However, inspecting `valid_mask.npy` and `stats.json` revealed two major caveats:
1. **Over 53% of Input Frames Are Zero-Padding**: Utterances are short (median **1.30 s** in train, **1.26 s** in test), meaning **53.2% of validation frames and 53.6% of test frames are flat `0.0` padding** on the right.
2. **Approximate Speaker Split**: Because M³ED speaker tags are only dialogue-local, the split is show-disjoint (`credited_cast_disjoint_proxy`) rather than verified actor-disjoint.

![M3ED Dataset Distribution & Zero-Padding Inspection](../results/dataset_inspection.png)

---

## 3. Stage 0: Local CPU Preview — Unblocking Teammate C Early

Before touching cluster GPUs, we ran a fast CPU sanity check (`ser/local_preview.py`, `handoff/preview/`) using only 64 rows per epoch (512 rows total, seed 42):
- **`scratch`**: 4 conv blocks (`32→64→128→256`) + `AdaptiveAvgPool2d(1)` + `Dropout(0.3)` + linear head (`19.49%` full-val UAR; collapsed Neutral into Happy).
- **`resnet18`**: Single spectrogram replicated to 3 RGB channels, ImageNet weights loaded, entire backbone & BatchNorm frozen, only the 5-way `fc` head trained (`26.43%` full-val UAR).

While weak in accuracy, Stage 0 validated the entire `EmotionPredictor` + `ser.web` interface, Chrome virtual-mic recording, and cleanroom packaging (`VoiceEmotionLab-local.zip`, 6/6 tests passing in `results/cleanroom.json`), giving Teammate C a working UI from Day 1.

![Stage 0 Preview Confusion Matrices](../results/preview_confusion.png)

---

## 4. Round 1: First Full GPU Baseline on Albator — Working Pipeline, Disappointing Scores

Next, we submitted our first full 8-epoch GPU training array (Slurm Job `57819`, course Slurm account, `preemptable` NVIDIA L4 GPUs) across 3 seeds (`42, 43, 44`), reading `epoch_01`–`epoch_08` sequentially with unweighted cross-entropy and preemption-safe `checkpoint_last.pt` checkpoints (`results/full_evaluation.json`):

| Model (Round 1, 8 epochs) | Val UAR (3 seeds) | Test UAR (3 seeds) | Test Accuracy | Test Macro-F1 | CPU Median Latency (4 threads) |
|---|---:|---:|---:|---:|---:|
| `scratch` (mean, full) | **32.56% ± 1.42%** | **27.41% ± 3.16%** | 26.45% ± 8.29% | 0.2130 ± 0.0408 | 9.83 ms |
| `resnet18` (mean, frozen head) | **31.38% ± 0.96%** | **26.59% ± 0.25%** | 25.18% ± 0.42% | 0.2247 ± 0.0038 | 24.82 ms |

Inspecting the Round-1 training curves and confusion matrices revealed three clear problems:
1. **Validation Winner Collapsed on Test**: `scratch` seed 44 achieved the highest validation UAR (`33.99%`), yet on the test set its `Happy` recall dropped to **0%** (predicting 56%–62% of clips as `Sad`, test UAR `23.79%`), with wild seed-to-seed variance (`Happy` recall swung across 78%, 16%, and 0%).
2. **Under-Trained `scratch` Loss**: Training cross-entropy dropped from `1.5668` to `1.4380` by Epoch 8 (random 5-class loss is $\ln 5 \approx 1.609$) and was still declining steeply without learning-rate decay.
3. **Frozen `resnet18` Saturated by Epoch 3**: All three seeds peaked at Epoch 3 (`30.5%–32.4%`) and flatlined afterward—linear probing on natural-image filters could not adapt to Mel spectrograms.

![Round-1 Training Curves](../results/training_curves.png)
![Round-1 Test Confusion Matrices](../results/final_test_confusion.png)

---

## 5. Hypothesis-Driven Diagnosis & Round-2 Experimental Design

To find out *why* Round 1 struggled, we formulated four explicit hypotheses and built a controlled Round-2 ablation suite (`ser/experiments.py`, `ser/models.py`, `ser/train_full.py`):

1. **Hypothesis 1 (Insufficient Optimization Horizon)**: 8 epochs (~1,648 steps) without LR decay prevented convergence.  
   → *Fix*: Cycle `epoch_01`–`epoch_08` with per-epoch shuffling up to **40 epochs**, add **1-epoch linear warmup + cosine LR decay**, AdamW (`weight_decay=1e-4`), early stopping (`patience=10`), CUDA `bfloat16`, and a 1,000-sample `train_probe_uar` to verify whether models actually learn the training set.
2. **Hypothesis 2 (>53% Zero-Padding Dilution)**: Global average pooling mixes active speech with long trailing zero blocks.  
   → *Fix*: Propagate `valid_mask.npy` through downsampling strides (`16` or `32`) and pool strictly over valid speech frames (`masked` pooling), tested via three clean pairs: `S1 vs S2`, `R2 vs R3`, `P1 vs P2`.
3. **Hypothesis 3 (Frozen Vision Backbone Domain Gap)**: ImageNet `ResNet18` needs unfreezing, and audio-native pretraining should fit spectrograms far better.  
   → *Fix*: Compare frozen `R1 (head)` vs differential-LR full fine-tuned `R3 (full)` (`1e-3` head / `1e-4` backbone), and introduce **PANNs `Cnn14`** (`Cnn14_16k_mAP=0.438.pth`, pretrained on 2M+ AudioSet clips across 527 sound classes; Kong et al., 2020) as `P1`/`P2`.
4. **Hypothesis 4 (M³ED TV-Drama Ceiling & Unverified Cast Split)**: Pure audio from short, noisy TV clips across different dramas may have an intrinsic ceiling around ~30% UAR.  
   → *Fix*: Build a strictly **actor-disjoint 63/14/14 CREMA-D cache** (6,170 Git-LFS SHA-256 verified WAVs: `4,268` train / `952` val / `950` test, `results/crema_d_split.json`) and run the exact same `S2` and `P2` pipelines on it.

**Cluster Engineering Note**: During Round-2 submission (`slurm/submit_all.sh`), all 8 smoke jobs (`57825_0..7`) passed, and 6 of 8 formal jobs started cleanly; two array tasks (`57826_1` `S2` and `57826_2` `S3`) hit a 1-second shared-NFS `mkdir: Already exists` race when creating `runs_v2/`. We immediately resubmitted `57842_[1-2]`, updated evaluation dependency `57844`, and pre-created `runs_crema_v2/` before launching CREMA-D (`57845`→`57846`→`57847`). All 30 formal training runs and both evaluation jobs finished with `COMPLETED 0:0`.

---

## 6. Round-2 Results: M³ED Ablations vs. CREMA-D Cross-Speaker Breakthrough

### 6.1 M³ED 8-Configuration Ablation (`results/v2_ablation.json`)

| Config | Arch | Pool | Finetune | Final Train Probe UAR | Val UAR (3 seeds) | Val Acc (3 seeds) | Val Macro-F1 | Best Epochs | Selected Test UAR |
|---|---|---|---|---:|---:|---:|---:|---|---:|
| **S1** | `scratch` | `mean` | `full` | 58.4% | **33.87% ± 1.06%** | 33.17% ± 2.67% | 0.2932 | [6, 18, 11] | **28.98% ± 1.47%** (seed 43) |
| **S2** | `scratch` | `masked` | `full` | 62.7% | 32.46% ± 1.24% | 35.39% ± 7.77% | 0.2707 | [10, 16, 3] | — |
| **S3** | `scratch_wide` | `masked` | `full` | 54.9% | 33.31% ± 0.70% | 38.02% ± 3.42% | 0.3092 | [6, 14, 6] | — |
| **R1** | `resnet18` | `masked` | `head` | 41.4% | 29.86% ± 0.24% | 29.82% ± 9.35% | 0.2461 | [1, 2, 4] | — |
| **R2** | `resnet18` | `mean` | `full` | 98.0% | 31.80% ± 1.26% | 38.65% ± 1.04% | 0.3072 | [6, 4, 2] | — |
| **R3** | `resnet18` | `masked` | `full` | 98.0% | 32.21% ± 0.92% | 36.09% ± 4.52% | 0.2930 | [4, 4, 3] | — |
| **P1** | `cnn14` | `mean` | `full` | 87.0% | 33.90% ± 0.72% | 35.82% ± 2.61% | 0.3097 | [4, 10, 6] | — |
| **P2** | `cnn14` | `masked` | `full` | 82.9% | **33.94% ± 0.04%** | 32.85% ± 3.71% | 0.2895 | [8, 3, 6] | **28.28% ± 1.57%** (seed 42) |

![M3ED V2 Training Curves](../results/v2_training_curves.png)

**What the M³ED ablation proves**:
1. **Unfreezing works (`R1` vs `R3`)**: Full fine-tuning raises validation UAR by **+2.35%** (`29.86% → 32.21%`) and lets training probe UAR climb from `41.4%` to `98.0%`.
2. **Capacity & masking improve stability**: `scratch_wide` (`S3`) outperforms `S2` (`+0.85%` val UAR, half the std), and `P2` (PANNs + masked pooling) achieves the highest M³ED validation UAR (`33.94%`) with near-zero seed variance (`±0.04%`).
3. **The ~34% ceiling is intrinsic to M³ED audio-only cross-drama transfer**: Because `R2/R3/P1/P2` hit **83%–98% train probe UAR** while validation stalls near ~33–34% (and test sits at ~28–29%), the bottleneck is M³ED's cross-show acoustic shift and subtle/noisy TV clips—not under-training.

### 6.2 CREMA-D Actor-Disjoint Results: Dramatic Confirmation (`results/crema_v2_ablation.json`)

| Config | Arch (masked, full) | Final Train Probe UAR | Val UAR (3 seeds) | Test UAR (3 seeds) | Test Accuracy | Test Macro-F1 | Best Epochs |
|---|---|---:|---:|---:|---:|---:|---|
| **S2** | `scratch` | 83.1% | 63.22% ± 3.16% | **59.17% ± 3.72%** | 59.40% ± 3.80% | 0.5904 ± 0.0392 | [4, 18, 24] |
| **P2** | `cnn14` (PANNs) | 99.4% | **68.61% ± 1.07%** | **68.28% ± 2.36%** | **68.28% ± 2.31%** | **0.6819 ± 0.0227** | [30, 12, 16] |

![CREMA-D Training Curves](../results/crema_v2_training_curves.png)
![Round-2 Test Confusion Matrices](../results/v2_confusion_matrices.png)

- **True Cross-Speaker Generalization**: On 14 strictly unseen test speakers, `P2` achieves **68.28% Test UAR** (+48.28 points above random chance, **+9.11 points above from-scratch `S2`**) with virtually zero validation-to-test drop (`68.61% → 68.28%`).
- **Balanced Per-Class Recall (`P2`, 3-seed mean)**: Happy **71.77%**, Neutral **68.86%**, Sad **51.97%**, Disgust **72.45%**, Anger **76.36%**.

![Complete Experiment & Pipeline Guide](../results/experiments_and_pipeline_guide.png)

---

## 7. Teammate C's Perspective: Web Architecture & Clean Handoff

Teammate C does **not** need the 1.7 GB M³ED dataset, the 2.6 GB CREMA-D cache, or the 12.4 GB of cluster `runs_*` checkpoints. Everything required to deploy the web app is bundled into **`handoff/VoiceEmotionLab-v2-handoff.zip` (619.7 MB)** and verified via cleanroom extraction:

- **Included Bundles**:
  - `handoff/final_crema_v2/` (**Recommended primary demo**: `scratch.pt` 4.7 MB + `cnn14.pt` 318 MB + `models.json` + `stats.json`; 68.28% cross-speaker test UAR).
  - `handoff/final_v2/` (Chinese M³ED V2 comparison bundle).
- **Measured 4-Thread CPU Inference Latency**:
  - `handoff/final_crema_v2`: `scratch` median **18.37 ms** (P95 20.14 ms); `cnn14` median **135.66 ms** (P95 146.32 ms) — ~154 ms combined, easily fast enough for real-time CPU hosting without a GPU.
- **How the Web App Works**: Starting `python -m ser.web --bundle handoff/final_crema_v2` loads both models into memory automatically; visitors simply click **Start recording** (or optionally upload a test `.wav` via **Choose audio file**) to view the live Mel spectrogram and side-by-side 5-emotion probabilities. For public deployment, place an **HTTPS reverse proxy** (Nginx/Caddy) in front of `127.0.0.1:8765` so browsers permit microphone `getUserMedia`.
