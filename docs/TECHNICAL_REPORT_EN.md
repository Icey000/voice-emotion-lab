# Voice Emotion Lab · Technical Report (English Edition)

**Course**: Social Robotics  
**Date**: December 6, 2026  
**Scope**: Comparison of from-scratch CNNs vs. transfer-learning CNNs for 5-class Speech Emotion Recognition (SER), cross-speaker generalization analysis, Albator GPU Slurm workflow, and real-time web inference deployment.

---

## 1. Executive Summary

We built an end-to-end 5-class Speech Emotion Recognition system (**Happy, Neutral, Sad, Disgust, Anger**) spanning deterministic audio preprocessing, checksum-verified spectrogram caches, multi-seed GPU ablation experiments on the Albator Slurm cluster, and a live browser-based dual-model demo:

1. **Why did Round-1 M³ED scores plateau at ~27%–33% UAR?**  
   We ran an 8-configuration controlled ablation (24 GPU runs) on the **M³ED** Chinese TV-dialogue subset (`v2_ablation.csv`). Even after extending training from 8 to 40 epochs with cosine learning-rate scheduling, applying valid-frame masked pooling, unfreezing the backbone, and upgrading from ImageNet `ResNet18` to audio-pretrained **PANNs `Cnn14`**, training-probe UAR climbed to **90%–99%**, yet validation UAR across all 8 configurations stayed within **29.9%–33.9%** (test UAR **28.3%–29.0%**). This isolates the bottleneck: M³ED's audio-only domain shift across TV dramas and unverified cast-proxy splits, rather than training duration or model capacity.
2. **True Cross-Speaker Benchmark (CREMA-D 63/14/14 Actor-Disjoint Split)**:  
   Running the exact same training and evaluation pipeline on the 6,170-clip **CREMA-D** dataset with strictly disjoint speakers (63 train / 14 val / 14 test actors), the from-scratch masked CNN (**S2**) achieves **59.17% ± 3.72% test UAR**, while fine-tuning audio-pretrained **PANNs `Cnn14` (P2)** reaches **68.28% ± 2.36% test UAR** (+48.28 points over the 20% random baseline, **+9.11 points over training from scratch**, and virtually zero generalization drop from the 68.61% validation UAR).
3. **Deployment-Ready Web Bundles**:  
   Two self-contained model bundles—`handoff/final_crema_v2/` (recommended primary live demo, 68.28% cross-speaker test UAR) and `handoff/final_v2/` (M³ED benchmark)—run dual-model CPU inference in ~154 ms total per clip without requiring any training data or internet downloads at startup.

![Experiment Overview & Pipeline Guide](../results/experiments_and_pipeline_guide.png)

---

## 2. Core Concepts Explained

### 2.1 Log-Mel Spectrogram Representation (`1 × 64 × 298`)
Raw 16 kHz audio waveforms are converted in `ser/audio.py` into 2D time-frequency images of shape `(1, 64, 298)`:
- **Time axis (298 frames)**: 10 ms hop size (25 ms Hann window), covering up to **2.98 seconds** (center-cropped for longer recordings; clips shorter than 0.25 s are rejected).
- **Frequency axis (64 bins)**: HTK Mel filterbank (0–8000 Hz) mimicking human logarithmic pitch perception.
- **Values**: Log power in dB, z-score normalized per frequency bin using statistics fitted strictly on the training split.

### 2.2 Why UAR Instead of Accuracy?
**UAR (Unweighted Average Recall)** averages the per-class recall equally across all 5 emotions:

$$\mathrm{UAR} = \frac{1}{5}\sum_{c=1}^{5}\mathrm{Recall}_c$$

Real dialogue datasets are skewed: in the M³ED test set (1,894 clips), `Neutral` accounts for **844 clips (44.6%)**, whereas `Happy` has 159 and `Disgust` has 140. A trivial model predicting `Neutral` for every input scores **44.6% Accuracy** while scoring **20.0% UAR** (identical to random guessing). UAR enforces balanced sensitivity across all 5 emotions.

### 2.3 Right Zero-Padding and Masked Temporal Pooling
Because clips vary in length (median **1.30 s** in M³ED train, **1.26 s** in test), clips shorter than 2.98 s are right-padded with `0.0` after normalization. Across the M³ED validation and test splits, **53.2% and 53.6% of all time frames are zero-padding**.
- Standard `AdaptiveAvgPool2d` averages speech frames together with up to 70% silent padding, diluting emotional cues and inviting duration shortcuts.
- **Masked Pooling (`masked` in `ser/models.py`)** propagates `valid_mask.npy` through the network's downsampling stride (`16` for Scratch, `32` for ResNet18/Cnn14) and pools exclusively over active speech frames (`mean` for Scratch/ResNet18, `mean + max` for Cnn14).

![Dataset Inspection & Zero-Padding](../results/dataset_inspection.png)

### 2.4 Three Model Families & Transfer Learning Strategies
Implemented in `ser/models.py` and `ser/train_full.py`:

1. **From-Scratch CNN (`scratch`, `scratch_wide`)**: Four `Conv2d-BN-ReLU × 2 + MaxPool2d(2)` blocks (`32→64→128→256`, doubled to `64→128→256→512` in `scratch_wide`), `Dropout(0.3)`, and a 5-way linear classifier. Randomly initialized per seed.
2. **Vision-to-Audio Transfer (`resnet18`)**: Single-channel spectrograms are replicated to 3 channels (`x.expand(-1, 3, -1, -1)`) and fed into ImageNet-pretrained `ResNet18` with a new 5-class `fc` head. Evaluated under both **frozen backbone (`R1`: `head`)** and **differential-LR full fine-tuning (`R2`/`R3`: `full`, backbone LR = `1e-4`, head LR = `1e-3`)**.
3. **Audio-to-Audio Transfer (`cnn14`, PANNs)**: Loads `Cnn14_16k_mAP=0.438.pth` pretrained on **AudioSet** (2M+ audio clips, 527 sound classes; Kong et al., 2020). Using `load_backbone()`, all 6 audio-domain convolutional blocks (`64→128→256→512→1024→2048`) are preserved while replacing the 527-class head with `fc_audioset(2048 → 5)`, followed by differential-LR full fine-tuning (`1e-4` backbone / `1e-3` head).

---

## 3. Datasets & Leakage-Free Preprocessing

| Property | M³ED 5-Class Subset (Chinese TV Dialogues) | CREMA-D 5-Class Subset (English Acted Speech) |
|---|---|---|
| Provenance | `AIM3-RUC/RUCM3ED` official annotations & audio mirror | Official `CheyneyComputerScience/CREMA-D` Git LFS |
| Splits (Train / Val / Test) | 6,578 (balanced per epoch) / 1,393 / 1,894 | 4,268 (balanced per epoch) / 952 / 950 (6,170 total) |
| Speaker Split Protocol | Show-disjoint (33/7/10 dramas), `credited_cast_disjoint_proxy` (actual voice IDs unverified) | **Verified actor-disjoint** (63/14/14 actors, `crema_d_actor_disjoint`) |
| Integrity Checks | Zero filename/PCM-SHA256/show overlap; 25 raw WAVs matched elementwise against cache | All 6,170 WAVs verified against official Git LFS SHA-256; strict actor separation |

Preprocessing uses 16 kHz mono PCM, 400-sample symmetric Hann window, 160-sample hop, 1024-pt FFT, 64 HTK Mel bins (0–8000 Hz), dB scaling, and per-band training z-score normalization before zero-padding. Training cycles through 8 pre-balanced, SpecAugmented epochs (`train/epoch_01`–`epoch_08`).

---

## 4. Iterative Diagnosis & Round-2 Ablation Design

1. **Stage 0 (Local CPU Preview)**: 64 rows/epoch on CPU verified end-to-end wiring (19.49% / 26.43% val UAR).
2. **Round 1 (8-Epoch GPU Baseline)**: Full 8-epoch runs on Albator L4 GPUs yielded M³ED test UAR **27.41% ± 3.16%** (`scratch`) and **26.59% ± 0.25%** (`resnet18`). `scratch` seed 44 overfit validation (33.99%) and collapsed `Happy` recall to **0%** on test; frozen `resnet18` peaked at epoch 3 across all seeds.
3. **Hypotheses & Round-2 V2 Upgrades**:
   - **Optimization**: Extended to 40 epochs (cycling 8 caches with per-epoch shuffling), 1-epoch linear warmup + cosine LR decay, AdamW (`weight_decay=1e-4`), early stopping (`patience=10`), and CUDA `bfloat16` autocast.
   - **Masking & Capacity**: Controlled `mean` vs `masked` ablations (`S1/S2`, `R2/R3`, `P1/P2`) plus wider `scratch_wide` (`S3`).
   - **Domain-Matched Pretraining**: Unfroze `ResNet18` (`R1` vs `R3`) and added audio-pretrained `PANNs Cnn14` (`P1/P2`).
   - **Cluster Engineering**: Fixed a Slurm 8-node concurrent NFS `mkdir -p` race condition (`57826_1,2`) by pre-creating output roots and re-submitting `57842_[1-2]`, with epoch-level atomic resume (`checkpoint_last.pt`) and `flock` locking for preemptable GPUs.

![Round-1 Training Curves](../results/training_curves.png)

---

## 5. Complete Experimental Results

### 5.1 M³ED 8-Configuration Ablation (`results/v2_ablation.csv`)

| Config | Arch | Pool | Finetune | Val UAR (3 seeds) | Best Epoch | Time to Best (s) | Test UAR (Selected) | Web Seed |
|---|---|---|---|---:|---:|---:|---:|---:|
| Round 1 | `scratch` / `resnet18` | `mean` | `full` / `head` | 32.56%±1.42% / 31.38%±0.96% | — | — | 27.41%±3.16% / 26.59%±0.25% | — |
| **S1** | `scratch` | `mean` | `full` | **33.87% ± 1.06%** | 11.7 ± 6.0 | 156.7 ± 86.6 | **28.98% ± 1.47%** | 43 |
| **S2** | `scratch` | `masked` | `full` | 32.46% ± 1.24% | 9.7 ± 6.5 | 134.0 ± 90.3 | — | — |
| **S3** | `scratch_wide` | `masked` | `full` | 33.31% ± 0.70% | 8.7 ± 4.6 | 299.2 ± 167.2 | — | — |
| **R1** | `resnet18` | `masked` | `head` | 29.86% ± 0.24% | 2.3 ± 1.5 | 5.8 ± 3.3 | — | — |
| **R2** | `resnet18` | `mean` | `full` | 31.80% ± 1.26% | 4.0 ± 2.0 | 44.7 ± 19.5 | — | — |
| **R3** | `resnet18` | `masked` | `full` | 32.21% ± 0.92% | 3.7 ± 0.6 | 45.4 ± 7.4 | — | — |
| **P1** | `cnn14` | `mean` | `full` | 33.90% ± 0.72% | 6.7 ± 3.1 | 582.6 ± 280.6 | — | — |
| **P2** | `cnn14` | `masked` | `full` | **33.94% ± 0.04%** | 5.7 ± 2.5 | 500.0 ± 218.0 | **28.28% ± 1.57%** | 42 |

- Full fine-tuning (`R3`: 32.21%) outperforms frozen linear probing (`R1`: 29.86%) by **+2.35%**.
- Training-probe UAR for `R2/R3/P1/P2` reaches **90%–99%**, confirming full optimization while cross-drama validation saturates near ~34%.

![M3ED V2 Training Curves](../results/v2_training_curves.png)

### 5.2 CREMA-D Actor-Disjoint Results (`results/crema_v2_ablation.csv`)

| Config | Arch | Pool | Val UAR | Test UAR | Test Accuracy | Test Macro-F1 | Web Seed |
|---|---|---|---|---:|---:|---:|---:|
| **S2** | `scratch` | `masked` | 63.22% ± 3.16% | **59.17% ± 3.72%** | 59.40% ± 3.80% | 0.5904 ± 0.0392 | 44 |
| **P2** | `cnn14` (PANNs) | `masked` | **68.61% ± 1.07%** | **68.28% ± 2.36%** | **68.28% ± 2.31%** | **0.6819 ± 0.0227** | 44 |

- **Per-class test recall (`P2`, 3-seed mean)**: Happy **71.77%**, Neutral **68.86%**, Sad **51.97%**, Disgust **72.45%**, Anger **76.36%**.
- Audio-domain transfer learning (`P2`) outperforms from-scratch training (`S2`) by **+9.11 percentage points** on unseen speakers with negligible val-to-test drop (68.61% → 68.28%).

![CREMA-D Training Curves](../results/crema_v2_training_curves.png)
![Test Confusion Matrices](../results/v2_confusion_matrices.png)

---

## 6. Web Application & Measured CPU Inference Latency

`ser/web.py` wraps `EmotionPredictor` (`ser/predictor.py`) behind `ThreadingHTTPServer`, accepting browser microphone audio or `.wav` uploads (`POST /api/predict?rate=16000`), returning Mel spectrograms and side-by-side 5-class probabilities for both loaded models.

Measured single-spectrogram CPU forward latency (4 threads, 5 warmup + 30 timed runs):
- `handoff/final_crema_v2`: `scratch` median **18.37 ms** (P95 **20.14 ms**); `cnn14` median **135.66 ms** (P95 **146.32 ms**).
- `handoff/final_v2`: `scratch` median **18.02 ms** (P95 **19.60 ms**); `cnn14` median **135.95 ms** (P95 **143.54 ms**).

---

## 7. Team Contributions, Limitations & Future Work

- **Member A**: M³ED 5-class preprocessing, balanced 8-epoch cache generation, `valid_mask.npy`, and WAV parity checks.
- **Member B**: Round-1 & Round-2 training/evaluation pipelines, Albator GPU Slurm automation with preemption resume, 8-config M³ED ablation + CREMA-D cross-speaker experiments, visualization, and technical documentation.
- **Member C**: Integrating `handoff/final_crema_v2/` (and/or `handoff/final_v2/`) into the public HTTPS web application and conducting live microphone acceptance testing.
- **Limitations & Next Steps**: Audio-only M³ED performance is bounded by TV-drama domain shift and unverified speaker identities (addressed via the actor-disjoint CREMA-D benchmark). Future work can explore self-supervised speech transformers (Wav2Vec2/HuBERT), multimodal fusion, and sliding-window inference for recordings longer than 3 seconds.
