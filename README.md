# Voice Emotion Lab · Speech Emotion Recognition (Social Robotics)

An end-to-end 5-class Speech Emotion Recognition (**Happy, Neutral, Sad, Disgust, Anger**) project comparing from-scratch CNNs and transfer-learning CNNs (ImageNet `ResNet18` and AudioSet `PANNs Cnn14`), evaluated across unseen dramas (M³ED) and strictly actor-disjoint speakers (CREMA-D), paired with a live browser-based dual-model web demo.

- **Full Project Chronicles**: [English](docs/PROJECT_STORY_CHRONICLE_EN.md) · [中文全流程实录](docs/PROJECT_STORY_CHRONICLE_ZH.md)
- **Technical Reports**: [English](docs/TECHNICAL_REPORT_EN.md) · [中文完整版](docs/TECHNICAL_REPORT_ZH.md)
- **Live Web App URL**: *(Pending Teammate C's public HTTPS deployment)*

![Experiments & Pipeline Overview](results/experiments_and_pipeline_guide.png)

---

## 1. Key Results Summary

All experiments use 3 random seeds (`42, 43, 44`), unweighted cross-entropy loss, and model selection strictly by **validation UAR** (Unweighted Average Recall) before touching the held-out test split.

### CREMA-D (Strictly Actor-Disjoint 63 / 14 / 14 Speakers · 6,170 Clips)

| Config | Architecture | Pooling | Finetune | Val UAR (mean ± std) | Test UAR (mean ± std) | Test Acc | Test Macro-F1 |
|---|---|---|---|---:|---:|---:|---:|
| **S2** | `scratch` (4-block CNN) | `masked` | `full` | 63.22% ± 3.16% | **59.17% ± 3.72%** | 59.40% ± 3.80% | 0.5904 ± 0.0392 |
| **P2** | `cnn14` (PANNs AudioSet) | `masked` | `full` | **68.61% ± 1.07%** | **68.28% ± 2.36%** | **68.28% ± 2.31%** | **0.6819 ± 0.0227** |

- Audio-domain transfer learning (`P2`) outperforms from-scratch training (`S2`) by **+9.11 percentage points** on unseen speakers with negligible validation-to-test drop (`68.61% → 68.28%`).
- `P2` per-class test recall (3-seed mean): Happy **71.77%**, Neutral **68.86%**, Sad **51.97%**, Disgust **72.45%**, Anger **76.36%**.

### M³ED (5-Class Chinese TV Dialogues · 8-Config Ablation)

| Config | Architecture | Pooling | Finetune | Val UAR (3 seeds) | Selected Test UAR |
|---|---|---|---|---:|---:|
| Round 1 | `scratch` / `resnet18` | `mean` | `full` / `head` | 32.56%±1.42% / 31.38%±0.96% | 27.41%±3.16% / 26.59%±0.25% |
| **S1** | `scratch` | `mean` | `full` | **33.87% ± 1.06%** | **28.98% ± 1.47%** |
| **S2** | `scratch` | `masked` | `full` | 32.46% ± 1.24% | — |
| **S3** | `scratch_wide` | `masked` | `full` | 33.31% ± 0.70% | — |
| **R1** | `resnet18` (ImageNet) | `masked` | `head` | 29.86% ± 0.24% | — |
| **R2** | `resnet18` (ImageNet) | `mean` | `full` | 31.80% ± 1.26% | — |
| **R3** | `resnet18` (ImageNet) | `masked` | `full` | 32.21% ± 0.92% | — |
| **P1** | `cnn14` (PANNs) | `mean` | `full` | 33.90% ± 0.72% | — |
| **P2** | `cnn14` (PANNs) | `masked` | `full` | **33.94% ± 0.04%** | **28.28% ± 1.57%** |

![Round-2 Test Confusion Matrices](results/v2_confusion_matrices.png)

---

## 2. Audio Preprocessing & Leakage Checks

- **Features (`ser/audio.py`)**: 16 kHz mono PCM, min 0.25 s, center-cropped to max 3.0 s, 25 ms symmetric Hann window (400 samples), 10 ms hop (160 samples), 1024-pt FFT, 64 HTK Mel bins (0–8000 Hz), dB scaling, per-band z-score standardization fitted strictly on `train`, and right zero-padding to `(1, 64, 298)` with `valid_mask.npy`.
- **Leakage & Parity Verification**:
  - M³ED: Zero filename, PCM SHA-256, and TV-drama overlap across train/val/test (`results/cache_audit.json`, `results/corpus_provenance.json`); 25 raw WAV files matched elementwise against cached features (`results/wav_parity.json`).
  - CREMA-D: 6,170 WAV files verified against official Git LFS SHA-256; strictly disjoint 63 / 14 / 14 speaker splits (`results/crema_d_split.csv`, `results/crema_d_split.json`).

---

## 3. Running the Web Demo & Inference API

Large trained weight bundles (`handoff/final_crema_v2/`, `handoff/final_v2/`) and datasets are excluded from Git tracking. Place a weight bundle under `handoff/` (e.g., `handoff/final_crema_v2`), then install dependencies and start the server:

```bash
python -m venv .venv
# Windows: .\.venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

python -m ser.web --bundle handoff/final_crema_v2 --port 8765
```

Open `http://127.0.0.1:8765/`, click **Start recording** (or choose a `.wav` file), and inspect the Mel spectrogram alongside dual-model emotion probabilities (`scratch` + `cnn14`). Measured 4-thread CPU forward latency per 3 s spectrogram is **18.37 ms** (`scratch`) and **135.66 ms** (`cnn14`).

### Repository Layout
- `ser/`: Audio feature extraction (`audio.py`), models (`models.py`), inference API (`predictor.py`), web server & static assets (`web.py`, `web_assets/`), training & evaluation (`train_full.py`, `evaluate_runs.py`, `experiments.py`), CREMA-D cache builder (`build_crema_cache.py`), and plotting (`plot.py`).
- `slurm/`: Albator Slurm submission & array scripts (`submit_all.sh`, `train_ser_v2.sbatch`, `evaluate_ser_v2.sbatch`, `train_ser.sbatch`).
- `tests/`: Unit & integration tests (`python -m unittest discover -s tests -v`).
- `results/`: Ablation CSV/JSON reports, audit logs, and training/evaluation figures.
- `docs/`: Bilingual project chronicles and technical reports.

---

## 4. Team Contributions

- **Member A**: M³ED 5-class preprocessing, balanced 8-epoch cache generation, `valid_mask.npy`, and WAV parity verification.
- **Member B**: Training/evaluation pipelines, Albator GPU Slurm automation with preemption resume, 8-config M³ED ablation + CREMA-D cross-speaker experiments, visualization, and documentation.
- **Member C**: Public HTTPS web deployment, frontend integration, and live microphone acceptance testing *(in progress)*.
