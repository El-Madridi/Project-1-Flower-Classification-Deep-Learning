# Flower Classification Using Deep Learning

Final Project 01 | Petals to the Metal | 104 classes

## Results

| Model | Test accuracy | Macro F1 |
|---|---:|---:|
| Custom CNN | 78.987% | 76.632% |
| VGG16 | 87.85% | 85.46% |
| ResNet50 | 92.16% | 91.87% |
| GoogLeNet | 86.72% | 85.37% |
| CNN Ensemble | 92.00% | 91.67% |
| Qwen-VL (zero-shot) | 35.345% | 29.611% |

23 CNN experiments, 216 epochs (281.03 minutes). The original 20 runs and 186 epochs were followed by three fine-tuning extensions of 10 epochs each. The follow-up test evaluation occurred after initial test exposure; it is not a new untouched test. Seed 42; 224 x 224 images; 10,198 training, 2,550 validation, 3,712 test images. Five exact cross-split duplicates excluded from the original pool. Selection uses validation data only.

## Environment

Original CNN environment: Windows, Python 3.11.9, RTX 2050 4 GiB, PyTorch 2.6.0+cu124, torchvision 0.21.0+cu124. Keep the working environment unchanged. For a new compatible Windows environment only:

```powershell
py -3.11 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
& .\.venv\Scripts\python.exe -m ipykernel install --user --name flowers-fp1 --display-name "Flowers FP1"
```

Core requirements use versions from the supplied environment snapshot; fresh installation has not been tested. The lock file should be exported from the actual environment and is a provenance snapshot, not a portable installer. Optional Qwen dependencies are separate.

## Data and artifacts

Dataset: https://drive.google.com/drive/folders/1sP-dbbxmPKFSSk3aOuZtF3wMkvRsZz3e?usp=sharing

Place the supplied data under `data/`. Preserve `cache/` (arrays and metadata), `artifacts/` (split.json, class_to_idx.json, runs, predictions, figures, Qwen records and logs) together. Cache fingerprints include file modification times; extraction or copying can change them. Stop on a fingerprint mismatch; do not force regeneration against existing trained artifacts. Fresh deduplicated split regeneration has not been fully verified. The shared helper now refuses to rebuild a missing or mismatched cache over existing artifacts. Restore the original cache and data; do not bypass the fingerprint check.

## Execution order

Run `python preflight.py` from the completed project root using the existing kernel environment. This checks structure, not weight correctness. Restart the kernel between notebooks.

| Notebook | Purpose |
|---|---|
| 01_Data_Preparation | Data audit and fixed split |
| 02_Custom_CNN | Five experiments, 30 epochs each; reuse completed runs |
| 03_Pretrained_CNNs | Fifteen original runs plus three fine-tuning extensions; reuse completed runs |
| 04_Qwen_VL | Recalculate metrics from saved predictions; no model loading |
| 05_Ensemble_and_Evaluation | Final evaluation and error analysis; RECOMPUTE_CNN=True in the supplied notebook recomputes CNN predictions without training; set False to reuse saved predictions |
| 06_Inference | CNN demo and optional external images in my_images/ |

Keep debug switches disabled. Do not reduce epochs or overwrite completed runs. For fresh CNN evaluation, back up artifacts before setting RECOMPUTE_CNN=True. Cached label alignment does not independently establish within-class image identity.

## Qwen provenance

Qwen/Qwen2-VL-2B-Instruct, zero-shot, 4-bit NF4 double quantization, greedy decoding, batch 1. Three prompts compared on 507 validation images covering all 104 classes; constrained_lines selected. Invalid labels count as incorrect. 2,191 predictions generated on RTX 2050 and 1,521 on Colab Tesla T4 after Windows Application Control blocked the unsigned CUDA library. All 3,712 indices present exactly once. Preserve merged JSONL, Colab predictions, environment and merge audit. Devices processed different class distributions; timing is not a controlled benchmark. Combined recorded latency 562.54 ms/image; CNN timing is forward-only and ensemble timing estimated. Notebook 04 audits saved results rather than implementing fresh Qwen inference. New Qwen inference requires a compatible GPU environment and original generation protocol. No adapters trained.

## Submission

The final technical report is supplied as `Technical_Report.pdf`; report-generation scripts are not part of this delivery.

Include executed notebooks 01–06, common.py, preflight.py, README, requirements files, Technical_Report.pdf, all best and per-epoch checkpoints (or accessible links), logs, figures, saved predictions and split metadata. Provide access to exact data/cache if not included. Keep my_images/ if needed for demo. Exclude .venv, __pycache__, temporary ZIP exports and redundant backups from delivery; retain local backups. Do not include credentials. External demo images have no verified ground truth; no external accuracy claimed.

The supplied Notebook 06 mentions an optional 04a notebook which is not included; it is not needed for the saved-results workflow. GPU is required by the supplied preflight and inference notebook. The mixed-device Qwen results are the current release; a fresh single-device evaluation requires updating the audit and report.
