# Chrysanthemum Adaptive Restoration

Reference implementation of an image-adaptive restoration framework for
geographical-origin traceability of *Chrysanthemum morifolium*.

The pipeline contains four parts:

1. DTI: distortion-type identification.
2. IDLA: image-level distortion-level assessment.
3. PDLA: block-level distortion-level assessment.
4. RN: U-Net restoration with FiLM, frequency enhancement, residual
   compensation, and block-wise adaptive exit.

## Repository layout

```text
src/
  generate_distortions.py       Generate motion-blur and overexposure images
  precompute_labels.py          Generate 8x8 block-level SSIM labels
  split_origin_data.py          Build origin-traceability CSV splits
  train_dti.py                  Train DTI
  train_idla.py                 Train IDLA
  train_pdla.py                 Train PDLA
  train_restoration.py          Train RN
  train_origin_classifier.py    Train the Swin-Tiny origin classifier
  evaluate_origin.py            Evaluate origin-traceability metrics
  infer_restoration.py          Run restoration inference
  infer_tiled.py                Native-resolution tiled inference
  evaluate_restoration.py       Evaluate PSNR, SSIM, and adaptive-exit cost
  utils/                        Datasets and loss utilities
```

## Data layout

The public release does not contain datasets. Set `CHRYS_DATA_ROOT` or pass the
corresponding CLI option.

```text
data/
  clean/
    class_name/
      image.jpg
  distorted/
    blur/
      level_1/class_name/image.jpg
      level_2/class_name/image.jpg
      level_3/class_name/image.jpg
      level_4/class_name/image.jpg
    overexposure/
      level_1/class_name/image.jpg
      level_2/class_name/image.jpg
      level_3/class_name/image.jpg
      level_4/class_name/image.jpg
```

The directory names `level_1` through `level_4` directly correspond to Levels 1
through 4 in the paper.
All user-facing and reported levels use this 1–4 convention; zero-based indices
exist only internally where required by PyTorch classification losses.

Generated labels, restored images, CSV splits, and metrics are written under
`outputs/` by default.

## Environment

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Windows PowerShell activation:

```powershell
.\.venv\Scripts\Activate.ps1
```

## Reproduce the data pipeline

```bash
python src/generate_distortions.py
python src/precompute_labels.py --task both
python src/split_origin_data.py
```

## Train the proposed modules

```bash
python src/train_dti.py
python src/train_idla.py --tasks blur overexposure

for task in blur overexposure; do
  for level in 1 2 3 4; do
    python src/train_pdla.py --task "$task" --level "$level"
    python src/train_restoration.py --task "$task" --level "$level"
  done
done

python src/train_origin_classifier.py
```

## Path configuration

All defaults are defined in `src/config.py`. The following environment
variables can override them:

- `CHRYS_DATA_ROOT`
- `CHRYS_CLEAN_ROOT`
- `CHRYS_DISTORTED_ROOT`
- `CHRYS_OUTPUT_ROOT`
- `CHRYS_RESTORED_ROOT`
- `CHRYS_RESULT_ROOT`
- `CHRYS_CSV_ROOT`
