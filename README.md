# OAPB-Net

Minimal reproducible implementation of **OAPB-Net (Occlusion-Aware Pseudorange Bias Network)** for GNSS pseudorange bias compensation and weighted least-squares positioning.

## What is included

- KLT preprocessing from raw observations, labels, and ground truth
- OAPB-Net model definition
- Supervised training with:
  - bias regression loss
  - heteroscedastic negative log-likelihood loss
  - positioning loss
- Evaluation scripts that export:
  - `pos_errs.csv`
  - `per_satellite_residuals.csv`
  - `weight_bias_outputs.csv`
  - `position_summary.csv`

## Repository layout

```text
OAPB-Net/
  oapb_net/
    data.py
    geometry.py
    model.py
  scripts/
    prepare_klt.py
    train.py
    evaluate.py
    plot_results.py
  KLTDataset/
    config/
    label/
  requirements.txt
  README.md
```

## Dataset expectation

This repository is organized so that the dataset can live **inside the repo** by default:

```text
OAPB-Net/
  KLTDataset/
    config/
    label/
    data/        <- add official KLT raw data here
```

The repository already includes:

- the subset of `config/*.json` files used in the paper
- the custom occlusion label JSON files required by OAPB-Net
- `gt.csv` / `gts_rot.csv` files inside the corresponding label folders

You still need to add the **official KLT raw data** under:

```text
KLTDataset/
  config/
  label/
  data/
```

The default split follows the paper:

- Train: `0610_klt3_404`, `1109_klt3_666`, `1116_klt3_649`
- Test: `0610_klt1_203`, `0610_klt2_209`, `1109_klt1_421`, `1109_klt2_294`, `1109_klt2_301`, `1116_klt1_184`, `1116_klt2_169`

## Installation

Create a clean environment, then install dependencies:

```bash
pip install -r requirements.txt
```

> Note  
> The preprocessing and WLS positioning steps rely on `tasgnss`. Please install the same `tasgnss` and `pyrtklib` versions used in your GNSS environment before running the scripts.

Tested environment:

- Python `3.11`
- `numpy==2.4.4`
- `torch==2.11.0`
- `pymap3d==3.2.0`
- `matplotlib==3.10.8`
- `tqdm==4.67.3`

## Reproducibility pipeline

### 1. Build preprocess bundles

```bash
python scripts/prepare_klt.py --dataset-root /path/to/KLTDataset --output-root outputs --split all
```

If you place the dataset at the default location `OAPB-Net/KLTDataset`, you can simply run:

```bash
python scripts/prepare_klt.py --output-root outputs --split all
```

This generates:

- `outputs/preprocess_train/preprocess.pkl`
- `outputs/preprocess_test/preprocess.pkl`

### 2. Train OAPB-Net

```bash
python scripts/train.py \
  --train-pkl outputs/preprocess_train/preprocess.pkl \
  --output-dir outputs/oapb_net \
  --device cuda \
  --epochs 60 \
  --lambda-bias 1.0 \
  --lambda-nll 0.2 \
  --lambda-pos 0.1
```

The final checkpoint is saved as:

```text
outputs/oapb_net/<timestamp>/oapb_net_model.pth
```

### 3. Evaluate on the test split

```bash
python scripts/evaluate.py \
  --test-pkl outputs/preprocess_test/preprocess.pkl \
  --checkpoint outputs/oapb_net/<timestamp>/oapb_net_model.pth \
  --output-dir outputs/oapb_net_eval \
  --device cuda
```

### 4. Plot minimal evaluation figures

```bash
python scripts/plot_results.py \
  --eval-dir outputs/oapb_net_eval
```

This generates:

- `position_error_cdf`
- `position_error_boxplot`
- `pseudorange_residual_boxplot`
- `summary.csv`

## Input features

For each satellite, OAPB-Net uses a 12-D feature vector:

1. `SNR`
2. elevation
3. azimuth
4. initial equal-WLS pseudorange residual
5. system one-hot (5-D)
6. occlusion one-hot (3-D)

## Model outputs

The network predicts:

- non-negative pseudorange bias
- non-negative observation variance

The WLS weight is obtained from the predicted variance:

```math
w_i = \frac{1}{1 + \hat{\sigma}_i^2}
```

## Notes for open-source release

Recommended items before publishing to GitHub:

- add a `LICENSE`
- upload a pretrained checkpoint for the main paper model
- include one small example command block for CPU and one for GPU
- clearly describe how the occlusion labels are generated
- keep only custom labels in the repository; do not bundle official raw KLT data
- add one figure that shows the pipeline: `raw KLT -> preprocess.pkl -> train -> evaluate`
