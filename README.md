# LGSegNet

Lightweight deep learning framework for 2D brain tumor segmentation from multimodal MRI slices. The project preprocesses BraTS-style MRI volumes into `.npy` slices, trains LGSegNet for multi-label tumor segmentation, and evaluates predictions with quantitative metrics and Grad-CAM based visual explanations.

> Add one short project banner or sample output image here.
>
> `![LGSegNet overview](assets/banner.png)`

## Overview

LGSegNet is designed for segmentation of three standard brain tumor regions:

- **WT**: Whole Tumor
- **TC**: Tumor Core
- **ET**: Enhancing Tumor

The model takes four MRI modalities as input:

- FLAIR
- T1
- T1CE
- T2

The main architecture is implemented in `Model.py` and contains:

- Lightweight encoder
- SSBlock based global context modeling
- Multi-scale context refinement
- Skip connection refinement
- Decoder with bilinear upsampling
- Three-channel segmentation output for WT, TC, and ET

## Architecture

> Add architecture diagram here.
>
> Recommended file path:
>
> `assets/architecture.png`
>
> Markdown:
>
> `![LGSegNet architecture](assets/architecture.png)`

## Results

> Add final quantitative results table image here.
>
> Recommended file path:
>
> `assets/results_table.png`
>
> Markdown:
>
> `![LGSegNet results](assets/results_table.png)`

### Quantitative Performance

| Model Variant | Phase | Label | Dice | Sensitivity | Specificity | Precision | Recall | F1 | AUC |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Proposed (LGSegNet) | Train | WT | 0.987 +/- 0.024 | 0.989 +/- 0.022 | 0.999 +/- 0.001 | 0.987 +/- 0.020 | 0.991 +/- 0.022 | 0.989 +/- 0.020 | 1.000 +/- 0.003 |
| Proposed (LGSegNet) | Train | TC | 0.985 +/- 0.050 | 0.986 +/- 0.031 | 1.000 +/- 0.001 | 0.986 +/- 0.049 | 0.989 +/- 0.030 | 0.987 +/- 0.039 | 1.000 +/- 0.002 |
| Proposed (LGSegNet) | Train | ET | 0.959 +/- 0.048 | 0.964 +/- 0.033 | 0.999 +/- 0.000 | 0.961 +/- 0.047 | 0.971 +/- 0.032 | 0.966 +/- 0.034 | 1.000 +/- 0.005 |
| Proposed (LGSegNet) | Train | AVG | 0.977 +/- 0.039 | 0.980 +/- 0.024 | 1.000 +/- 0.000 | 0.978 +/- 0.036 | 0.983 +/- 0.023 | 0.976 +/- 0.029 | 1.000 +/- 0.003 |
| Proposed (LGSegNet) | Val | WT | 0.959 +/- 0.015 | 0.946 +/- 0.006 | 0.999 +/- 0.000 | 0.973 +/- 0.014 | 0.948 +/- 0.006 | 0.961 +/- 0.007 | 0.992 +/- 0.002 |
| Proposed (LGSegNet) | Val | TC | 0.968 +/- 0.035 | 0.959 +/- 0.017 | 1.000 +/- 0.000 | 0.980 +/- 0.024 | 0.961 +/- 0.016 | 0.971 +/- 0.017 | 0.997 +/- 0.001 |
| Proposed (LGSegNet) | Val | ET | 0.941 +/- 0.035 | 0.950 +/- 0.023 | 1.000 +/- 0.000 | 0.939 +/- 0.032 | 0.956 +/- 0.021 | 0.947 +/- 0.021 | 0.997 +/- 0.001 |
| Proposed (LGSegNet) | Val | AVG | 0.956 +/- 0.028 | 0.952 +/- 0.015 | 1.000 +/- 0.000 | 0.973 +/- 0.022 | 0.955 +/- 0.014 | 0.960 +/- 0.015 | 0.995 +/- 0.001 |

## Visual Examples

> Add segmentation prediction examples here.
>
> Recommended file path:
>
> `assets/sample_predictions.png`
>
> Markdown:
>
> `![Sample predictions](assets/sample_predictions.png)`

> Add Grad-CAM or explainability examples here.
>
> Recommended file path:
>
> `assets/gradcam_examples.png`
>
> Markdown:
>
> `![Grad-CAM visualizations](assets/gradcam_examples.png)`

## Repository Structure

```text
.
|-- Model.py                # LGSegNet model architecture
|-- FinalTrainingFold.py    # Training script with K-Fold support and XAI outputs
|-- FinalTesting.py         # Evaluation script with metrics and visualizations
|-- data_progress.py        # BraTS preprocessing into .npy slices
|-- dataset.py              # PyTorch dataset for MRI slices and masks
|-- best_model.pth          # Optional trained checkpoint
`-- README.md
```

## Dataset

The preprocessing script expects a BraTS-style directory:

```text
BraTS2021_Training_Data/
|-- BraTS2021_00000/
|   |-- BraTS2021_00000_flair.nii
|   |-- BraTS2021_00000_t1.nii
|   |-- BraTS2021_00000_t1ce.nii
|   |-- BraTS2021_00000_t2.nii
|   `-- BraTS2021_00000_seg.nii
`-- ...
```

After preprocessing, the project creates:

```text
processed_data/
|-- trainImage/
|-- trainMask/
|-- testImage/
`-- testMask/
```

Each image slice is saved as a four-channel `.npy` file in this order:

```text
[FLAIR, T1, T1CE, T2]
```

Masks are converted into three binary targets:

- WT: labels 1, 2, and 4
- TC: labels 1 and 4
- ET: label 4

## Installation

Create a Python environment and install the main dependencies:

```bash
pip install torch torchvision numpy opencv-python scikit-image SimpleITK scikit-learn matplotlib seaborn tqdm
```

If you upload large checkpoints to GitHub, use Git LFS because `.pth` files can exceed GitHub's normal file size limit:

```bash
git lfs install
git lfs track "*.pth"
```

## Preprocess Data

Place the BraTS dataset folder in the project root, then run:

```bash
python data_progress.py --roi_height 192 --roi_width 192
```

This creates cropped and normalized `.npy` slices under `processed_data/`.

## Train

Run the default K-Fold training:

```bash
python FinalTrainingFold.py
```

Useful options:

```bash
python FinalTrainingFold.py \
  --img_paths_root processed_data/trainImage \
  --mask_paths_root processed_data/trainMask \
  --batch_size 16 \
  --end_epoch 60 \
  --kfold 5
```

Training outputs are saved under:

```text
results_LGSegNet-fold/
checkpoint_LGSegNet-fold/
```

## Test

Run evaluation with a trained checkpoint:

```bash
python FinalTesting.py \
  --model_path checkpoint_LGSegNet/LGSegNet_seg/best_model.pth \
  --save_visuals
```

Optional per-class thresholds:

```bash
python FinalTesting.py \
  --model_path checkpoint_LGSegNet/LGSegNet_seg/best_model.pth \
  --thresholds 0.5 0.5 0.7 \
  --save_visuals
```

Evaluation outputs include:

- JSON metrics
- CSV metrics
- Sample prediction visualizations
- Grad-CAM++ visualizations

## Metrics

The testing script reports:

- Dice
- IoU
- Sensitivity
- Specificity
- VOE
- RVD
- AUC
- Precision
- Recall
- F1-score

## Checkpoints

> Add checkpoint download link here if the model file is hosted externally.
>
> Example:
>
> `Download best_model.pth: [Google Drive / Zenodo / Hugging Face link here]`

For GitHub upload, large files such as `best_model.pth` should be tracked with Git LFS or hosted externally.

## Citation

If you use this repository in academic work, please cite it as:

```bibtex
@misc{lgsegnet,
  title = {LGSegNet: Lightweight Brain Tumor Segmentation Network},
  author = {Add author names here},
  year = {2026},
  note = {GitHub repository}
}
```

## License

> Add license information here.
>
> Example: MIT License, Apache-2.0, or research-only license.
