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

Example table format:

| Region | Dice | IoU | Sensitivity | Specificity | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| WT | Add value | Add value | Add value | Add value | Add value | Add value | Add value |
| TC | Add value | Add value | Add value | Add value | Add value | Add value | Add value |
| ET | Add value | Add value | Add value | Add value | Add value | Add value | Add value |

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
