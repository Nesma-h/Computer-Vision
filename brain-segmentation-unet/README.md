# Brain MRI Segmentation Using U-Net

A deep learning-based Computer Vision project for binary brain MRI segmentation using PyTorch and U-Net with an ImageNet-pretrained ResNet34 encoder.

## Dataset

Dataset: JCBTD

https://huggingface.co/datasets/chehablab/JCBTD

The dataset contains 3,064 MRI image-mask pairs from 233 patients.

| Split | Images | Patients |
|---|---:|---:|
| Training | 2144 | 163 |
| Validation | 449 | 35 |
| Testing | 471 | 35 |
| Total | 3064 | 233 |

Patient-level splitting is performed using GroupShuffleSplit with random_state=42 to prevent patient overlap between splits.

## Model Configuration

| Parameter | Configuration |
|---|---|
| Architecture | U-Net |
| Encoder | ResNet34 |
| Pretrained Weights | ImageNet |
| Framework | PyTorch |
| Image Size | 256 x 256 |
| Batch Size | 8 |
| Completed Epochs | 30 |
| Optimizer | AdamW |
| Initial Learning Rate | 0.0001 |
| Loss Function | Dice + BCE |
| Prediction Threshold | 0.5 |

## Test Results

| Metric | Result |
|---|---:|
| Dice Coefficient | 78.10% |
| Intersection over Union | 68.41% |
| Test Samples | 471 |
| Unit Tests | 2 Passed |

Dice and IoU are calculated per image using a smoothing factor of 1.0, then averaged across the test set.

## Installation

```bash
pip install -r requirements.txt
```

Python 3.10 or 3.11 is recommended.

## Dataset Preparation

```bash
python download_dataset.py
python prepare_data.py
```

The preparation script creates patient-level training, validation and testing splits.

## Training

Training is optional if the trained checkpoint is available.

```bash
python train.py
```

## Evaluation

After downloading and preparing the dataset:

```bash
python evaluate.py
```

## Run Prediction

Use the existing trained model without retraining:

```bash
python predict.py --image path/to/mri.png --checkpoint outputs/best_model.pth
```

The prediction visualization is saved to:

`outputs/prediction.png`

## Training Curves

### Training and Validation Loss

![Loss Curve](outputs/loss_curve.png)

### Training and Validation Dice

![Dice Curve](outputs/dice_curve.png)

## Project Artifacts

- Trained model: outputs/best_model.pth
- Training history: outputs/history.csv
- Evaluation results: outputs/test/test_metrics.json

## Run Tests

```bash
python -m pytest -q
```

## Disclaimer

This project was developed for educational and academic purposes. It is not intended for clinical diagnosis or medical decision-making.

## License

MIT License. The dataset is subject to its own licensing and usage terms.
