# Beach bird detection | Deep learning experiments

**Computer vision portfolio by Hang Yang** · UNSW Master of Information Technology (Artificial Intelligence) · 2026

This project investigates how two pretrained object detectors and different image augmentation strategies affect the accuracy and speed of detecting birds in beach imagery. It is a portfolio of my deep learning experiments within a larger university group project.

I personally trained and evaluated the six model configurations on an AMD GPU. My experiments covered dataset preparation, training, validation, performance comparison and error analysis. The group also explored other approaches as part of the broader project.

![Accuracy and inference latency across six configurations](results.png)

## Results at a glance

| Metric | Result |
| --- | ---: |
| Images used (train / validation / test) | 342 / 73 / 240 |
| Test bird annotations | 1,518 |
| Training configurations | 6 |
| Epochs per configuration | 30 |
| Highest test AP50 | **76.35%** (Faster R-CNN A2) |
| YOLO AP50 improvement, A0 to A2 | **9.06 percentage points** |
| YOLO A2 mean inference latency | **11.93 ms/image** |

## Experimental design

- **Architectures:** YOLO11n (Ultralytics) and Faster R-CNN with ResNet50-FPN (Torchvision), fine-tuned from pretrained weights.
- **A0:** resize only. **A1:** horizontal flip, brightness and contrast adjustment. **A2:** A1 plus occasional blur and noise.
- **Training:** seed 42, image size 512 × 512, batch size 4, FP32; a fixed training and validation subset and the complete supplied test split.
- **Evaluation:** checkpoints selected using validation AP50:95. Operating thresholds selected using validation F1. Six frozen configurations evaluated on the same 240-image test split.
- **Tools:** Python, PyTorch, Torchvision, Ultralytics, NumPy, Pillow, Matplotlib; AMD Radeon RX 9060 XT with ROCm in WSL2.

### Held-out test results

| Model | Augmentation | AP50 | AP50:95 | F1 | Mean ms/image |
| --- | --- | ---: | ---: | ---: | ---: |
| YOLO11n | A0 | 54.78% | 23.91% | 56.53% | 11.97 |
| YOLO11n | A1 | 63.28% | 28.70% | 63.25% | 12.75 |
| YOLO11n | A2 | 63.83% | 29.75% | 64.11% | 11.93 |
| Faster R-CNN | A0 | 76.27% | 38.52% | 75.39% | 45.47 |
| Faster R-CNN | A1 | 73.78% | 36.98% | 73.70% | 45.20 |
| Faster R-CNN | A2 | 76.35% | 39.03% | 75.43% | 45.38 |

The YOLO A2 configuration improved over its resize-only baseline by 9.06 percentage points in AP50. Faster R-CNN A2 delivered the highest AP50, while YOLO A2 offered approximately 3.8× lower mean inference latency under the recorded conditions. This suggests a useful accuracy–speed trade-off for applications that need to process many images quickly.

## Learning curves

![Validation AP50 across 30 training epochs](learning_curves.png)

The six experiments use one random seed, so the measured differences are descriptive rather than statistical estimates. The test set contains only two images in its densest category (51+ birds), which limits interpretation of high-density performance. The AP calculation uses a single-class 101-point interpolation and up to 300 detections per image; it is a shared project evaluator rather than the complete COCO evaluation protocol. Latency is FP32, batch size 1, on the recorded AMD GPU and excludes disk decoding, model loading and rendering.

## Explore the results

| File | Contents |
| --- | --- |
| `test_results.csv` | Six test runs with accuracy, precision, recall, counting error and timing |
| `validation_comparison.csv` | Validation summary |
| `learning_curve_data.csv` | Recorded epoch-level training loss and validation metrics |
| `density_results.csv` | Metrics grouped by bird count per image |
| `analyse_results.py` | Standalone portfolio analysis and chart generation |

The analysis script was prepared with AI assistance for this portfolio and operates on the original recorded experiment exports. It is runnable without the training dataset, model weights or a GPU.

```bash
python -m pip install -r requirements.txt
python analyse_results.py
```

This regenerates the two charts and prints the best accuracy, fastest configuration and YOLO A0-to-A2 improvement.

## Training and evaluation source

The `bird_detection/` package contains my deep learning experiment implementation from the course project. It includes annotation checks and transforms (`data.py`), model setup (`models.py`), the training and checkpoint-resume loop (`engine.py`), the shared evaluation metrics (`metrics.py`), visualization and a command-line interface. The `tests/` directory contains synthetic-data correctness and training integration checks.

To run the training pipeline, use Python 3.11 or 3.12 with a compatible PyTorch/Torchvision installation. The following dependency file is for standard CPU/CUDA environments. For the original AMD WSL2 Ubuntu 24.04 environment, the corresponding ROCm 7.2.1 pins are supplied in `requirements-rocm.txt` and `constraints-rocm.txt`.

```bash
python -m pip install -r requirements-training.txt
python -m bird_detection --help
python -m unittest discover -s tests -v
```

Download the dataset from its original source and extract it to a directory containing `images/{train,val,test}` and `labels/{train,val,test}`. Use its accompanying source attribution and license information. The original dataset and model checkpoints are not distributed here. Training requires additional compute and downloads the pretrained weights from the upstream model providers.

Run the six configurations using the same sample limits and hyperparameters as the recorded experiments (adjust the device and data path for your system):

```bash
python -m bird_detection audit --data-dir /path/to/dataset
python -m bird_detection run-matrix --data-dir /path/to/dataset --output outputs --models yolo fasterrcnn --augmentations A0 A1 A2 --seeds 42 --limit-train 342 --limit-val 73 --epochs 30 --image-size 512 --batch-size 4 --device auto
python -m bird_detection evaluate-matrix --data-dir /path/to/dataset --output outputs --split test --device auto
```

Results from a new training run can vary with hardware and library versions. The CSVs above contain the original results, rather than a new training run.

## References and data

- Kai Liu, [Beach Bird Detection Dataset v1.0](https://www.kaggle.com/datasets/liugalhigh/beach-bird), Kaggle.
- [Ultralytics YOLO11](https://docs.ultralytics.com/models/yolo11/).
- Ren et al., [Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks](https://arxiv.org/abs/1506.01497).
- [Torchvision object detection fine-tuning tutorial](https://docs.pytorch.org/tutorials/intermediate/torchvision_tutorial.html).

The public portfolio uses aggregate experiment results. The original dataset contains third-party images with source-specific licensing terms.
