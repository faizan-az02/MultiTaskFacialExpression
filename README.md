# CNN Pipeline Report

This report documents the convolutional neural network (CNN) pipeline implemented. It  **covers both models — VGG16 and ResNet50 — with results taken directly from the notebook outputs**.

## Data Preparation
- Each image pairs with `.npy` annotation files: landmarks (`*_lnd.npy`), expression (`*_exp.npy`), valence (`*_val.npy`), and arousal (`*_aro.npy`).
- Train/validation split via `train_test_split` with **test_size=0.30**.

## Model Architectures
### VGG16-based model
- Backbone: **VGG16** (`include_top=False`, likely ImageNet initialization).
- Heads: Flatten/Pooling → Dense + **ReLU** + **Dropout** → **three outputs**: classification (softmax), valence (linear), arousal (linear).
### ResNet50-based model
- Backbone: **ResNet50** (`include_top=False`, likely ImageNet initialization).
- Heads: Flatten/GlobalPooling → Dense + **ReLU** + **Dropout** → **three outputs**: classification (softmax), valence (linear), arousal (linear).

## Training Setup
- **Optimizer:** Adam (`learning_rate=0.0001`).
- **Losses:** Multi-output — categorical cross-entropy (expression), MSE (valence), MSE (arousal).
- **Epochs:** 20
- **Batch size:** 4

## Results
The table below reports **best** values observed during training (and the last-epoch values in parentheses).

| Model | Val Acc (expr) | Val Loss | Valence MSE | Arousal MSE |
|---|---:|---:|---:|---:|
| VGG16 | 36.50% (last: 30.50%) | 2.1428 (last: 2.1428) | 0.1850 (last: 0.1889) | 0.1299 (last: 0.1300) |
| ResNet50 | 15.33% (last: 15.17%) | 2.4333 (last: 2.4462) | 0.2070 (last: 0.2087) | 0.1415 (last: 0.1500) |

> Notes: Metrics are parsed from the saved notebook logs (Keras training output). If you re-run the notebook, numbers may vary due to randomness and training dynamics.

## Artifacts
- Training histories (loss/accuracy curves) available within the session when executed.
