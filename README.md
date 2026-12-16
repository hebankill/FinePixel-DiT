# FinePixel-DiT

**Fine-grained satellite image time series reconstruction via a pixel-level multimodal diffusion Transformer


## Key Features

- **Pixel-Level Modeling:** Uses individual pixel tokens instead of conventional patch tokens (e.g., 4 × 4-pixel patches) to preserve fine spatial details.

- **Multimodal Fusion:** Employs axial attention to efficiently integrate optical and SAR time-series information.

- **Gap-Free Reconstruction:** Reconstructs complete optical satellite image time series from incomplete optical observations.

- **Cross-Regional Generalization:** A pretrained model that generalizes to previously unseen geographical regions without region-specific retraining or fine-tuning.

## Requirements

Install the required dependencies using:

```bash
pip install -r requirements.txt
```

## Data Preparation

To help users understand the expected data organization, we provide a subset of the dataset as an example. These sample data illustrate the directory structure and file organization required by FinePixel-DiT. 

Before running the code, please ensure that:

1. The required dataset is available locally.

2. Dataset paths and relevant parameters in the configuration files are correctly specified.

3. The training, evaluation, and inference configurations correspond to your local dataset organization.

The relevant configuration files are located in the `configs/` directory.

## Model Training

FinePixel-DiT supports distributed training using PyTorch `torchrun`.

Run the following commands from the project root directory.

### Single-GPU Training

```bash
torchrun --standalone --nproc_per_node=1 run_train_PASTIS.py ./configs/config_PASTIS_train.yaml --save_dir ./results/
```

### Multi-GPU Training (5 GPUs)

To accelerate training, you can use five GPUs:

```bash
torchrun --nproc_per_node=5 run_train_PASTIS.py ./configs/config_PASTIS_train.yaml --save_dir ./results/
```

The `--nproc_per_node` argument specifies the number of GPU processes used for distributed training.

### Training Outputs

After training, the results are automatically saved under the specified output directory. The directory structure is organized as follows:

```text
results/
└── 2026-10-08_HBK/
    ├── config.yaml
    ├── checkpoints/
    │   ├── Model_best.pth
    │   └── ...
    └── logs/
```

The main output files are:

- **`config.yaml`**: The complete configuration used during training, including the final effective settings. This file is required for subsequent evaluation and inference.

- **`checkpoints/Model_best.pth`**: The best model checkpoint saved during training.

- **`logs/`**: Training logs.

**Important:** Always use the `config.yaml` generated in the corresponding training output directory for evaluation and inference, rather than the original training configuration file.

## Model Evaluation

To evaluate the trained model on the simulated test dataset, run:

```bash
python run_eval.py ./results/2026-10-08_HBK/config.yaml SDT --test-data.test-config ./configs/config_PASTIS_test_simulation.yaml --checkpoint ./results/2026-10-08_HBK/checkpoints/Model_best.pth --inference_steps 1
```

Make sure to replace the paths to `config.yaml` and `Model_best.pth` with those corresponding to your trained model.

## Model Inference

To perform inference using a trained FinePixel-DiT model, run:

```bash
python run_Inference.py ./results/2026-10-08_HBK/config.yaml SDT --test-data.test-config ./configs/config_PASTIS_Inference.yaml --checkpoint ./results/2026-10-08_HBK/checkpoints/Model_best.pth --inference_steps 1
```

Similarly, update the configuration and checkpoint paths to match your trained model.
