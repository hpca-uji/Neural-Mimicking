# Neural-Mimicking: One-Shot Prune-and-Mimic for Accuracy Recovery in Transfer Learning

Official code of the paper published in *Neurocomputing*: <https://doi.org/10.1016/j.neucom.2026.135939>

Neural-Mimicking prunes a pretrained model in one shot and adjusts the surviving weights of each layer so that the pruned layer mimics the responses of the dense one on a small calibration set. This repository contains the method, the pruning criteria, the solvers, the data loaders and the scripts for all the experiments, including the DSnoT, SMP and SemCKD baselines.

## Citation

If you use this code, please cite:

> Jose I. Mestre, Wenhao Hu, Manuel F. Dolz, José Cano. "Neural-Mimicking: One-Shot Prune-and-Mimic for Accuracy Recovery in Transfer Learning". *Neurocomputing*, vol. 716, 135939, 2027. <https://doi.org/10.1016/j.neucom.2026.135939>

```bibtex
@article{mestre2027neuralmimicking,
  title   = {Neural-Mimicking: One-Shot Prune-and-Mimic for Accuracy Recovery in Transfer Learning},
  author  = {Mestre, Jose I. and Hu, Wenhao and Dolz, Manuel F. and Cano, Jos{\'e}},
  journal = {Neurocomputing},
  volume  = {716},
  pages   = {135939},
  year    = {2027},
  issn    = {0925-2312},
  doi     = {10.1016/j.neucom.2026.135939}
}
```

To cite this software, use the "Cite this repository" button on GitHub, which reads [`CITATION.cff`](CITATION.cff).

## Requirements

```bash
pip install -r requirements.txt
```

The DSnoT, SMP and SemCKD scripts require a CUDA GPU. The remaining scripts use one if available.

## Datasets

Datasets are read from the folder given by the `DATA_DIR` environment variable (default: `./data`):

```bash
export DATA_DIR=/path/to/datasets
```

Download them from their official sources and arrange them as follows:

```
DATA_DIR/
├── cifar-100-python/            # extracted CIFAR-100 (python version)
├── imagenette2/{train,val}/<class>/
├── tiny-imagenet-200/
│   ├── train/<class>/images/
│   └── val/<class>/images/      # see note below
└── imagenet1k/
    ├── ILSVRC2012_devkit_t12.tar.gz
    ├── train/<class>/
    └── val/<class>/
```

Tiny ImageNet ships all its validation images in a single folder. Move them into one folder per class, following `val/val_annotations.txt`, and delete the empty `val/images` folder. ImageNet-1k requires registration at [image-net.org](https://image-net.org).

## Repository structure

| Path | Content |
|---|---|
| `neural_mimic.py` | Neural-Mimicking |
| `solvers.py` | Masked least-squares solvers: `l-bfgs`, `sgd`, `svd`, `rrqr` |
| `pruning.py` | Pruning criteria (`l1`, `random`, `l-obs`, `neural_relief`) and sparsity masks |
| `utils.py` | Training loop, evaluation, schedulers, calibration set size |
| `datasets/` | Data loaders |
| `models/` | Pretrained torchvision models, plus the SMP and DSnoT implementations |
| `SOTAs/` | Code of the DSnoT, SMP and SemCKD baselines |
| `main*.py` | Experiments (see below) |

## Running the experiments

The paper uses the models `resnet50`, `squeezenet` and `vit`, the datasets `cifar100`, `imagenette`, `tiny_imagenet` and `imagenet1k`, and the pruning ratios 0.5, 0.75, 0.85, 0.9 and 0.95. Unless set explicitly, the optimizer, learning rate and number of epochs are chosen for each model and dataset by `best_hyperparameters` in `main.py`.

Run every script from the root of the repository. Each one appends its results to a `.jsonl` file in the current directory.

### Fine-tuning of the dense models

Saves `weights/MODEL_DATASET.pth`. **Run it first**: pruning after fine-tuning, DSnoT, SemCKD and SMP after fine-tuning load this checkpoint for every dataset except `imagenet1k`, where the torchvision weights are used.

```bash
python main_finetune.py --model_name resnet50 --dataset_name cifar100
```

### Pruning before fine-tuning

Prune the ImageNet-1k model with Neural-Mimicking once, saving `weights/MODEL_ratioRATIO.pth`, and then fine-tune it on each target dataset:

```bash
python main_ablation_save.py --mode nm --model_name resnet50 --dataset_name imagenet1k --ratio 0.9
python main_preprune_finetune.py --model_name resnet50 --dataset_name cifar100 --ratio 0.9
```

Baseline with L1 pruning followed by fine-tuning:

```bash
python main_prune_finetune.py --model_name resnet50 --dataset_name cifar100 --ratio 0.9
```

`main.py` prunes and fine-tunes in a single run, with (`--mode nm`) or without (`--mode baseline_ft`) Neural-Mimicking:

```bash
python main.py --mode nm --model_name vit --dataset_name cifar100 --ratio 0.9
```

### Pruning after fine-tuning

```bash
python main_prefinetune_prune.py --mode nm --model_name resnet50 --dataset_name cifar100 --ratio 0.9
```

### Ablation studies

Neural-Mimicking without any later fine-tuning:

```bash
# Pruning criterion: l1 (default), random, l-obs, neural_relief
python main_without_finetuning.py --mode nm --model_name resnet50 --dataset_name imagenet1k --ratio 0.9 --criterion random

# Solver: l-bfgs (default), sgd, svd, rrqr
python main_without_finetuning.py --mode nm --model_name resnet50 --dataset_name imagenet1k --ratio 0.9 --solver svd

# Calibration set size factor (default: 10)
python main_without_finetuning.py --mode nm --model_name resnet50 --dataset_name imagenet1k --ratio 0.9 --alpha_muestras 5

# Single stream
python main_without_finetuning.py --mode nm --model_name resnet50 --dataset_name imagenet1k --ratio 0.9 --single_stream true
```

Use `--mode prune_only` to measure pruning without recovery, and `--jsonl FILE` to choose the output file.

### State-of-the-art baselines

Each script goes through all the pruning ratios and writes to `sota.jsonl`:

```bash
python main_dsnot.py --model resnet50 --dataset cifar100
python main_semckd.py --model resnet50 --dataset cifar100
python main_smp.py --model resnet50 --dataset cifar100                # from ImageNet-1k weights
python main_smp_afterfinetune.py --model resnet50 --dataset cifar100  # from fine-tuned weights
```

## License

This code is released under the [MIT License](LICENSE).
