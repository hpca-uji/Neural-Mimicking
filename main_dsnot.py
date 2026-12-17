import argparse
import os
import json
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from models.dsnot_pruning import prune_DSnoT
from models.torchvision_transferlearning import *
from models import get_transferlearning_model_f
from datasets import *

def prepare_model(model):
    model.train()
    model.optimizer = optim.Adam(model.parameters(), lr=0.001, betas=(0.9,0.999), weight_decay=1e-3)
    model.loss = nn.CrossEntropyLoss()

def load_finetuned_weights(model, model_name, dataset_name):
    if dataset_name == 'imagenet1k':
        print(f"  -> imagenet1k: usando pesos preentrenados de torchvision directamente.")
        return
    path = f"weights/{model_name}_{dataset_name}.pth"
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"No se encontró el checkpoint en '{path}'. "
            f"Ejecuta primero: python finetune.py --model_name {model_name} --dataset_name {dataset_name}"
        )
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'], strict=False)
    acc = checkpoint.get('accuracy', None)
    if acc is not None:
        print(f"  -> Pesos fine-tuned cargados desde '{path}' (accuracy: {acc:.4f})")
    else:
        print(f"  -> Pesos fine-tuned cargados desde '{path}'")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default='cifar100', help='Dataset name.')
    parser.add_argument('--model', type=str, default='resnet50', help='Model name.')
    parser.add_argument('--nsamples', type=int, default=2000, help='Number of calibration samples.')
    parser.add_argument("--initial_method", type=str, default="wanda", choices=["wanda", "sparsegpt", "magnitude"])
    parser.add_argument('--max_cycle_time', type=int, default=10000, help='Max cycle time.')
    parser.add_argument('--update_threshold', type=float, default=0.1, help='update threshold.')
    parser.add_argument('--pow_of_var_regrowing', type=float, default=2, help='The power of variance.')
    parser.add_argument('--without_same_sign', type=str, default="False", choices=["True", "False"], help="without same sign")

    args = parser.parse_args()
    dataset_name = args.dataset
    model_name = args.model

    # Setting seeds for reproducibility
    seed = 0
    np.random.seed(seed)
    torch.random.manual_seed(seed)

    train_data, test_data, num_classes = get_dataset_f(dataset_name)(batch_size=64, size=224)
    model = get_transferlearning_model_f(model_name)(num_classes=num_classes)
    prepare_model(model)
    load_finetuned_weights(model, model_name, dataset_name)
    print(f"{model_name} for {dataset_name} DSnoT.")

    if True: # Test
        print(f"Fine-tuned Model accuracy:", end=" ")
        model.eval()
        model.evaluate_f(test_data)

    for p in [0.5, 0.75, 0.85, 0.9, 0.95]:
        args.sparsity_ratio = p
        model = get_transferlearning_model_f(model_name)(num_classes=num_classes)
        prepare_model(model)
        load_finetuned_weights(model, model_name, dataset_name)
        device = torch.device("cuda:0")
        model.to(device)
        model.eval()
        mode_time = time.perf_counter()
        prune_DSnoT(args, model, train_data, device)
        final_sparsity = model.check_pruning_rate()
        print(f"Pruning {final_sparsity*100:.1f}% with DSnoT:", end=" ")
        final_accuracy = model.evaluate_f(test_data)
        mode_time = time.perf_counter() - mode_time
        record = {
            "mode": "dsnot",
            "model_name": model_name,
            "dataset_name": dataset_name,
            "nsamples": args.nsamples,
            "initial_method": args.initial_method,
            "sparsity_ratio": args.sparsity_ratio,
            "final_accuracy": final_accuracy,
            "final_sparsity_ratio": final_sparsity,
            "mode_time": mode_time,
        }
        with open("sota.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

