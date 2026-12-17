import argparse
import json
import os
import numpy as np
import random
import time
import torch
import torch.nn as nn
import torch.optim as optim

from models.smp import *
from models.torchvision_transferlearning import *
from models import get_transferlearning_model_f
from datasets import *
from SOTAs.SMP.emmental.models import *

def prepare_model(model):
    model.train()
    model.optimizer = optim.Adam(model.parameters(), lr=0.001, betas=(0.9,0.999), weight_decay=1e-3)
    model.loss = nn.CrossEntropyLoss()
    #model.freeze() # <-- Remove to fully train / fine tune

def resolve_checkpoint_path(model_name, dataset_name, model_path):
    """
    Devuelve la ruta del checkpoint de finetune.py a pasar como checkpoint_path a
    get_transferlearning_model_f(...)(...), o None si hay que usar los pesos de
    torchvision directamente (imagenet1k). Los pesos NO se cargan aquí: el propio
    constructor del modelo (SOTAs.SMP.emmental.models) los aplica antes de envolver el
    modelo en PruningModel/FCPrune, que es el único momento en que los nombres/formas de
    las capas siguen coincidiendo con el checkpoint plano guardado por finetune.py.
    """
    if dataset_name == 'imagenet1k':
        print(f"  -> imagenet1k: usando pesos preentrenados de torchvision directamente.")
        return None
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"No se encontró el checkpoint en '{model_path}'. "
            f"Ejecuta primero: python finetune.py --model_name {model_name} --dataset_name {dataset_name}"
        )
    print(f"  -> Cargando pesos fine-tuned desde '{model_path}'")
    return model_path

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default='cifar100', help='Dataset name.')
    parser.add_argument('--model', type=str, default='resnet18', help='Model name.')
    parser.add_argument('--mask_lr', type=float, default=1e-4, help='Learning rate de mask_scores.')
    args = parser.parse_args()
    dataset_name = args.dataset
    model_name = args.model

    # Setting seeds for reproducibility
    seed = 0
    random.seed(seed)
    np.random.seed(seed)
    torch.random.manual_seed(seed)

    train_data, test_data, num_classes = get_dataset_f(dataset_name)(batch_size=64, size=224)
    model_path = f"./weights/{model_name}_{dataset_name}.pth"
    checkpoint_path = resolve_checkpoint_path(model_name, dataset_name, model_path)
    print(f"{model_name} for {dataset_name} SMP (starting from finetuned weights).")
    epochs = 50

    if True: # Test
        print(f"Original Model accuracy:", end=" ")
        model = get_transferlearning_model_f(model_name)(num_classes=num_classes, checkpoint_path=checkpoint_path)
        prepare_model(model)
        model.eval()
        model.evaluate_f(test_data)

    for p in [0.5, 0.75, 0.85, 0.9, 0.95]:
        ratio = p
        model = get_transferlearning_model_f(model_name)(num_classes=num_classes, checkpoint_path=checkpoint_path)
        prepare_model(model)
        convert_to_smp(model)
        device = torch.device("cuda:0")
        model.to(device)
        trainer = SMPTrainer(model, ratio)
        trainer.args.mask_scores_learning_rate = args.mask_lr
        mode_time = time.perf_counter()
        best_acc = trainer.train(train_data, epochs, val_loader=test_data)
        apply_pruning_smp(model)
        final_sparsity = model.check_pruning_rate()
        print(f"Pruning {final_sparsity*100:.1f}% with SMP ({best_acc:.3f}% during train):", end=" ", flush=True)
        final_accuracy = model.evaluate_f(test_data)
        mode_time = time.perf_counter() - mode_time
        record = {
            "mode": "smp_afterfinetune",
            "model_name": model_name,
            "dataset_name": dataset_name,
            "ratio": ratio,
            "best_acc_during_train": best_acc,
            "final_accuracy": final_accuracy,
            "final_sparsity_ratio": final_sparsity,
            "mode_time": mode_time,
        }
        with open("sota.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
