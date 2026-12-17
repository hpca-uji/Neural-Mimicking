import json
import os
import time
import numpy as np
import random as rd
import argparse
import torch
import torch.nn as nn
import torch.optim as optim

from models.smp import *
from models.torchvision_transferlearning import *
from models import get_transferlearning_model_f
from datasets import *
from SOTAs.SemCKD import train_student
# Este import sobrescribe get_transferlearning_model_f con la versión de SOTAs/SemCKD:
# los modelos "planos" de models/torchvision_transferlearning.py no tienen fc_layers,
# que es lo que model.prune()/model.apply_pruning() (PruningModel de SemCKD) necesitan.
from SOTAs.SemCKD.models import *

from main import best_hyperparameters


def parse_option():
    parser = argparse.ArgumentParser('argument for training')

    # basic
    parser.add_argument('--batch_size', type=int, default=64, help='batch_size')
    parser.add_argument('--num_workers', type=int, default=8, help='num of workers to use')
    parser.add_argument('--epochs', type=int, default=50, help='number of training epochs')
    parser.add_argument('--gpu_id', type=str, default='1', help='id(s) for CUDA_VISIBLE_DEVICES')
    parser.add_argument('--dataset', type=str, default='cifar100', help='dataset')
    parser.add_argument('--model', type=str, default='squeezenet', help='model')

    # Optimizador de entrenamiento: best_hyperparameters (main2.py) resuelve optimizer/lr/
    # epochs según la combinación modelo+dataset si no se pasan explícitamente por CLI.
    parser.add_argument('--optimizer', type=str, default='adam', choices=['adam', 'adamw', 'sgd'])
    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate de entrenamiento')

    # distillation
    parser.add_argument('--distill', type=str, default='semckd', choices=['semckd'])
    parser.add_argument('-r', '--gamma', type=float, default=1.0, help='weight for classification')
    parser.add_argument('-a', '--alpha', type=float, default=1.0, help='weight balance for KD')
    # Ec. 3 del paper de SemCKD: L_total = sum(L_KD) + beta * L_FMD, con beta=400. Con
    # beta=0 la pérdida de destilación cross-layer (el método en sí) no aporta nada.
    parser.add_argument('-b', '--beta', type=float, default=0.0, help='weight balance for other losses')

    # KL distillation
    parser.add_argument('--kd_T', type=float, default=4, help='temperature for KD distillation')

    parser.add_argument('--simple', action='store_true', help='Use the simplified version')
    parser.add_argument('--p_ratio', type=float, default=0.1)
    parser.add_argument('--seed', type=int, default=42, help='seed')

    args = parser.parse_args()
                                                                                                                                             
    return args

def prepare_model(model):
    model.train()
    model.optimizer = optim.Adam(model.parameters(), lr=0.001, betas=(0.9,0.999), weight_decay=1e-3)
    model.loss = nn.CrossEntropyLoss()

def resolve_checkpoint_path(model_name, dataset_name, model_path):
    """
    Devuelve la ruta del checkpoint de finetune.py a pasar como checkpoint_path a
    get_transferlearning_model_f(...)(...), o None si hay que usar los pesos de
    torchvision directamente (imagenet1k). Los pesos NO se cargan aquí: el propio
    constructor del modelo (SOTAs.SemCKD.models) los aplica antes de envolver el modelo
    en PruningModel/FCPrune, que es el único momento en que los nombres/formas de las
    capas siguen coincidiendo con el checkpoint plano guardado por finetune.py.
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
    # Setting seeds for reproducibility
    seed = 0
    rd.seed(seed)
    np.random.seed(seed)
    torch.random.manual_seed(seed)
    
    args = parse_option()
    dataset_name = args.dataset
    model_name = args.model
    args.simple = True
    args.patience = 5

    # best_hyperparameters (main2.py) resuelve optimizer/lr/epochs según modelo+dataset
    args.model_name = model_name
    args.dataset_name = dataset_name
    args = best_hyperparameters(args)

    train_data, test_data, num_classes = get_dataset_f(dataset_name)(batch_size=64, size=224)
    print(f"SemCKD {model_name} for {dataset_name}.")
    model_path = f"./weights/{model_name}_{dataset_name}.pth"
    checkpoint_path = resolve_checkpoint_path(model_name, dataset_name, model_path)

    if True: # Test
        print(f"Original Model accuracy:", end=" ")
        model_s = get_transferlearning_model_f(model_name)(num_classes=num_classes, checkpoint_path=checkpoint_path)
        prepare_model(model_s)
        model_s.eval()
        model_s.evaluate_f(test_data)

    for p in [0.5, 0.75, 0.85, 0.9, 0.95]:
        ratio = p
        model_s = get_transferlearning_model_f(model_name)(num_classes=num_classes, checkpoint_path=checkpoint_path)
        prepare_model(model_s)
        model_t = get_transferlearning_model_f(model_name)(num_classes=num_classes, checkpoint_path=checkpoint_path)
        prepare_model(model_t)
        mode_time = time.perf_counter()
        model_s.prune(l1, rate=ratio)

        model_s, best_acc = train_student.semckd_api(args, model_t, model_s, train_data, test_data)
        model_s.apply_pruning()
        final_sparsity = model_s.check_pruning_rate()
        print(f"Pruning {final_sparsity*100:.1f}% with SemCKD ({best_acc:.3f}% during train):", end=" ")
        final_accuracy = model_s.evaluate_f(test_data)
        mode_time = time.perf_counter() - mode_time
        record = {
            "mode": "semckd",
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


