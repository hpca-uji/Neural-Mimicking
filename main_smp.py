import argparse
import json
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
# Sobrescribe get_transferlearning_model_f con la versión de SOTAs/SMP: los modelos
# "planos" de models/torchvision_transferlearning.py no tienen fc_layers, que es lo
# que convert_to_smp/apply_pruning_smp (models/smp.py) necesitan para saber qué podar.
from SOTAs.SMP.emmental.models import *

def prepare_model(model):
    model.train()
    model.optimizer = optim.Adam(model.parameters(), lr=0.001, betas=(0.9,0.999), weight_decay=1e-3)
    model.loss = nn.CrossEntropyLoss()
    #model.freeze() # <-- Remove to fully train / fine tune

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
    model = get_transferlearning_model_f(model_name)(num_classes=num_classes)
    prepare_model(model)
    print(f"{model_name} for {dataset_name} SMP (starting from torchvision ImageNet1k pretrained weights).")
    epochs = 50

    if True: # Test
        print(f"Original Model accuracy:", end=" ")
        model.eval()
        model.evaluate_f(test_data)

    for p in [0.5, 0.75, 0.85, 0.9, 0.95]:
        ratio = p
        model = get_transferlearning_model_f(model_name)(num_classes=num_classes)
        prepare_model(model)
        convert_to_smp(model)
        device = torch.device("cuda:0")
        model.to(device)
        trainer = SMPTrainer(model, ratio, train_head=True)
        trainer.args.mask_scores_learning_rate = args.mask_lr
        mode_time = time.perf_counter()
        best_acc = trainer.train(train_data, epochs, val_loader=test_data)
        apply_pruning_smp(model)
        final_sparsity = model.check_pruning_rate()
        print(f"Pruning {final_sparsity*100:.1f}% with SMP ({best_acc:.3f}% during train):", end=" ", flush=True)
        final_accuracy = model.evaluate_f(test_data)
        mode_time = time.perf_counter() - mode_time
        record = {
            "mode": "smp_pretrained",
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



