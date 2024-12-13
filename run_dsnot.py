import argparse
import os 
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from models.dsnot_pruning import prune_DSnoT
from models.torchvision_transferlearning import *
from models import get_transferlearning_model_f
from datasets import *

# Datasets: mnist cifar10 cifar100 imagenette tiny_imagenet imagenet1k
# Models: resnet18 resnet50 alexnet squeezenet vit
dataset_name = "tiny_imagenet"
model_name = "squeezenet"

def prepare_model(model):
    model.train()
    model.optimizer = optim.Adam(model.parameters(), lr=0.001, betas=(0.9,0.999), weight_decay=1e-3)
    model.loss = nn.CrossEntropyLoss()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--nsamples', type=int, default=1000, help='Number of calibration samples.')
    parser.add_argument("--initial_method", type=str, default="sparsegpt", choices=["wanda", "sparsegpt", "magnitude"])
    parser.add_argument('--max_cycle_time', type=int, default=10000, help='Max cycle time.')
    parser.add_argument('--update_threshold', type=float, default=0.1, help='update threshold.')
    parser.add_argument('--pow_of_var_regrowing', type=float, default=2, help='The power of variance.')
    parser.add_argument('--without_same_sign', type=str, default="False", choices=["True", "False"], help="without same sign")

    args = parser.parse_args()

    # Setting seeds for reproducibility
    seed = 0
    np.random.seed(seed)
    torch.random.manual_seed(seed)

    train_data, test_data, num_classes = get_dataset_f(dataset_name)(batch_size=64, size=224)
    model = get_transferlearning_model_f(model_name)(num_classes=num_classes)
    prepare_model(model)
    model_path = f"./weights/{model_name}_{dataset_name}.pth"
    print(f"{model_name} for {dataset_name} DSnoT.")
     
    if True: # Test
        print(f"Original Model accuracy:", end=" ")
        model.load_model(path=model_path)
        model.eval()
        model.evaluate_f(test_data)
    
    for p in range(1, 10, 1):
        args.sparsity_ratio = p * 0.1
        model = get_transferlearning_model_f(model_name)(num_classes=num_classes)
        prepare_model(model)
        model.load_model(path=model_path)
        device = torch.device("cuda:0")
        model.to(device)
        prune_DSnoT(args, model, train_data, device)
        print(f"Pruning {model.check_pruning_rate()*100:.1f}% with DSnoT:", end=" ")
        model.evaluate_f(test_data)

