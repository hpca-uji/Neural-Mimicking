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
from SOTAs.SemCKD.models import *
from SOTAs.SemCKD.datasets import *
# Datasets: mnist cifar10 cifar100 imagenette tiny_imagenet imagenet1k
# Models: resnet18 resnet50 alexnet squeezenet vit
dataset_name = "cifar100"
model_name = "squeezenet"


def parse_option():
    parser = argparse.ArgumentParser('argument for training')
            
    # basic
    parser.add_argument('--batch_size', type=int, default=64, help='batch_size')
    parser.add_argument('--num_workers', type=int, default=8, help='num of workers to use')
    parser.add_argument('--epochs', type=int, default=50, help='number of training epochs')
    parser.add_argument('--gpu_id', type=str, default='1', help='id(s) for CUDA_VISIBLE_DEVICES')
    parser.add_argument('--dataset', type=str, default='cifar100', choices=['cifar100', 'tinyimagenet'], help='dataset')
    parser.add_argument('--model', type=str, default='resnet50', choices=['resnet50', 'squeezenet'], help='model')

    # distillation
    parser.add_argument('--distill', type=str, default='semckd', choices=['semckd'])
    parser.add_argument('-r', '--gamma', type=float, default=1.0, help='weight for classification')
    parser.add_argument('-a', '--alpha', type=float, default=1.0, help='weight balance for KD')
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



if __name__ == "__main__":
    # Setting seeds for reproducibility
    seed = 0
    rd.seed(seed)
    np.random.seed(seed)
    torch.random.manual_seed(seed)
    
    args = parse_option()
    args.dataset = dataset_name
    args.model = model_name
    args.simple = True
    args.patience = 2

    train_data, test_data, num_classes = get_dataset_f(dataset_name)(batch_size=64, size=224)
    print(f"SemCKD {model_name} for {dataset_name}.")
    model_path = f"./weights/{model_name}_{dataset_name}.pth"

    if True: # Test
        print(f"Original Model accuracy:", end=" ")
        model_s = get_transferlearning_model_f(model_name)(num_classes=num_classes)
        prepare_model(model_s)
        model_s.load_model(path=model_path)
        model_s.eval()
        model_s.evaluate_f(test_data)

    for p in range(1, 10, 1):
        model_s = get_transferlearning_model_f(model_name)(num_classes=num_classes)
        prepare_model(model_s)
        model_s.load_model(path=model_path)
        model_t = get_transferlearning_model_f(model_name)(num_classes=num_classes)
        prepare_model(model_t)
        model_t.load_model(path=model_path)
        ratio = p * 0.1
        model_s.prune(l1, rate=ratio)
        
        model_s, best_acc = train_student.semckd_api(args, model_t, model_s, train_data, test_data)
        model_s.apply_pruning()
        print(f"Pruning {model_s.check_pruning_rate()*100:.1f}% with SemCKD ({100*best_acc:.3f}% during train):", end=" ")
        model_s.evaluate_f(test_data)


