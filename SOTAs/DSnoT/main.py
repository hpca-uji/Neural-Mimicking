import argparse
import os 
import numpy as np
import torch

from lib.prune import check_sparsity, prune_DSnoT
from lib.models.resnet import create_resnet20

from datasets import *

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, help='model')
    parser.add_argument('--model_type', type=str, default=None, help='model type, either llama or opt')
    parser.add_argument('--seed', type=int, default=0, help='Seed for sampling the calibration data.')
    parser.add_argument('--nsamples', type=int, default=350, help='Number of calibration samples.')

    parser.add_argument('--sparsity_ratio', type=float, default=0, help='Sparsity ratio.')
    parser.add_argument("--sparsity_type", type=str, choices=["unstructured", "4:8", "2:4"])
    parser.add_argument("--prune_method", type=str, choices=["wanda", "sparsegpt", "magnitude", "DSnoT", "dense"])
    parser.add_argument("--initial_method", type=str, choices=["wanda", "sparsegpt", "magnitude"])

    parser.add_argument('--max_cycle_time', type=int, default=25, help='Max cycle time.')
    parser.add_argument('--without_DSnoT', action="store_true", help="without DSnoT")
    parser.add_argument('--update_threshold', type=float, default=0.1, help='update threshold.')
    parser.add_argument('--pow_of_var_regrowing', type=float, default=2, help='The power of variance.')
    parser.add_argument('--pow_of_var_pruning', type=float, default=2, help='The power of variance.')
    parser.add_argument("--skip_layer", type=str, default="mlp", choices=["no_skip", "mlp", "self_attn"])
    parser.add_argument('--without_same_sign', type=str, default="True", choices=["True", "False"], help="without same sign")
    
    args = parser.parse_args()

    # Setting seeds for reproducibility
    np.random.seed(args.seed)
    torch.random.manual_seed(args.seed)

    model = create_resnet20()
    model_path = "lib/models/cifar10_resnet20.pth"
    model.load_model(path=model_path)
    model.eval()
    train_data, test_data = load_cifar10(batch_size=128)

    print("Original Accuracy")
    model.evaluate_f(test_data)
    
    device = torch.device("cuda:0")
    print("DSnoT pruning starts")
    prune_DSnoT(args, model, train_data, device)
    ################################################################
    print("*"*30)
    sparsity_ratio = check_sparsity(model)
    print(f"sparsity sanity check {sparsity_ratio:.4f}")
    print("*"*30)
    ################################################################ 
    print("After Pruning Accuracy")
    model.evaluate_f(test_data)

if __name__ == '__main__':
    main()
