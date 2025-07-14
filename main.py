import torch
import torch.nn as nn
import torch.optim as optim
import argparse
import os

from models.pruning import *
from models.torchvision_transferlearning import *
from models import get_transferlearning_model_f
from datasets import *

NUM_EPOCHS = 50
LR = 0.001
collab_samples = 2000
store_outputs_factor = 10

def prepare_model_for_training(model):
    model.train()
    model.optimizer = optim.Adam(model.parameters(), lr=LR, betas=(0.9, 0.999), weight_decay=1e-3)
    model.loss = nn.CrossEntropyLoss()
    model.add_earlystopping_callback(patience=5)
    model.freeze()

def get_pruning_method(name):
    return {
        "l1": l1,
        "random": random,
        "nnrelief_paper": nnrelief_paper,
        "lobs": lobs
    }.get(name.lower())

def get_recovery_method(name):
    return {
        "none": None,
        "fine_tuning": "fine_tuning",
        "neural_mimicking_lbfgs": neural_mimicking_lbfgs,
        "neural_mimicking_qr": neural_mimicking_qr,
        "neural_mimicking_svd": neural_mimicking_svd,
        "neural_mimicking_sgd": neural_mimicking_sgd
    }.get(name.lower())

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_name", required=True)
    parser.add_argument("--model_name", required=True)
    parser.add_argument("--pruning_criteria", required=True)
    parser.add_argument("--recovery_method", required=True)
    parser.add_argument("--train", action="store_true", help="Whether to train the model before pruning")
    args = parser.parse_args()

    torch.manual_seed(0)

    dataset_name = args.dataset_name
    model_name = args.model_name
    pruning_method = get_pruning_method(args.pruning_criteria)
    recovery_method = get_recovery_method(args.recovery_method)
    do_train = args.train

    assert pruning_method is not None, f"Invalid pruning method: {args.pruning_criteria}"
    assert recovery_method in [None, "fine_tuning"] or callable(recovery_method), f"Invalid recovery method: {args.recovery_method}"

    train_data, test_data, num_classes = get_dataset_f(dataset_name)(batch_size=64, size=224)
    model = get_transferlearning_model_f(model_name)(num_classes=num_classes)
    model_path = f"./weights/{model_name}_{dataset_name}.pth"

    prepare_model_for_training(model)
    print(f"{model_name} Transfer learning for {dataset_name}.")
    print(f"Pruning: {pruning_method.__name__}. Recovery: {args.recovery_method}")
    print(model)

    input_samples = None
    if pruning_method not in [l1, random]:
        input_samples, _ = get_n_inputs_from_dataloader(train_data, 1000)

    if do_train or not os.path.exists(model_path):
        print("Training model...")
        model.add_save_best_callback(model_path)
        model.train()
        if dataset_name == "imagenet1k":
            model.save_model(1, path=model_path, verbose=True)
        else:
            model.train_f(train_data, test_data, num_epochs=NUM_EPOCHS)
        model.add_save_best_callback(None)
    else:
        print(f"Loading pre-trained model from {model_path}...")

    # Evaluate
    model.load_model(path=model_path)
    model.eval()
    print(f"Model accuracy:", end=" ")
    model.evaluate_f(test_data)

    # Pruning + Recovery
    for p in range(1, 10, 1):
        pruning_rate = p * 0.1
        model.load_model(path=model_path)

        if recovery_method is None:
            model.prune(method=pruning_method, rate=pruning_rate, input_data=input_samples)
            model.apply_pruning()
            model.eval()
            print(f"Pruning {model.check_pruning_rate()*100:.1f}% with {pruning_method.__name__}:", end=" ")
            model.evaluate_f(test_data)

        elif recovery_method == "fine_tuning":
            prepare_model_for_training(model)
            model.add_earlystopping_callback(patience=1)
            model.prune(method=pruning_method, rate=pruning_rate, input_data=input_samples)
            model.train()
            epochs, best_acc = model.train_f(train_data, test_data, num_epochs=NUM_EPOCHS, verbose=False)
            model.apply_pruning()
            print(f"Pruning {model.check_pruning_rate()*100:.1f}% with {pruning_method.__name__} + Fine Tuning {epochs} epochs: {best_acc:.3f}%")

        else:  # neural mimicking
            model.eval()
            input_data_for_collab, _ = get_n_inputs_from_dataloader(train_data, collab_samples)
            model.prune(method=pruning_method, rate=pruning_rate, input_data=input_samples,
                        collab_f=recovery_method, input_data_for_collab=input_data_for_collab,
                        store_outputs_factor=store_outputs_factor)
            model.apply_pruning()
            model.eval()
            print(f"Pruning {model.check_pruning_rate()*100:.1f}% with {pruning_method.__name__} + {recovery_method.__name__}:", end=" ")
            model.evaluate_f(test_data)
