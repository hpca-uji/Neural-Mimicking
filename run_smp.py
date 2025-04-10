import numpy as np
import random
import torch
import torch.nn as nn
import torch.optim as optim

from models.smp import *
from models.torchvision_transferlearning import *
from models import get_transferlearning_model_f
from datasets import *

# Datasets: mnist cifar10 cifar100 imagenette tiny_imagenet imagenet1k
# Models: resnet18 resnet50 alexnet squeezenet vit
dataset_name = "cifar100"
model_name = "resnet18"

def prepare_model(model):
    model.train()
    model.optimizer = optim.Adam(model.parameters(), lr=0.001, betas=(0.9,0.999), weight_decay=1e-3)
    model.loss = nn.CrossEntropyLoss()
    #model.freeze() # <-- Remove to fully train / fine tune

if __name__ == "__main__":
    # Setting seeds for reproducibility
    seed = 0
    random.seed(seed)
    np.random.seed(seed)
    torch.random.manual_seed(seed)

    train_data, test_data, num_classes = get_dataset_f(dataset_name)(batch_size=64, size=224)
    model = get_transferlearning_model_f(model_name)(num_classes=num_classes)
    prepare_model(model)
    model_path = f"./weights/{model_name}_{dataset_name}.pth"
    print(f"{model_name} for {dataset_name} SMP.")
    epochs = 50
    
    if True: # Test
        print(f"Original Model accuracy:", end=" ")
        model.load_model(path=model_path)
        model.eval()
        model.evaluate_f(test_data)
    
    for p in range(1, 10, 1):
        ratio = p * 0.1
        model = get_transferlearning_model_f(model_name)(num_classes=num_classes)
        prepare_model(model)
        model.load_model(path=model_path)
        convert_to_smp(model)
        device = torch.device("cuda:0")
        model.to(device)
        trainer = SMPTrainer(model, ratio)
        trainer.train(train_data, epochs)
        apply_pruning_smp(model)
        print(f"Pruning {model.check_pruning_rate()*100:.1f}% with SMP:", end=" ", flush=True)
        model.evaluate_f(test_data)



