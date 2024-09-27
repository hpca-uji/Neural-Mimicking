'''
Resnet from scrach: https://github.com/jdg105/linearly-replaceable-filter-pruning/blob/master/resnet.py
ViT Model: https://github.com/kentaroy47/vision-transformers-cifar10/blob/main/models/simplevit.py
ViT Model for CIFAR10: https://github.com/Jaswar/vit-cifar10/blob/main/main.py
Solve in GPU: https://github.com/lebedov/scikit-cuda

IAP Original paper: https://link.springer.com/article/10.1007/s10994-024-06516-z
Comparison 1, L-OBS: https://github.com/csyhhu/L-OBS/tree/master
Comparison 2, https://github.com/Akimoto-Cris/RD_PRUNE
Comparison 3, https://github.com/mazumder-lab/CHITA/tree/main

Conference:
https://mlsys.org/Conferences/2025/CallForPapers
https://iclr.cc/Conferences/2025/CallForPapers

TO DO:
- Random pruning
- Compare with original paper comparinsons
- Get pruning % of all weights, size comparison
'''
import torch
import torch.nn as nn
import torch.optim as optim

from pruning import *
from models import *
from datasets import *

if __name__ == "__main__":
    torch.manual_seed(0)
    #model_path = "./weights/cifar10_resnet20.pth"
    #model = resnet20()
    model_path = "./weights/cifar10_vit.pth"
    model = vit_cifar10()
    num_epochs = 150

    model.optimizer = optim.Adam(model.parameters(), lr=0.0003, betas=(0.9,0.999)) #, weight_decay=5e-5)
    model.lr_scheduler = get_lr_scheduler(model.optimizer, num_epochs, warmup=10)
    model.loss = nn.CrossEntropyLoss()
    #model.summary((3,32,32))
    #exit()

    train_data, test_data = load_cifar10(batch_size=128)

    if False: # Train
        model.train_f(train_data, test_data, num_epochs=num_epochs)
        model.save_model(epoch=num_epochs, path=model_path)
        exit()

    if False: # Load weights
        model.load_model(path=model_path)

    if False: # Evaluate
        print("Model accuracy:", end=" ")
        model.evaluate_f(test_data)

    if False: # Prune without input with NO collab
        for p in range(8, 9, 1):
            pruning_rate = p * 0.1
            method_f = l1
            model.load_model(path=model_path)
            model.prune(method=method_f, rate=pruning_rate)
            print(f"Pruning {model.check_pruning_rate()*100:.1f}% with {method_f.__name__} + NO collab:", end=" ")
            model.evaluate_f(test_data)

    if True: # Prune without input with collab
        for p in range(8, 9, 1):
            pruning_rate = p * 0.1
            method_f, collab_f = l1, neural_collaboration
            model.load_model(path=model_path)
            num_samples = 0
            num_samples_for_collab = 500
            input_data = get_balanced_batch_images(train_data, num_samples, num_classes=10)
            input_data_for_collab = get_balanced_batch_images(train_data, num_samples_for_collab, num_classes=10)
            model.prune(method=method_f, rate=pruning_rate, input_data=input_data, collab_f=collab_f, input_data_for_collab=input_data_for_collab)
            print(f"Pruning {model.check_pruning_rate()*100:.1f}% with {method_f.__name__} + {collab_f.__name__}:", end=" ")
            model.evaluate_f(test_data)

    if False: # Prune with NO collab
        for p in range(8, 9, 1):
            pruning_rate = p * 0.1
            method_f = iap
            model.load_model(path=model_path)
            num_samples = 5000
            input_data = get_balanced_batch_images(train_data, num_samples, num_classes=10)
            model.prune(method=method_f, rate=pruning_rate, input_data=input_data)
            print(f"Pruning {model.check_pruning_rate()*100:.1f}% with {method_f.__name__} + NO collab:", end=" ")
            model.evaluate_f(test_data)

    if False: # Prune with collab
        for p in range(8, 9, 1):
            pruning_rate = p * 0.1
            method_f, collab_f = iap, neural_collaboration
            model.load_model(path=model_path)
            num_samples = 5000
            num_samples_for_collab = 500
            input_data = get_balanced_batch_images(train_data, num_samples, num_classes=10)
            input_data_for_collab = get_balanced_batch_images(train_data, num_samples_for_collab, num_classes=10)
            model.prune(method=method_f, rate=pruning_rate, input_data=input_data, collab_f=collab_f, input_data_for_collab=input_data_for_collab)
            print(f"Pruning {model.check_pruning_rate()*100:.1f}% with {method_f.__name__} + {collab_f.__name__}:", end=" ")
            model.evaluate_f(test_data)