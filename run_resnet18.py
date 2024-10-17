import torch
import torch.nn as nn
import torch.optim as optim

from models.pruning import *
from models.resnet_transferlearning import create_resnet18
from datasets import load_tinyimagenet, get_n_inputs_from_dataloader

if __name__ == "__main__":
    torch.manual_seed(0)
    model_path = "./weights/tinyimagenet_resnet18.pth"
    model = create_resnet18()
    num_epochs = 150

    model.optimizer = optim.Adam(model.parameters(), lr=0.005, betas=(0.9,0.999)) #, weight_decay=5e-5)
    model.lr_scheduler = get_lr_scheduler(model.optimizer, num_epochs, warmup=10)
    model.loss = nn.CrossEntropyLoss()
    #model.summary((3,32,32))
    #exit()

    train_data, test_data = load_tinyimagenet(batch_size=64)

    if True: # Train
        model.train_f(train_data, test_data, num_epochs=num_epochs)
        model.save_model(epoch=num_epochs, path=model_path)
        exit()

    if False: # Load weights
        model.load_model(path=model_path)

    if False: # Evaluate
        print("Model accuracy:", end=" ")
        model.evaluate_f(test_data)

    if False: # Prune without input with NO recover
        for p in range(1, 10, 1):
            pruning_rate = p * 0.1
            method_f = l1
            model.load_model(path=model_path)
            model.prune(method=method_f, rate=pruning_rate)
            model.apply_pruning()
            print(f"Pruning {model.check_pruning_rate()*100:.1f}% with {method_f.__name__}:", end=" ")
            model.evaluate_f(test_data)

    if False: # Prune without input with Fine tuning
        for p in range(7, 10, 1):
            pruning_rate = p * 0.1
            method_f = l1
            num_epochs = 50
            num_samples_for_finetune = 1000
            model.load_model(path=model_path)
            model.optimizer = optim.Adam(model.parameters(), lr=0.0003, betas=(0.9,0.999))
            model.lr_scheduler = None
            model.prune(method=method_f, rate=pruning_rate)
            model.train_f(train_data, test_data, num_epochs=num_epochs, verbose=False, training_with_n_samples=num_samples_for_finetune)
            model.apply_pruning()
            print(f"Pruning {model.check_pruning_rate()*100:.1f}% with {method_f.__name__} + Fine Tuning {num_epochs} epochs:", end=" ")
            model.evaluate_f(test_data)

    if True: # Prune without input with collab
        for p in range(7, 10, 1):
            pruning_rate = p * 0.1
            method_f, collab_f = l1, neural_collaboration
            model.load_model(path=model_path)
            model.optimizer = optim.Adam(model.parameters(), lr=0.0003, betas=(0.9,0.999))
            model.lr_scheduler = None
            num_samples = 0
            num_samples_for_collab = 500
            input_data,_ = get_n_inputs_from_dataloader(train_data, num_samples)
            input_data_for_collab,_ = get_n_inputs_from_dataloader(train_data, num_samples_for_collab)
            model.prune(method=method_f, rate=pruning_rate, input_data=input_data, collab_f=collab_f, input_data_for_collab=input_data_for_collab)
            model.apply_pruning()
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
            model.apply_pruning()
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
            model.apply_pruning()
            print(f"Pruning {model.check_pruning_rate()*100:.1f}% with {method_f.__name__} + {collab_f.__name__}:", end=" ")
            model.evaluate_f(test_data)