import torch
import torch.nn as nn
import torch.optim as optim
import argparse

from models.pruning import *
from models.torchvision_transferlearning import *
from models import get_transferlearning_model_f
from datasets import *

class PolinomialModel(PruningModel):
    def prune(self, method, rate=0.5, input_data=None, collab_f=None, input_data_for_collab=None, store_outputs_factor=10):
        with torch.no_grad():
            # Get the model and input to device
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            self.to(device)
            if input_data is not None:
                input_data = input_data.to(device)
            if input_data_for_collab is not None:
                input_data_for_collab = input_data_for_collab.to(device)

            # Store outputs
            for fc in self.fc_layers:
                fc.forward = fc.forward_store_outputs
                fc.store_outputs_factor = store_outputs_factor
            self.forward(input_data_for_collab)

            # Prune
            if input_data is not None:
                for fc in self.fc_layers:
                    fc.make_prunable(method, rate=rate)
                self.forward(input_data)
            else:
                for fc in self.fc_layers:
                    fc.prune_without_input(method, rate=rate)
                
            # Recover with collab
            if collab_f is not None:
                for fc in self.fc_layers:
                    fc.make_prunable(collab_f, rate=rate)
                self.forward(input_data_for_collab)

        for fc in self.fc_layers:
            fc.make_noprunable()

NUM_EPOCHS = 50
LR = 0.001
collab_samples = 2000
store_outputs_factor = 100

# Datasets: mnist cifar10 cifar100 imagenette tiny_imagenet imagenet1k
# Models: resnet18 resnet50 alexnet squeezenet vit
dataset_name = "imagenette"
model_name = "squeezenet"

def prepare_model_for_training(model):
    model.train()
    model.optimizer = optim.Adam(model.parameters(), lr=LR, betas=(0.9,0.999), weight_decay=1e-3)
    model.loss = nn.CrossEntropyLoss()
    model.add_lr_scheduler(torch.optim.lr_scheduler.CosineAnnealingLR(model.optimizer, T_max=NUM_EPOCHS))
    model.add_earlystopping_callback(patience=5)
    model.freeze() # <-- Remove to fully train / fine tune
    #model.unfreeze() # <-- Remove to fully train / fine tune

if __name__ == "__main__":
    torch.manual_seed(0)

    train_data, test_data, num_classes = get_dataset_f(dataset_name)(batch_size=64, size=224)
    model = get_transferlearning_model_f(model_name)(num_classes=num_classes)
    model_path = f"./weights/{model_name}_{dataset_name}.pth"
    #print(model) 
    prepare_model_for_training(model)
    print(f"{model_name} Transfer learning for {dataset_name}.")
    print(f"Samples for collab: {collab_samples}. Store-outputs-factor: {store_outputs_factor}. LR: {LR}. Max Epochs: {NUM_EPOCHS}")

    # Methods: l1, nnrelief_paper, random, lobs
    method_f = l1
    if method_f is l1 or method_f is random:
        input_samples = None
    else:
        input_samples,_ = get_n_inputs_from_dataloader(train_data, 1000)

    if False: # Print Matrices sizes
        model.forward_get_size(train_data, test_data)
        exit()

    if False: # Train
        prepare_model_for_training(model)
        model.add_save_best_callback(model_path)
        model.train()
        if dataset_name == "imagenet1k":
            model.save_model(1, path=model_path, verbose=True)
        else:
            model.train_f(train_data, test_data, num_epochs=NUM_EPOCHS)
        model.add_save_best_callback(None)
        #exit()

    if False: # Evaluate
        model.load_model(path=model_path)
        model.eval()
        print(f"Model accuracy:", end=" ")
        model.evaluate_f(test_data)

    if False: # Prune without input with NO recover
        for p in range(1, 10, 1):
            pruning_rate = p * 0.1
            model.load_model(path=model_path)
            model.prune(method=method_f, rate=pruning_rate, input_data=input_samples)
            model.apply_pruning()
            model.eval()
            print(f"Pruning {model.check_pruning_rate()*100:.1f}% with {method_f.__name__}:", end=" ")
            model.evaluate_f(test_data)

    if False: # Prune without input with Fine tuning
        for p in range(1, 10, 1):
            # Load
            pruning_rate = p * 0.1
            model.load_model(path=model_path)
            prepare_model_for_training(model)
            model.add_earlystopping_callback(patience=1)
            
            # Prune
            model.prune(method=method_f, rate=pruning_rate, input_data=input_samples)
            model.train()
            epochs, best_acc = model.train_f(train_data, test_data, num_epochs=NUM_EPOCHS, verbose=False)
            model.apply_pruning()

            # Eval
            print(f"Pruning {model.check_pruning_rate()*100:.1f}% with {method_f.__name__} + Fine Tuning {epochs} epochs: {best_acc:.3f}%")

    if True: # Prune without input with collab
        for p in range(1, 10, 1):
            # Load
            pruning_rate = p * 0.1
            # collab_f : neural_collaboration_qr (CPU), neural_collaboration_svd (GPU), neural_collaboration_sgd (GPU)
            collab_f = neural_collaboration_lbfgs
            model.load_model(path=model_path)
            model.eval()

            # Prune
            input_data_for_collab,_ = get_n_inputs_from_dataloader(train_data, collab_samples)
            model.prune(method=method_f, rate=pruning_rate, input_data=input_samples, collab_f=collab_f, 
                        input_data_for_collab=input_data_for_collab, store_outputs_factor=store_outputs_factor)
            model.apply_pruning()

            model.eval()
            print(f"Pruning {model.check_pruning_rate()*100:.1f}% with {method_f.__name__} + {collab_f.__name__}:", end=" ")
            model.evaluate_f(test_data)

