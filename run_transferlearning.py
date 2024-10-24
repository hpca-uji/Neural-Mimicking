import torch
import torch.nn as nn
import torch.optim as optim

from models.pruning import *
from models.torchvision_transferlearning import *
from datasets import load_tinyimagenet, get_n_inputs_from_dataloader

NUM_EPOCHS = 20
LR = 0.001

def prepare_model_for_training(model):
    model.train()
    model.optimizer = optim.Adam(model.parameters(), lr=LR, betas=(0.9,0.999)) #, weight_decay=5e-5)
    model.loss = nn.CrossEntropyLoss()
    model.add_lr_scheduler(get_lr_scheduler(model.optimizer, NUM_EPOCHS, warmup=5))
    model.add_earlystopping_callback(patience=5)

if __name__ == "__main__":
    torch.manual_seed(0)
    model_path_dic = {"resnet18": "./weights/tinyimagenet_resnet18.pth",
                      "alexnet": "./weights/tinyimagenet_alexnet_tl.pth",
                      "squeezenet1_1": "./weights/tinyimagenet_squeezenet1_1.pth"}
    model_path = model_path_dic["squeezenet1_1"]
    model = create_squeezenet1_1_transferlearning()
    print(model) 
    prepare_model_for_training(model)
    train_data, test_data = load_tinyimagenet(batch_size=64)

    if False: # Train
        prepare_model_for_training(model)
        model.add_save_best_callback(model_path)
        model.train_f(train_data, test_data, num_epochs=NUM_EPOCHS)
        model.add_save_best_callback(None)
        #exit()

    if False: # Evaluate
        model.load_model(path=model_path)
        model.eval()
        print("Model accuracy:", end=" ")
        model.evaluate_f(test_data)

    if False: # Prune without input with NO recover
        for p in range(1, 10, 1):
            pruning_rate = p * 0.1
            method_f = l1
            model.load_model(path=model_path)
            model.prune(method=method_f, rate=pruning_rate)
            model.apply_pruning()
            model.eval()
            print(f"Pruning {model.check_pruning_rate()*100:.1f}% with {method_f.__name__}:", end=" ")
            model.evaluate_f(test_data)

    if True: # Prune without input with Fine tuning
        for p in range(7, 10, 1):
            # Load
            pruning_rate = p * 0.1
            method_f = l1
            num_samples_for_finetune = 500
            model.load_model(path=model_path)
            prepare_model_for_training(model)
            model.add_earlystopping_callback(patience=0)
            
            # Prune
            model.prune(method=method_f, rate=pruning_rate)
            model.train()
            model.train_f(train_data, test_data, num_epochs=NUM_EPOCHS, verbose=True, training_with_n_samples=num_samples_for_finetune)
            model.apply_pruning()

            # Eval
            model.eval()
            print(f"Pruning {model.check_pruning_rate()*100:.1f}% with {method_f.__name__} + Fine Tuning {NUM_EPOCHS} epochs:", end=" ")
            model.evaluate_f(test_data)

    if True: # Prune without input with collab
        for p in range(7, 10, 1):
            # Load
            pruning_rate = p * 0.1
            method_f, collab_f = l1, neural_collaboration
            num_samples = 0
            num_samples_for_collab = 500
            model.load_model(path=model_path)

            # Prune
            input_data,_ = get_n_inputs_from_dataloader(train_data, num_samples)
            input_data_for_collab,_ = get_n_inputs_from_dataloader(train_data, num_samples_for_collab)
            model.prune(method=method_f, rate=pruning_rate, input_data=input_data, collab_f=collab_f, input_data_for_collab=input_data_for_collab)
            model.apply_pruning()

            model.eval()
            print(f"Pruning {model.check_pruning_rate()*100:.1f}% with {method_f.__name__} + {collab_f.__name__}:", end=" ")
            model.evaluate_f(test_data)

