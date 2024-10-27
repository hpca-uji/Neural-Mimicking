import torch
import torch.nn as nn
import torch.optim as optim

from models.pruning import *
from models.torchvision_transferlearning import *
from datasets import load_tinyimagenet, get_n_inputs_from_dataloader

NUM_EPOCHS = 20
LR = 0.001
N_SAMPLES = 10000
COLLAB_SAMPLES = 1000

def prepare_model_for_training(model):
    model.train()
    model.optimizer = optim.Adam(model.parameters(), lr=LR, betas=(0.9,0.999)) #, weight_decay=5e-5)
    model.loss = nn.CrossEntropyLoss()
    model.add_lr_scheduler(get_lr_scheduler(model.optimizer, NUM_EPOCHS, warmup=5))
    model.add_earlystopping_callback(patience=5)

if __name__ == "__main__":
    torch.manual_seed(0)
    create_vit_transferlearning()
    model_path_dic = {"resnet18": "./weights/tinyimagenet_resnet18.pth",
                      "alexnet": "./weights/tinyimagenet_alexnet_tl.pth",
                      "vit_b_16": "./weights/tinyimagenet_vit_b_16_tl.pth",
                      "squeezenet1_1": "./weights/tinyimagenet_squeezenet1_1.pth"}
    #model_path = model_path_dic["squeezenet1_1"]
    model_path = f"./weights/temp{N_SAMPLES}.pth"
    model = create_vit_transferlearning()
    #print(model) 
    prepare_model_for_training(model)
    train_data, test_data = load_tinyimagenet(batch_size=64, size=224)

    if True: # Train
        prepare_model_for_training(model)
        model.add_save_best_callback(model_path)
        model.train()
        model.train_f(train_data, test_data, num_epochs=NUM_EPOCHS)
        model.add_save_best_callback(None)
        #exit()

    if True: # Evaluate
        model.load_model(path=model_path)
        model.eval()
        print(f"{N_SAMPLES}-Model accuracy:", end=" ")
        model.evaluate_f(test_data)

    if True: # Prune without input with NO recover
        for p in range(1, 10, 1):
            pruning_rate = p * 0.1
            method_f = l1
            model.load_model(path=model_path)
            model.prune(method=method_f, rate=pruning_rate)
            model.apply_pruning()
            model.eval()
            print(f"{N_SAMPLES}-Pruning {model.check_pruning_rate()*100:.1f}% with {method_f.__name__}:", end=" ")
            model.evaluate_f(test_data)

    if True: # Prune without input with Fine tuning
        for p in range(7, 10, 1):
            # Load
            pruning_rate = p * 0.1
            method_f = l1
            model.load_model(path=model_path)
            prepare_model_for_training(model)
            model.add_earlystopping_callback(patience=1)
            
            # Prune
            model.prune(method=method_f, rate=pruning_rate)
            model.train()
            model.train_f(train_data, test_data, num_epochs=NUM_EPOCHS, verbose=False)
            model.apply_pruning()

            # Eval
            model.eval()
            print(f"{N_SAMPLES}-Pruning {model.check_pruning_rate()*100:.1f}% with {method_f.__name__} + Fine Tuning {NUM_EPOCHS} epochs:", end=" ")
            model.evaluate_f(test_data)

    if True: # Prune without input with collab
        for p in range(7, 10, 1):
            # Load
            pruning_rate = p * 0.1
            method_f, collab_f = l1, neural_collaboration
            model.load_model(path=model_path)
            model.eval()

            # Prune
            input_data_for_collab,_ = get_n_inputs_from_dataloader(train_data, COLLAB_SAMPLES)
            model.prune(method=method_f, rate=pruning_rate, input_data=None, collab_f=collab_f, input_data_for_collab=input_data_for_collab)
            model.apply_pruning()

            model.eval()
            print(f"{N_SAMPLES}-Pruning {model.check_pruning_rate()*100:.1f}% with {method_f.__name__} + {collab_f.__name__}:", end=" ")
            model.evaluate_f(test_data)

