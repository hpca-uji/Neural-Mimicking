import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms, datasets
#import resnet
import argparse
import os
import random
import copy
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument('--gpu', type=str, default='1')
parser.add_argument('--batch_size', type=int, default=128)
parser.add_argument('--step_ft', type=int, default=15)
parser.add_argument('--ft_lr', type=float, default=0.001)
parser.add_argument('--ratio', type=float, default=0.5)
parser.add_argument('--workers', type=int, default=4)
parser.add_argument('--arch', type=str, default='resnet32')
parser.add_argument('--model', type=str, default=None)
parser.add_argument('--ratio_pruning', type=float, default=0)
parser.add_argument('--exp_number', type=str, default='0')

global args, iters

def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print("Seeded everything")

set_seed(0)
input_size = 32 * 32 * 3
hidden_size = 512
num_classes = 10
num_epochs = 200
learning_rate = 0.001
batch_size_glob = 128
args = parser.parse_args()

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
train_loader = torch.utils.data.DataLoader(
    datasets.CIFAR10(root='./cifar10', train=True, transform=transforms.Compose([
        transforms.RandomHorizontalFlip(), transforms.RandomCrop(32, 4),
        transforms.ToTensor(), normalize]), download=True),
    batch_size=batch_size_glob, shuffle=True,
    num_workers=4, pin_memory=True)

test_loader = torch.utils.data.DataLoader(
    datasets.CIFAR10(root='./cifar10', train=False, transform=transforms.Compose([
        transforms.ToTensor(), normalize])),
    batch_size=128, shuffle=False,
    num_workers=4, pin_memory=True)


def validate(test_loader, model):
    model.eval()
    with torch.no_grad():
        correct = 0
        total = 0

        for images, labels in test_loader:
            images = images.reshape(-1, input_size).to(device)

            labels = labels.to(device)

            outputs = model(images)

            _, predicted = torch.max(outputs.data, 1)

            total+= labels.size(0)
            correct+=(predicted == labels).sum().item()

        print('Accuracy of the network on the 10000 test images: {}%'.format(100 * correct/total))
    return 100 * correct/total



class NeuralNet(nn.Module):
    def __init__(self, input_size, hidden_size, num_of_batch, num_classes=10):
        super(NeuralNet, self).__init__()

        self.fc1 = nn.Linear(input_size, hidden_size)
        self.relu1 = nn.ReLU()

        self.hidden_layers = self.create_layer(hidden_size, 10)

        self.fc3 = nn.Linear(hidden_size, num_classes)

        self.num_of_batch = num_of_batch
        
        self.inputs = [torch.zeros(batch_size_glob, hidden_size).cuda() for i in range(10)]
    def create_layer(self, hidden_size, layer_amount):
        layers = []
        for i in range(layer_amount):
            layers.append(nn.Linear(hidden_size, hidden_size))
            layers.append(nn.ReLU())
        return nn.Sequential(*layers)

    def forward(self, x):
        out = self.fc1(x)
        out = self.relu1(out)
        for i, layer in enumerate(self.hidden_layers):
            if isinstance(layer, nn.Linear) and out.shape[0] == batch_size_glob:
                self.inputs[int(i/2)]+=out/self.num_of_batch
            out = layer(out)
        out = self.fc3(out)
        return out
print(len(train_loader)-1)
model = NeuralNet(input_size, hidden_size, len(train_loader)-1) #.to(device)
checkpoint = torch.load('mlp.th', map_location='cuda:0')

model.load_state_dict(checkpoint['state_dict'])

def count_ratio(t):
    total_ele = t.numel()
    zero_ele = torch.sum(t == 0).item()
    z_r = zero_ele / total_ele
    print('zero is', z_r)

def solve(a, b):
    sol = np.linalg.lstsq(a, b, rcond=0.001)
    return sol[0]


def colab(w, mask, samples):
    nrows, ncols = w.shape
    nsamples, nrows = samples.shape
    zeros = np.zeros((nsamples,))
    for i in range(ncols):
        mask_col = mask[:, i]
        a = np.copy(samples)
        b = []
        for j in range(nrows):
            if not mask_col[j]:
                b += [np.copy(a[:, j])]
                a[:, j] = zeros
        b = np.array(b).transpose()
        if b.size < 1:
            continue
        alpha = solve(a, b)
        index_j = 0
        for j in range(nrows):
            if not mask_col[j]:
                for k in range(nrows):
                    if mask_col[k]:
                        w[k, i] += alpha[k, index_j] * w[j, i]
                index_j += 1
    return w

def prune_with_weight_threshold_colab(module, percentile, inputs):

    x_avg = np.expand_dims(np.average(np.abs(inputs.cpu().numpy()), axis=0), axis=1)
    w_contribution = x_avg * module.weight.data.cpu().numpy()
    w_contribution = np.concatenate((w_contribution, np.expand_dims(module.bias.data.cpu().numpy(), axis=0)), axis=0)
    
    q = np.quantile(w_contribution, percentile, overwrite_input=False)
    mask = w_contribution > q
    #count_ratio(torch.tensor(mask))
    count_ratio(module.weight.data)
    #module.weight.data = torch.tensor(module.weight.data.cpu().numpy() * mask[:-1]).cuda() 
    module.weight.data = torch.tensor(colab(module.weight.data.cpu().numpy(), mask[:-1], inputs.cpu().numpy()) * mask[:-1]).cuda()
    module.bias.data = torch.tensor(module.bias.data.cpu().numpy() * mask[-1]).cuda()
    count_ratio(module.weight.data)
    
def prune_L1_weight(module, percentile):
    for name, param in module.named_parameters():
        # Apply pruning only to 2D convolutional layers
        if 'weight' in name and len(param.shape) > 1:
            # Calculate the absolute value of the parameter
            abs_param = torch.abs(param)
            # Calculate the threshold based on the percentile
            threshold = torch.quantile(abs_param, percentile)
            # Create a mask where values below the threshold are zero
            mask = abs_param >= threshold

            param.data *= mask 


def prune(model, percentile, input_dicts):
    with torch.no_grad():
        for i, module in enumerate(model.hidden_layers):
            if isinstance(module, nn.Linear):
                prune_with_weight_threshold_colab(module, percentile, input_dicts[int(i/2)])
                #prune_L1_weight(module, percentile)
                acc_post = validate(test_loader, model)
                print("Acc: {:2.2f}%.".format(acc_post))
        

def forward_sampling(model, val_loader):
    #print(len(val_loader))
    with torch.no_grad():
        for i, (images, labels) in enumerate(val_loader):
            #if i > 100:
            #    break
            images = images.reshape(-1, input_size).to(device)            
            z = model(images)
            break
    return model.inputs

acc = validate(test_loader, model)
#print('acc', acc)

if False:
    inputs_dict = forward_sampling(model, train_loader)
    prune(model, args.ratio_pruning, inputs_dict)
if True:
    prune_L1_weight(model, args.ratio_pruning)

acc = validate(test_loader, model)

