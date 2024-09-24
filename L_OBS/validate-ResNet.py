""" 
This code validates the performance of ResNet after L-OBS prunning
""" 

import torch
import torch.backends.cudnn as cudnn
import torchvision.datasets as datasets
import torchvision.transforms as transforms

from models.resnet_layer_input import resnet20, resnet32
from utils import validate, adjust_mean_var

import numpy as np 
import os
from datetime import datetime

use_cuda = torch.cuda.is_available()
# -------------------------------------------- User Config ------------------------------------
# Specify parameters path
#traindir = '/home/shangyu/imagenet-train'
#valdir = '/home/shangyu/imagenet-val'
pruned_weight_root = './ResNet20/pruned_weight'
#pruned_parameter_root = './ResNet20/pruned_param'
#if not os.path.exists(pruned_parameter_root):
#    os.makedirs(pruned_parameter_root)
pretrain_model_path = './weights/cifar10_model_conv.pth'
n_validate_batch = 100 # Number of batches used for validation
validate_batch_size = 50 # Batch size of validation
adjust_batch_size = 128
n_adjust_batch = 500
CR = 80 # Compression rate for all layers
# -------------------------------------------- User Config ------------------------------------
net = resnet20()
net = torch.nn.DataParallel(net, device_ids=range(torch.cuda.device_count()))

def convert_cp_names(ckpt):
    k_to_d = []
    for k in ckpt['model_state_dict']:
        k_to_d.append(k)
    for n in k_to_d:
        n_k = 'module.' + n.replace('fc.', '')
        ckpt['model_state_dict'][n_k] = ckpt['model_state_dict'][n]
        del ckpt['model_state_dict'][n]
    return ckpt

net.load_state_dict(convert_cp_names(torch.load(pretrain_model_path))['model_state_dict'])

param = net.state_dict()
total_nnz = 0
total_nelements = 0
n_weight_used = 0
n_total_weight = len(os.listdir('%s/CR_%d' %(pruned_weight_root, CR)))

for layer_name in param.keys():

    if not os.path.exists('%s/CR_%d/%s.npy' %(pruned_weight_root, CR, layer_name)):
        continue

    pruned_weight = np.load('%s/CR_%d/%s.npy' %(pruned_weight_root, CR, layer_name))
    
    # Calculate sparsity
    this_sparsity = np.count_nonzero(pruned_weight)
    this_total = pruned_weight.size
    #print ('%s CR: %f' %(layer_name, float(this_sparsity)/float(this_total)))
    total_nnz += this_sparsity
    total_nelements += this_total
    
    #if '3' not in layer_name:
        #print(layer_name)
    param['%s' %layer_name] = torch.FloatTensor(pruned_weight)
    
    n_weight_used += 1

# assert(n_weight_used == n_total_weight)
print ('Prune weights used: %d/%d' %(n_weight_used, n_total_weight))
overall_CR = float(total_nnz) / float(total_nelements)
print ('Overall pruning rate (nnz/total): %f' %overall_CR)
net.load_state_dict(param)

if use_cuda:
    net.cuda()
    net = torch.nn.DataParallel(net, device_ids=[0])
    cudnn.benchmark = True

# Load training dataset for mean/var adjust
print('==> Preparing data..')
normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
'''
transform = transforms.Compose([
        transforms.RandomHorizontalFlip(),  # Data augmentation
        transforms.RandomCrop(32, padding=4),  # Data augmentation
        transforms.ToTensor(),  # Convert images to PyTorch tensors
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))  # Normalize to [-1, 1]
    ])

'''
'''
train_loader = torch.utils.data.DataLoader(
		datasets.CIFAR10(root='./cifar10', train=True, transform=transforms.Compose([
			transforms.RandomHorizontalFlip(), transforms.RandomCrop(32, 4),
			transforms.ToTensor(), normalize]), download=True),
		batch_size=adjust_batch_size, shuffle=True)
'''

val_loader = torch.utils.data.DataLoader(
		datasets.CIFAR10(root='./cifar10', train=False, transform=transforms.Compose([
			transforms.ToTensor(),normalize])),
		batch_size=validate_batch_size, shuffle=False)

'''
val_loader = torch.utils.data.DataLoader(
                datasets.CIFAR10(root='./cifar10', train=False, transform=transform, download=True),
                batch_size=validate_batch_size, shuffle=False)
'''
#print ('[%s] Begin adjust finish' %(datetime.now()))
#adjust_mean_var(net, train_loader, None, n_adjust_batch, use_cuda)
#print ('[%s] Adjust finish. Now saving parameters' %(datetime.now()))

# Load validation dataset
#print('==> Preparing data..')

validate(val_loader, net)
