import torch
from hessian_utils import generate_hessian
from models.resnet_layer_input import resnet20, resnet32

import os
from datetime import datetime
from numpy.linalg import inv, pinv, LinAlgError
import numpy as np

import torch.backends.cudnn as cudnn
import torchvision.datasets as datasets
import torchvision.transforms as transforms

# Detect whether there is GPU.
use_cuda = torch.cuda.is_available()
# -------------------------------- User Config ----------------------------------------------
# If you meet the error of "Tensor in different GPUs", please set the following line
# in both this .py and hessian_utils.py to force them to share the same GPU.
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
# Parameters and path to specify
hessian_batch_size = 2
hessian_inv_save_root = './ResNet20/hessian_inv_400'
if not os.path.exists(hessian_inv_save_root):
    os.makedirs(hessian_inv_save_root)
hessian_save_root = './ResNet20/hessian_400'
if not os.path.exists(hessian_save_root):
    os.makedirs(hessian_save_root)
pretrain_model_path = './weights/cifar10_model_conv.pth'
#traindir = '/home/shangyu/imagenet-train' # Specify your imagenet training data
# -------------------------------- User Config ----------------------------------------------
# Load pretrain model
#pretrain = torch.load(pretrain_model_path)
net = resnet20()
checkpoint = torch.load(pretrain_model_path, map_location='cuda:0')
print(checkpoint.keys())
def get_layer_names(model):
    layer_names = []
    for name, p in model.named_parameters():
            if 'conv1.weight' in name or 'conv2.weight' in name:
                layer_names.append(name)
            elif 'linear.weight' in name:
                layer_names.append(name)
    print(layer_names)
    return layer_names

def convert_cp_names(ckpt):
    k_to_d = []
    for k in ckpt['model_state_dict']:
        k_to_d.append(k)
    for n in k_to_d:
        n_k = 'module.' + n.replace('fc.', '')
        ckpt['model_state_dict'][n_k] = ckpt['model_state_dict'][n]
        del ckpt['model_state_dict'][n]
    return ckpt

# Generate Hessian
print('==> Preparing data..')
#normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

transform = transforms.Compose([
        transforms.RandomHorizontalFlip(),  # Data augmentation
        transforms.RandomCrop(32, padding=4),  # Data augmentation
        transforms.ToTensor(),  # Convert images to PyTorch tensors
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))  # Normalize to [-1, 1]
    ])

'''
hessian_loader = torch.utils.data.DataLoader(
                datasets.CIFAR10(root='./cifar10', train=True, transform=transforms.Compose([
                        transforms.RandomHorizontalFlip(), transforms.RandomCrop(32, 4),
                        transforms.ToTensor(), normalize]), download=True),
                batch_size=hessian_batch_size, shuffle=True)
'''

hessian_loader = torch.utils.data.DataLoader(
                datasets.CIFAR10(root='./cifar10', train=True, transform=transform, download=True),
                batch_size=hessian_batch_size, shuffle=True)
#torch.utils.data.DataLoader(trainDataset, batch_size = hessian_batch_size, shuffle=True)

print ('[%s] Finish process data' % datetime.now())

if use_cuda:
    net.cuda()
    net = torch.nn.DataParallel(net, device_ids=range(torch.cuda.device_count()))
    #print(checkpoint.keys())
    checkpoint = convert_cp_names(checkpoint)
    net.load_state_dict(checkpoint['model_state_dict'])
    cudnn.benchmark = True
    layer_name_list = get_layer_names(net)

for layer_name in layer_name_list:
    # Generate Hessian
    if 'linear' in layer_name:
        hessian = generate_hessian(net = net, trainloader = hessian_loader, \
                    layer_name = layer_name, layer_type = 'F', \
                    n_batch_used = 200,
                    batch_size = hessian_batch_size)
    else:
        hessian = generate_hessian(net = net, trainloader = hessian_loader, \
                    layer_name = layer_name, layer_type = 'C', \
                    n_batch_used = 200,
                    batch_size = hessian_batch_size)
    

    np.save('%s/%s.npy' %(hessian_save_root, layer_name), hessian)
    # Inverse Hessian
    try:
        print(hessian.get_shape())
        hessian_inv = inv(hessian)
    except:
        #print(Error)
        hessian_inv = pinv(hessian)
    # Save hessian inverse 
    np.save('%s/%s.npy' %(hessian_inv_save_root, layer_name), hessian_inv)
