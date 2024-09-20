import os
import math
import numpy as np
from datetime import datetime

from utils import unfold_kernel, fold_weights, get_error

import torch

# data path specify
hessian_inverse_root = './ResNet20/hessian_inv'
hessian_inverse_Woodbury_root = './ResNet20/hessian_inv'
save_root = './ResNet20/pruned_weight'

def convert_cp_names(ckpt):
    k_to_d = []
    for k in ckpt['model_state_dict']:
        k_to_d.append(k)
    for n in k_to_d:
        n_k = 'module.' + n.replace('fc.', '')
        ckpt['model_state_dict'][n_k] = ckpt['model_state_dict'][n]
        del ckpt['model_state_dict'][n]
    return ckpt

pretrain_model_path = './weights/cifar10_model_conv.pth'
pretrain = convert_cp_names(torch.load(pretrain_model_path))['model_state_dict']

# Layer name of ResNet
layer_name_list = []

for layer_name in pretrain.keys():
    if 'conv1.weight' in layer_name or 'conv2.weight' in layer_name:
        layer_name_list.append('.'.join(layer_name.split('.')[:-1]))
    elif 'linear.weight' in layer_name:
        layer_name_list.append('.'.join(layer_name.split('.')[:-1]))

print(layer_name_list)

for layer_idx, layer_name in enumerate(layer_name_list):
        print(layer_name)
        layer_name_arr = layer_name.split('.')

        pre_fix = '.'.join(layer_name_arr[:-1])
        
        if 'conv1' in layer_name_arr:
                pre_fix_c = pre_fix + '.conv1'
                pre_fix_b = pre_fix + '.bn1'
                layer_type = 'C'
        elif 'conv2' in layer_name_arr:
                pre_fix_c = pre_fix + '.conv2'
                pre_fix_b = pre_fix + '.bn2'
                layer_type = 'C'
        elif 'linear' in layer_name_arr:
                layer_type = 'F'

        # Specify layer type, C for convolution, F for fully-connected
        if layer_type == 'C':
                kernel = pretrain['%s.weight' %pre_fix_c].cpu().data.numpy()
                kernel_shape = kernel.shape # [64, 3, 11, 11]
                weight = unfold_kernel(kernel) # [364, 64]
                bias = pretrain['%s.bias' %pre_fix_b].cpu().data.numpy() # [64, ]
                wb = np.concatenate([weight, bias.reshape(1, -1)], axis = 0) # [365, 64]
        elif layer_type == 'F':
                weight = pretrain['%s.weight' %layer_name].cpu().data.numpy()
                bias = pretrain['%s.bias' %layer_name].cpu().data.numpy()
                wb = np.hstack([weight, bias.reshape(-1, 1)]).transpose()
        
        hessian_inv = np.load('%s/%s.npy' %(hessian_inverse_root, layer_name+'.weight'))

        l1, l2 = wb.shape
        # mask = np.ones(wb.shape)

        # Record sensitivity of each elements
        L = np.zeros([l1 * l2])
        for row_idx in range(l1):
                for col_idx in range(l2):
                        L[row_idx * l2 + col_idx] = np.power(wb[row_idx, col_idx], 2) / (hessian_inv[row_idx, row_idx] + 10e-6)

        # Rank the sensitivity
        sen_rank = np.argsort(L)

        n_prune = l1 * l2
        save_interval = math.ceil(n_prune / 20) # 5% as save gap, we prune up
        print('Prune number', n_prune)
        mask = np.ones(wb.shape)
        for i in range(n_prune):
                #print(i, save_interval)
                prune_idx = sen_rank[i]
                prune_row_idx = int(prune_idx / l2)
                prune_col_idx = int(prune_idx % l2)
                delta_W = - wb[prune_row_idx, prune_col_idx] / (hessian_inv[prune_row_idx, prune_row_idx] + 10e-6) * hessian_inv[:, prune_row_idx]

                wb[:, prune_col_idx] += delta_W

                mask[prune_row_idx, prune_col_idx] = 0
                if i % save_interval == 0 and i / save_interval >= 2:
                        CR = 100 - (i / save_interval) * 5
                        wb = np.multiply(wb, mask)
                        print('Now save pruned weights of CR' , CR)
                        # Save pruned weights
                        if not os.path.exists(save_root + '/CR_' + str(int(CR))):
                                os.makedirs(save_root + '/CR_' + str(int(CR)))

                        if layer_type == 'F':
                                np.save(save_root+'/CR_'+str(int(CR))+'/'+layer_name+'.weight', wb[0: -1, :].transpose())
                                np.save(save_root+'/CR_'+str(int(CR))+'/'+layer_name+'.bias', wb[-1, :].transpose())
                        elif layer_type == 'C':
                                kernel = fold_weights(wb[0:-1, :], kernel_shape)
                                bias = wb[-1, :]
                                np.save(save_root+'/CR_'+str(int(CR))+'/'+pre_fix_c+'.weight', kernel)
                                np.save(save_root+'/CR_'+str(int(CR))+'/'+pre_fix_b+'.bias', bias)

                        if CR == 5:
                                break
