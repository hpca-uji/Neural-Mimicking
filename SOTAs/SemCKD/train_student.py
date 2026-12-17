import os
import re
import argparse
import time

import numpy
import torch
import torch.optim as optim
import torch.multiprocessing as mp
import torch.distributed as dist
import torch.nn as nn
import torch.backends.cudnn as cudnn
from SOTAs.SemCKD.models.util import SelfA 
from SOTAs.SemCKD.models.pruning import *

from SOTAs.SemCKD.models import *
from SOTAs.SemCKD.datasets import *

from SOTAs.SemCKD.helper.util import adjust_learning_rate, save_dict_to_json, reduce_tensor

from SOTAs.SemCKD.distiller_zoo import DistillKL, SemCKDLoss

from SOTAs.SemCKD.helper.loops import train_distill as train, validate

def parse_option():
    parser = argparse.ArgumentParser('argument for training')
    
    # basic
    parser.add_argument('--batch_size', type=int, default=64, help='batch_size')
    parser.add_argument('--num_workers', type=int, default=8, help='num of workers to use')
    parser.add_argument('--epochs', type=int, default=15, help='number of training epochs')
    parser.add_argument('--gpu_id', type=str, default='1', help='id(s) for CUDA_VISIBLE_DEVICES')
    parser.add_argument('--dataset', type=str, default='cifar100', choices=['cifar100', 'tinyimagenet'], help='dataset')
    parser.add_argument('--model', type=str, default='resnet50', choices=['resnet50', 'squeezenet'], help='model')

    # optimization
    parser.add_argument('--learning_rate', type=float, default=0.001, help='learning rate')
    parser.add_argument('--lr_decay_epochs', type=str, default='150,180,210', help='where to decay lr, can be a list')
    parser.add_argument('--lr_decay_rate', type=float, default=0.1, help='decay rate for learning rate')
    parser.add_argument('--weight_decay', type=float, default=5e-4, help='weight decay')
    parser.add_argument('--momentum', type=float, default=0.9, help='momentum')

    # distillation
    parser.add_argument('--distill', type=str, default='semckd', choices=['semckd'])
    parser.add_argument('-r', '--gamma', type=float, default=1.0, help='weight for classification')
    parser.add_argument('-a', '--alpha', type=float, default=1.0, help='weight balance for KD')
    parser.add_argument('-b', '--beta', type=float, default=0.0, help='weight balance for other losses')

    # KL distillation
    parser.add_argument('--kd_T', type=float, default=4, help='temperature for KD distillation')

    parser.add_argument('--simple', action='store_true', help='Use the simplified version')
    parser.add_argument('--p_ratio', type=float, default=0.1)
    parser.add_argument('--seed', type=int, default=42, help='seed')

    opt = parser.parse_args()

    iterations = opt.lr_decay_epochs.split(',')
    opt.lr_decay_epochs = list([])
    for it in iterations:
        opt.lr_decay_epochs.append(int(it))
     
    return opt
    

total_time = time.time()
best_acc = 0

def semckd_api(args, model_t, model_s, train_data, test_data):
    return main_worker(args.gpu_id, args, model_t, model_s, train_data, test_data)


def make_optimizer(opt, params):
    """Mismo criterio que main2.py:make_optimizer, para usar el optimizer/lr resueltos
    por best_hyperparameters (main2.py) en vez de un Adam(lr=0.001) fijo."""
    if opt.optimizer == 'adamw':
        return optim.AdamW(params, lr=opt.lr, betas=(0.9, 0.999), weight_decay=1e-3)
    elif opt.optimizer == 'sgd':
        return optim.SGD(params, lr=opt.lr, momentum=0.9, weight_decay=1e-3)
    else:
        return optim.Adam(params, lr=opt.lr, betas=(0.9, 0.999), weight_decay=1e-3)


def main():
    opt = parse_option()
 
    class_num_map = {
        'cifar100': 100,
        'tinyimagenet': 200
    }
    
    n_cls = class_num_map[opt.dataset]
    print(opt.dataset, opt.model)
    if opt.dataset == 'cifar100':
        train_data, test_data, n_c = load_cifar100(batch_size=opt.batch_size)
    else:
        train_data, test_data, n_c = load_tinyimagenet(batch_size=opt.batch_size)
    
    if opt.model == 'resnet50':
        model_t = create_resnet50_transferlearning(n_c)
        model_s = create_resnet50_transferlearning(n_c)
        # load the weights, please add it here
    else:
        model_t = create_squeezenet1_1_transferlearning(n_c)
        model_s = create_squeezenet1_1_transferlearning(n_c)
        # load the weights, please add it here, for squeezenet
    model_s.prune(l1, rate=opt.p_ratio)
    main_worker(opt.gpu_id, opt, model_t, model_s, train_data, test_data, opt.p_ratio)
    model_s.apply_pruning()

def main_worker(gpu, opt, model_t, model_s, train_data, test_data):
    global best_acc, total_time
    best_acc = 0
    opt.gpu = int(gpu)
    opt.gpu_id = int(gpu)
    
    #model_s.prune(l1, rate=opt.p_ratio)
    #model_s.apply_pruning()

    for image, label in train_data:
        data = image
        break
    model_t.eval()
    model_s.eval()
    feat_t, _ = model_t.get_the_features_and_forward(data)
    feat_s, _ = model_s.get_the_features_and_forward(data)
   
    feat_t = [f.view(opt.batch_size, -1) for f in feat_t]
    feat_s = [f.view(opt.batch_size, -1) for f in feat_s]

    module_list = nn.ModuleList([])
    module_list.append(model_s)
    trainable_list = nn.ModuleList([])
    trainable_list.append(model_s)

    criterion_cls = nn.CrossEntropyLoss()
    criterion_div = DistillKL(opt.kd_T)
    if opt.distill == 'semckd':
        s_n = [f.shape[1] for f in feat_s[1:-1]]
        t_n = [f.shape[1] for f in feat_t[1:-1]]
        
        criterion_kd = SemCKDLoss()
        self_attention = SelfA(len(feat_s)-2, len(feat_t)-2, opt.batch_size, s_n, t_n, simple=opt.simple)
        module_list.append(self_attention)
        trainable_list.append(self_attention)
    else:
        raise NotImplementedError(opt.distill)

    criterion_list = nn.ModuleList([])
    criterion_list.append(criterion_cls)    # classification loss
    criterion_list.append(criterion_div)    # KL divergence loss, original knowledge distillation
    criterion_list.append(criterion_kd)     # other knowledge distillation loss

    module_list.append(model_t)
    
    if torch.cuda.is_available():
        criterion_list.cuda()
        module_list.cuda()
        cudnn.benchmark = True

    optimizer = make_optimizer(opt, trainable_list.parameters())
 
    # routine
    for epoch in range(1, opt.epochs + 1):
        torch.cuda.empty_cache()

        train(epoch, train_data, module_list, criterion_list, optimizer, opt)
        opt.gpu
        test_acc = validate(test_data, model_s, criterion_cls, opt)        
        if best_acc < test_acc:
            best_acc = test_acc
            epochs_without_improve = 0
        else:
            epochs_without_improve += 1
            if epochs_without_improve > opt.patience:
                return model_s, best_acc
    # This best accuracy is only for printing purpose.
    return model_s, best_acc

if __name__ == '__main__':
    main()
