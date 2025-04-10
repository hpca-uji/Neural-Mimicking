from __future__ import print_function, division

import sys
import time
import torch

from .util import AverageMeter, accuracy, reduce_tensor

def train_distill(epoch, train_loader, module_list, criterion_list, optimizer, opt):
    """One epoch distillation"""
    # set modules as train()
    for module in module_list:
        module.train()
    # set teacher as eval()
    module_list[-1].eval()

    criterion_cls = criterion_list[0]
    criterion_div = criterion_list[1]
    criterion_kd = criterion_list[2]

    model_s = module_list[0]
    model_t = module_list[-1]
    
    for name, module in model_s.named_modules():
        if hasattr(module, 'weight_mask'):
            module.weight = module.weight.to(module.weight_mask.device)
    
    for name, module in model_t.named_modules():
        if hasattr(module, 'weight_mask'):
            module.weight = module.weight.to(module.weight_mask.device)
 
    batch_time = AverageMeter()
    data_time = AverageMeter()
    losses = AverageMeter()

    n_batch = len(train_loader)

    end = time.time()
    for idx, data in enumerate(train_loader):
        data_time.update(time.time() - end)

        input, target = data
        if opt.distill == 'semckd' and input.shape[0] < opt.batch_size:
            continue

        if opt.gpu is not None:
            input = input.cuda(0, non_blocking=True)
            target = target.cuda(0, non_blocking=True)

        # ===================forward=====================
        feat_s, logit_s = model_s.get_the_features_and_forward(input)
        with torch.no_grad():
            feat_t, logit_t = model_t.get_the_features_and_forward(input)
            feat_t = [f.detach() for f in feat_t]
       
        feat_t = [f.view(opt.batch_size, -1) for f in feat_t]
        feat_s = [f.view(opt.batch_size, -1) for f in feat_s]

        # cls + kl div
        loss_cls = criterion_cls(logit_s, target)
        loss_div = criterion_div(logit_s, logit_t)
        
        # other kd beyond KL divergence
        if opt.distill == 'semckd':
            s_value, f_target, weight = module_list[1](feat_s[1:-1], feat_t[1:-1])
            loss_kd = criterion_kd(s_value, f_target, weight)
        else:
            raise NotImplementedError(opt.distill)

        loss = opt.gamma * loss_cls + opt.alpha * loss_div + opt.beta * loss_kd
        losses.update(loss.item(), input.size(0))

        acc_tr = accuracy(logit_s, target)
        batch_time.update(time.time() - end)
        end = time.time()

        # ===================backward=====================
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()        

        # print info
        # print('Epoch: [{0}][{1}/{2}]\t'
        #         'GPU {3}\t'
        #         'Time {batch_time.val:.3f} ({batch_time.avg:.3f})\t'
        #         'Data {data_time.val:.3f} ({data_time.avg:.3f})\t'
        #         'Loss {loss.avg:.4f}\t'
        #         'Acc@1 {4}'.format(
        #         epoch, idx, n_batch, opt.gpu, acc_tr, loss=losses,
        #         batch_time=batch_time, data_time=data_time))
    return acc_tr


def validate(val_loader, model, criterion, opt):
    """validation"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for data in val_loader:
            images, labels = data[0].to(device), data[1].to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    acc = 100 * correct / total
    
    #print(f"Acc. on test: {acc:.3f}%", flush=True)
    return acc
