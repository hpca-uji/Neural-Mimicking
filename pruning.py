import torch
import torch.nn as nn
import torch.nn.utils.prune as prune
import numpy as np
import time
#from numba import njit, prange

from base import *

class FCPrune(nn.Module):
    def __init__(self, in_features, out_features, bias=True):
        super(FCPrune, self).__init__()
        self.in_features = in_features
        self.out_features = out_features

        self.fc = nn.Linear(in_features, out_features, bias=bias)
        self.weight = self.fc.weight
        self.bias = self.fc.bias
        self.mask = torch.ones_like(self.fc.weight)
        self.pruning_rate = 0.0
        self.make_noprunable()

    def make_prunable(self, method, rate=0.5):
        self.forward = self.forward_with_pruning
        self.pruning_method = method
        self.pruning_rate = rate

    def prune_without_input(self, method, rate=0.5):
        method(fc=self.fc, pruning_rate=rate)
    
    def make_noprunable(self):
        self.forward = self.forward_default
        self.output = None

    def apply_pruning(self):
        prune.remove(self.fc, "weight")
        if hasattr(self.fc, "bias_mask"): 
            prune.remove(self.fc, "bias") 

    def forward_default(self, x):
        return self.fc(x)
    
    def forward_store_outputs(self, x):
        self.output = torch.matmul(x, self.fc.weight.transpose(0,1))
        if self.fc.bias is not None and not isinstance(self.fc.bias, bool):  
            return self.output + self.fc.bias
        return self.output

    def forward_with_pruning(self, x):
        self.pruning_method(fc=self.fc, pruning_rate=self.pruning_rate, inputs=x, outputs=self.output)
        return self.fc(x)

    def count_ratio(self):
        w = self.fc.weight.data.cpu().numpy()
        total_ele = w.numel()
        zero_ele = torch.sum(w == 0).item()
        if self.fc.bias is not None and not isinstance(self.fc.bias, bool):   
            b = self.fc.bias.cpu().numpy()
            total_ele += b.numel()
            zero_ele += torch.sum(b == 0).item()

        z_r = zero_ele / total_ele
        print('zero is', z_r)

class PruningModel(Model):
    def __init__(self):
        super(PruningModel, self).__init__()
        self.fc_layers = []

    def prune(self, method, rate=0.5, input_data=None, collab_f=None, input_data_for_collab=None):
        self.eval()
        with torch.no_grad():
            # Get the model and input to device
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            self.to(device)
            if input_data is not None:
                input_data = input_data.to(device)
            if input_data_for_collab is not None:
                input_data_for_collab = input_data_for_collab.to(device)

            # Store outputs for collab
            if collab_f is not None:
                for fc in self.fc_layers:
                    fc.forward = fc.forward_store_outputs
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
                fc.apply_pruning()

        self.train()
        for fc in self.fc_layers:
            fc.make_noprunable()

    def check_pruning_rate(self):
        zeros = 0
        total = 0
        for param in self.parameters():
            if param is not None:
                numel = param.numel() 
                zeros += numel - param.nonzero().size(0)
                total += numel
        if total > 0:
            zeros = zeros / total
        return zeros

def l1(fc, pruning_rate=0.1, inputs=None, outputs=None):
    prune.l1_unstructured(fc, name='weight', amount=pruning_rate)

def random(fc, pruning_rate=0.1, inputs=None, outputs=None):
    prune.random_structured(fc, name='weight', amount=pruning_rate)

def iap(fc, pruning_rate=0.1, inputs=None, outputs=None):
    device = torch.device('cuda' if fc.weight.is_cuda else 'cpu')
    inputs = inputs.cpu().numpy()
    w_cpu = fc.weight.data.cpu().numpy()

    if len(inputs.shape) > 2:
        inputs = inputs.reshape((-1,inputs.shape[-1]))

    x_avg = np.average(np.abs(inputs), axis=0, keepdims=True)
    w_contribution = np.abs(x_avg * w_cpu)
    if fc.bias is not None and not isinstance(fc.bias, bool):
        b_cpu = fc.bias.data.cpu().numpy()
        w_contribution = np.concatenate((w_contribution, np.expand_dims(b_cpu, axis=1)), axis=1)

    mask = exact_rate(w_contribution, pruning_rate)
    if fc.bias is not None and not isinstance(fc.bias, bool):
        prune.custom_from_mask(fc, "bias", mask=torch.tensor(mask[:,-1], device=device))
        mask = mask[:,:-1]
    prune.custom_from_mask(fc, "weight", mask=torch.tensor(mask, device=device))

def iap_paper(fc, pruning_rate=0.1, inputs=None, outputs=None):
    device = torch.device('cuda' if fc.weight.is_cuda else 'cpu')
    inputs = inputs.cpu().numpy()
    w_cpu = fc.weight.data.cpu().numpy()

    if len(inputs.shape) > 2:
        inputs = inputs.reshape((-1,inputs.shape[-1]))

    numerator = np.average(np.abs(np.einsum('ij,kj->ikj',inputs, w_cpu)), axis=0)
    denominator = np.sum(numerator, axis=0, keepdims=True)
    if fc.bias is not None and not isinstance(fc.bias, bool):   
        bias = fc.bias.cpu().numpy()
        denominator = denominator + np.expand_dims(bias, axis=1)

    w_contribution = numerator / denominator
    mask = exact_rate(w_contribution, pruning_rate)
    if fc.bias is not None and not isinstance(fc.bias, bool):
        prune.custom_from_mask(fc, "bias", mask=torch.tensor(mask[:,-1], device=device))
        mask = mask[:,:-1]
    prune.custom_from_mask(fc, "weight", mask=torch.tensor(mask, device=device))

def solve(a, b, device=None):
    if isinstance(device, str):
        device = torch.device(device)
    if device.type == "cuda":
        sol = torch.linalg.lstsq(torch.tensor(a, device=device), torch.tensor(b, device=device), rcond=0.001)[0]
        return sol.cpu().detach().numpy()
    sol = np.linalg.lstsq(a.T, b, rcond=0.001)
    return sol[0]

def solver_gradientdescent(A, b, x, lr=0.0001, minloss=0.001, maxiter=1000):
    m = A.shape[0]
    At = A.transpose()
    for _ in range(maxiter):
        hypothesis = np.dot(A, x)
        loss = hypothesis - b
        cost = np.sum(loss ** 2) / (2 * m)
        if cost < minloss:
            break
        # avg gradient per example
        gradient = np.dot(At, loss) / m
        # update
        x = x - lr * gradient
    return x

def neural_collaboration(fc, pruning_rate=0.1, inputs=None, outputs=None):
    device = torch.device('cuda' if fc.weight.is_cuda else 'cpu')
    w = fc.weight_orig.data.cpu().numpy()
    mask = fc.weight_mask.data.cpu().numpy().astype(bool)
    inputs = inputs.data.cpu().numpy().reshape((-1,inputs.shape[-1]))
    outputs = outputs.data.cpu().numpy().reshape((-1,outputs.shape[-1]))

    w, mask = w.T, mask.T
    nrows, ncols = w.shape
    nsamples, nrows = inputs.shape
    for i in range(ncols):
        mask_col = mask[:, i]
        a = np.copy(inputs[:, mask_col[:]])
        b = outputs[:,i]
        if a.size < 1:
            continue
        w_new = solve(a, b, device=device)
        index_j = 0
        for j in range(nrows):
            if mask_col[j]:
                w[j,i] = w_new[index_j]
                index_j += 1
            else:
                w[j,i] = 0
    
    fc.weight_orig.data = torch.tensor(w.T, device=device)

# @njit(parallel=True)
# def neural_collaboration_parallel(fc, pruning_rate=0.1, inputs=None, outputs=None):       
#     device = torch.device('cuda' if fc.weight.is_cuda else 'cpu')
#     w = fc.weight_orig.data.cpu().numpy()
#     mask = fc.weight_mask.data.cpu().numpy().astype(bool)
#     inputs = inputs.data.cpu().numpy().reshape((-1,inputs.shape[-1]))
#     outputs = outputs.data.cpu().numpy().reshape((-1,outputs.shape[-1]))

#     w, mask = w.T, mask.T
#     nrows, ncols = w.shape
#     nsamples, nrows = inputs.shape
    
#     for i in prange(ncols):
#         mask_col = mask[:, i]
#         a = np.copy(inputs[:, mask_col[:]])
#         b = outputs[:,i]
#         if a.size < 1:
#             return
#         w_new = solve(a, b, device=device)
#         index_j = 0
#         for j in range(nrows):
#             if mask_col[j]:
#                 w[j,i] = w_new[index_j]
#                 index_j += 1
#             else:
#                 w[j,i] = 0

#     fc.weight_orig.data = torch.tensor(w.T, device=device)

def exact_rate(w, pruning_rate):
    q = np.quantile(w, pruning_rate, overwrite_input=False)
    mask_low = w >= q
    mask_high = w > q
    mask_equals = mask_low ^ mask_high
    n_equals = np.count_nonzero(mask_equals)
    if (n_equals / w.size) > 0.05:
        remaining_percentage = (pruning_rate * w.size - w.size + np.count_nonzero(mask_low)) / n_equals
        mask_random = np.random.rand(*w.shape) < remaining_percentage
        mask_equals = mask_equals * mask_random
        mask_high = mask_low * (mask_equals - 1)
    return mask_high