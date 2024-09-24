import torch
import torch.nn as nn
import torch.nn.utils.prune as prune
import numpy as np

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

    def make_prunable(self, method, rate=0.5, colab_f=None, n_samples_for_colab=5000):
        self.forward = self.forward_with_pruning
        self.pruning_method = method
        self.pruning_rate = rate
        self.colab = colab_f
        self.n_samples_for_colab = n_samples_for_colab
    
    def make_noprunable(self):
        self.forward = self.forward_default

    def forward_default(self, x):
        return self.fc(x)

    def forward_with_pruning(self, x):
        self.pruning_method(fc=self.fc, inputs=x, pruning_rate=self.pruning_rate,
                            colab=self.colab, n_samples_for_colab=self.n_samples_for_colab)
        return self.fc(x)

    def prune_l1(self, rate=0.5):
        """Prune weights by zeroing out those below the threshold."""
        prune.l1_unstructured(self.fc, name='weight', amount=rate)
        prune.remove(self.fc, 'weight')

    def count_ratio(self):
        inputs = inputs.cpu().numpy()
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

    def prune(self, method, rate=0.5, input_data=None, colab_f="", n_samples_for_colab=5000):
        if method == l1:
            for fc in self.fc_layers:
                fc.prune_l1(rate=rate)
            return
            
        for fc in self.fc_layers:
            fc.make_prunable(method, rate=rate, colab_f=colab_f, n_samples_for_colab=n_samples_for_colab)

        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.to(device)
        input_data = input_data.to(device)
        self.eval()
        with torch.no_grad():
            self.forward(input_data)

        self.train()
        for fc in self.fc_layers:
            fc.make_noprunable()

def l1():
    # Name holder
    pass

def iap(*, fc, inputs, pruning_rate, colab, n_samples_for_colab):
    device = torch.device('cuda' if fc.weight.is_cuda else 'cpu')
    inputs = inputs.cpu().numpy()
    w_cpu = fc.weight.data.cpu().numpy()
    x_avg = np.average(np.abs(inputs), axis=0, keepdims=True)
    w_contribution = np.abs(x_avg * w_cpu)
    if fc.bias is not None and not isinstance(fc.bias, bool):
        b_cpu = fc.bias.data.cpu().numpy()
        w_contribution = np.concatenate((w_contribution, np.expand_dims(b_cpu, axis=1)), axis=1)

    q = np.quantile(w_contribution, pruning_rate, overwrite_input=False)
    mask = w_contribution > q
    if fc.bias is not None and not isinstance(fc.bias, bool):            
        fc.bias.data = torch.tensor(b_cpu * mask[:,-1], device=device)
        mask = mask[:,:-1]

    if colab is None:
        fc.weight.data = torch.tensor(w_cpu * mask, device=device)
        return

    if n_samples_for_colab > inputs.shape[0]:
        inputs = inputs[:n_samples_for_colab]
    fc.weight.data = torch.tensor(colab(w_cpu, mask, inputs) * mask, device=device)
    return

def iap_paper(*, fc, inputs, pruning_rate):
    device = torch.device('cuda' if fc.weight.is_cuda else 'cpu')
    inputs = inputs.cpu().numpy()
    w_cpu = fc.weight.data.cpu().numpy()
    numerator = np.average(np.abs(np.einsum('ij,kj->ikj',inputs, w_cpu)), axis=0)
    denominator = np.sum(numerator, axis=0, keepdims=True)
    if fc.bias is not None and not isinstance(fc.bias, bool):   
        bias = fc.bias.cpu().numpy()
        denominator = denominator + np.expand_dims(bias, axis=1)

    w_contribution = numerator / denominator
    q = np.quantile(w_contribution, pruning_rate, overwrite_input=False)
    mask = w_contribution > q
    fc.weight.data = torch.tensor(w_cpu * mask, device=device)
    return

def solve(a, b):
    sol = np.linalg.lstsq(a, b, rcond=0.001)
    return sol[0]

def colab(w, mask, samples):
    w, mask = w.T, mask.T
    nrows, ncols = w.shape
    nsamples, nrows = samples.shape
    zeros = np.zeros((nsamples,))
    for i in range(ncols):
        mask_col = mask[:, i]
        a = [] #np.copy(samples)
        b = []
        for j in range(nrows):
            if not mask_col[j]:
                b += [np.copy(samples[:, j])]
                #a[:, j] = zeros
            else:
                a += [np.copy(samples[:, j])]
        a = np.array(a).transpose()
        b = np.array(b).transpose()
        if b.size < 1:
            continue
        #print(a.shape, b.shape)
        alpha = solve(a, b)
        index_j = 0
        for j in range(nrows):
            if not mask_col[j]:
                alpha_index = 0
                for k in range(nrows):
                    if mask_col[k]:
                        w[k, i] += alpha[alpha_index, index_j] * w[j, i]
                        alpha_index += 1

                index_j += 1
    return w.T

def colab_manel(w, mask, samples):
    w, mask = w.T, mask.T
    nrows, ncols = w.shape
    nsamples, nrows = samples.shape
    outputs = np.matmul(samples, w)
    for i in range(ncols):
        mask_col = mask[:, i]
        a = []
        for j in range(nrows):
            if mask_col[j]:
                a += [np.copy(samples[:, j])]
        a = np.array(a).transpose()
        b = outputs[:,i]
        if a.size < 1:
            continue
        w_new = solve(a, b)
        index_j = 0
        for j in range(nrows):
            if mask_col[j]:
                w[j,i] = w_new[index_j]
                index_j += 1
            else:
                w[j,i] = 0
    return w.T
