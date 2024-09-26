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
    
    def forward_first_pass(self, x):
        self.output = torch.matmul(x, self.fc.weight.transpose(0,1))
        if self.fc.bias is not None and not isinstance(self.fc.bias, bool):  
            return self.output + self.fc.bias
        return self.output

    def forward_with_pruning(self, x):
        self.pruning_method(fc=self.fc, inputs=x, outputs=self.output, pruning_rate=self.pruning_rate,
                            colab_f=self.colab, n_samples_for_colab=self.n_samples_for_colab)
        return self.fc(x)

    def prune_without_input(self, method, rate=0.5):
        method(fc=self.fc, pruning_rate=rate)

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
        if method == l1 or method == random:
            for fc in self.fc_layers:
                fc.prune_without_input(method=method, rate=rate)
            return
            
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.to(device)
        input_data = input_data.to(device)

        self.eval()
        with torch.no_grad():
            for fc in self.fc_layers:
                fc.forward = fc.forward_first_pass
            if n_samples_for_colab < input_data.shape[0]:
                self.forward(input_data[:n_samples_for_colab])
            else:
                self.forward(input_data)
            for fc in self.fc_layers:
                fc.make_prunable(method, rate=rate, colab_f=colab_f, n_samples_for_colab=n_samples_for_colab)
                #fc.outputs = None
            self.forward(input_data)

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

def l1(*, fc, pruning_rate):
    prune.l1_unstructured(fc, name='weight', amount=pruning_rate)
    prune.remove(fc, 'weight')

def random(*, fc, pruning_rate):
    prune.random_structured(fc, name='weight', amount=pruning_rate)
    prune.remove(fc, 'weight')

def iap(*, fc, inputs, outputs=None, pruning_rate=0.1, colab_f=None, n_samples_for_colab=50):
    device = torch.device('cuda' if fc.weight.is_cuda else 'cpu')
    inputs = inputs.cpu().numpy()
    w_cpu = fc.weight.data.cpu().numpy()

    if colab_f is not None:
        if n_samples_for_colab < inputs.shape[0]:
            inputs_for_colab = np.copy(inputs[:n_samples_for_colab])
        else:
            inputs_for_colab = np.copy(inputs)
    if len(inputs.shape) > 2:
        inputs = inputs.reshape((-1,inputs.shape[-1]))

    x_avg = np.average(np.abs(inputs), axis=0, keepdims=True)
    w_contribution = np.abs(x_avg * w_cpu)
    if fc.bias is not None and not isinstance(fc.bias, bool):
        b_cpu = fc.bias.data.cpu().numpy()
        w_contribution = np.concatenate((w_contribution, np.expand_dims(b_cpu, axis=1)), axis=1)

    mask = exact_rate(w_contribution, pruning_rate)
    if fc.bias is not None and not isinstance(fc.bias, bool):            
        fc.bias.data = torch.tensor(b_cpu * mask[:,-1], device=device)
        mask = mask[:,:-1]

    if colab_f is None:
        w_cpu = w_cpu * mask
        fc.weight.data = torch.tensor(w_cpu, device=device)
        return

    if len(inputs_for_colab.shape) > 2:
        inputs_for_colab = inputs_for_colab.reshape((-1,inputs_for_colab.shape[-1]))
        outputs = outputs.reshape((-1,outputs.shape[-1]))
    w_cpu = colab_f(w_cpu, mask, inputs_for_colab, outputs, device=device) * mask
    fc.weight.data = torch.tensor(w_cpu, device=device)
    return

def iap_paper(*, fc, inputs, outputs=None, pruning_rate=0.1, colab_f=None, n_samples_for_colab=50):
    device = torch.device('cuda' if fc.weight.is_cuda else 'cpu')
    inputs = inputs.cpu().numpy()
    w_cpu = fc.weight.data.cpu().numpy()

    if colab_f is not None:
        if n_samples_for_colab < inputs.shape[0]:
            inputs_for_colab = np.copy(inputs[:n_samples_for_colab])
        else:
            inputs_for_colab = np.copy(inputs)
    if len(inputs.shape) > 2:
        inputs = inputs.reshape((-1,inputs.shape[-1]))

    numerator = np.average(np.abs(np.einsum('ij,kj->ikj',inputs, w_cpu)), axis=0)
    denominator = np.sum(numerator, axis=0, keepdims=True)
    if fc.bias is not None and not isinstance(fc.bias, bool):   
        bias = fc.bias.cpu().numpy()
        denominator = denominator + np.expand_dims(bias, axis=1)

    w_contribution = numerator / denominator
    mask = exact_rate(w_contribution, pruning_rate)

    if colab_f is None:
        w_cpu = w_cpu * mask
        fc.weight.data = torch.tensor(w_cpu, device=device)
        return
    
    if len(inputs_for_colab.shape) > 2:
        inputs_for_colab = inputs_for_colab.reshape((-1,inputs_for_colab.shape[-1]))
        outputs = outputs.reshape((-1,outputs.shape[-1]))
    w_cpu = colab_f(w_cpu, mask, inputs_for_colab, outputs, device=device) * mask
    fc.weight.data = torch.tensor(w_cpu, device=device)
    return

def solve(a, b, device=None):
    if isinstance(device, str):
        device = torch.device(device)
    if device.type == "cuda":
        sol = torch.linalg.lstsq(torch.tensor(a, device=device), torch.tensor(b, device=device), rcond=0.001)[0]
        return sol.cpu().detach().numpy()
    sol = np.linalg.lstsq(a.T, b, rcond=0.001)
    return sol[0]

def colab(w, mask, samples, outputs=None, device="cpu"):
    w, mask = w.T, mask.T
    nrows, ncols = w.shape
    nsamples, nrows = samples.shape
    for i in range(ncols):
        mask_col = mask[:, i]
        a = np.copy(samples[:, mask_col[:]])
        b = np.copy(samples[:, mask_col[:]==0])
        if b.size < 1:
            continue
        alpha = solve(a, b, device=device)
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

def colab_manel(w, mask, samples, outputs, device="cpu"):
    w, mask = w.T, mask.T
    nrows, ncols = w.shape
    nsamples, nrows = samples.shape
    if outputs is None:
        outputs = np.matmul(samples, w)
    for i in range(ncols):
        mask_col = mask[:, i]
        a = np.copy(samples[:, mask_col[:]])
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
    return w.T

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