import torch
import torch.nn as nn
import torch.nn.utils.prune as prune
import numpy as np
import time
from sklearn.linear_model import Lasso

from thop import profile
import copy
from .base import *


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
        self.core_flops = [0]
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
        if hasattr(self.fc, "weight_mask"):
            prune.remove(self.fc, "weight")
        if hasattr(self.fc, "bias_mask"): 
            prune.remove(self.fc, "bias") 

    def forward_default(self, x):
        return self.fc(x)
    
    def forward_store_outputs(self, x):
        output = torch.matmul(x, self.fc.weight.transpose(0,1))
        max_size = output.shape[1]*10
        if output.shape[0] > max_size:
            self.output = output[:max_size]
        else:
            self.output = output
        self.output = self.output.to(torch.device('cpu'))
        if self.fc.bias is not None and not isinstance(self.fc.bias, bool):
            return output + self.fc.bias
        return output

    def forward_with_pruning(self, x):
        self.pruning_method(fc=self.fc, pruning_rate=self.pruning_rate, inputs=x, outputs=self.output, core_flops=self.core_flops)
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
    def __init__(self, model=None):
        super(PruningModel, self).__init__()
        self.fc_layers = []
        if model is not None:
            self.model = model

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
                original_output = self.forward(input_data_for_collab) # Remove output = 
                _, original_output = torch.max(original_output, 1) # Remove

            # Prune
            if input_data is not None:
                for fc in self.fc_layers:
                    fc.make_prunable(method, rate=rate)
                self.forward(input_data)
            else:
                for fc in self.fc_layers:
                    if fc.output is not None:
                        fc.prune_without_input(method, rate=rate)
                
            # Recover with collab
            if collab_f is not None:
                for fc in self.fc_layers:
                    if fc.output is not None:
                        w_clone = torch.clone(fc.fc.weight_orig.data) # Remove

                        fc.make_prunable(collab_f, rate=rate)
                        output = self.forward(input_data_for_collab) # Remove output = and change indent

                        _, output = torch.max(output, 1) # Remove
                        acc = (output == original_output).sum().item() / original_output.size(0) # Remove
                        if acc < 0.15: # Remove
                            fc.fc.weight_orig.data = w_clone # Remove

                #t1 = time.time()
                #print(f"Time in forward collab: {(time.time()-t1):.2f}")

        self.train()
        for fc in self.fc_layers:
            fc.make_noprunable()

    def apply_pruning(self):
        for fc in self.fc_layers:
            fc.apply_pruning()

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
    
    def check_core_flops(self):
        total = 0
        for fc in self.fc_layers:
            total += fc.core_flops[0]
        return total
    
    '''
    def check_forward_flops(self, model):
        input = torch.randn(1, 3, 32, 32).cuda()
        temp_model = copy.deepcopy(model)
        flops, params = profile(temp_model, inputs=(input, ))
        return flops
    '''

    def forward(self, x):
        return self.model(x)

def l1(fc, pruning_rate=0.1, inputs=None, outputs=None):
    prune.l1_unstructured(fc, name='weight', amount=pruning_rate)

def random(fc, pruning_rate=0.1, inputs=None, outputs=None):
    prune.random_unstructured(fc, name='weight', amount=pruning_rate)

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

def svd_flops(Mat):
    level = 1000000000
    m, n = Mat.shape
    if m < n:
        m, n = n, m
    return (4 * m * n**2 + 8 * n**3) / level

def gmm_flops(Mat_a, Mat_b):
    level = 1000000000
    if len(Mat_a.shape) > 1:
        m, k = Mat_a.shape
    else:
        m, = Mat_a.shape
        k = 1
    if len(Mat_b.shape) > 1:
        k, n = Mat_b.shape
    else:
        k, = Mat_b.shape
        n = 1
    return (2 * m * n * k) / level

def ele_flops(Mat):
    level = 1000000000
    if len(Mat.shape) > 1:
        m, n = Mat.shape
    else:
        m, = Mat.shape
        n =1
    return (m * n) / level

def qr_flops(Mat):
    level = 1000000000
    m, n = Mat.shape
    return (2 * m * n**2 - (2 / 3) * n**3) / level

def solve_svd(A, b, rcond=0.001, device=None):
    if isinstance(device, str):
        device = torch.device(device)
    A, b = torch.tensor(A, device=device), torch.tensor(b, device=device)
    if device.type == "cuda":
        # calculate the economy sVD for the data matrix x
        #u,s,vt = torch.linalg.svd(A, full_matrices=False)
        # Mask to remove the zeroes
        #m = (torch.abs(s) / torch.max(torch.abs(s))) > rcond
        #u, s, vt = u[:,m], s[m], vt[m, :]
        # if torch.allclose(torch.mm(torch.mm(u, torch.diag(s)), vt), A, rtol=rcond, atol=1):
        #    print(A - torch.mm(torch.mm(u, torch.diag(s)), vt))
        # solve Ax = b for the best possible approximate solution
        # in terms of least squares
        #x = torch.matmul(vt.T, torch.matmul(torch.diag(1/s),torch.matmul(u.T, b)))
        
        flops = 0
        u,s,vt = torch.linalg.svd(A, full_matrices=False)
        flops += svd_flops(A)

        m = (torch.abs(s) / torch.max(torch.abs(s))) > rcond
        flops += ele_flops(s)

        u, s, vt = u[:,m], s[m], vt[m, :]
        
        dia = torch.diag(1/s)
        flops += ele_flops(dia)
        
        utb = torch.matmul(u.T, b)
        flops += gmm_flops(u.T, b)

        utbs = torch.matmul(dia, utb)
        flops += gmm_flops(dia, utb)
        
        x = torch.matmul(vt.T, utbs)
        flops += gmm_flops(vt.T, utbs)

        #x = torch.matmul(vt.T, torch.matmul(torch.diag(1/s),torch.matmul(u.T, b)))
        
        '''
        flops = 0 
        m, n = A.shape
        k = int(min(m, n) / 2) + 9
        ome = torch.randn(n, k).cuda()
        Y = A @ ome
        flops += gmm_flops(A, ome)
        
        for i in range(2):
            #if not torch.isinf(Y).any() or not torch.isnan(Y).any():
            #    print('Y is not valid')
            #    exit()

            A_tmp = A.T @ Y
            flops += gmm_flops(A.T, Y)
            #Y = A @ (A.T @ Y)
            Y = A @ A_tmp
            flops += gmm_flops(A, A_tmp)
            Y = Y / torch.linalg.matrix_norm(Y)
            flops += ele_flops(Y)

        Q, _ = torch.linalg.qr(Y)
        flops += qr_flops(Y)

        B = Q.T @ A
        flops += gmm_flops(Q.T, A)

        U_B, S, V = torch.linalg.svd(B, full_matrices=False)
        flops += svd_flops(B)

        U = Q @ U_B
        flops += gmm_flops(Q, U_B)

        utb = torch.matmul(U.T, b)
        flops += gmm_flops(U.T, b)

        dia = torch.diag(1/S)
        flops += ele_flops(dia)

        utbs = torch.matmul(dia, utb)
        flops += gmm_flops(dia, utb)

        x = torch.matmul(V.T, utbs)
        flops += gmm_flops(V.T, utbs)
        '''
        #x = torch.matmul(V.T, torch.matmul(torch.diag(1/S),torch.matmul(U.T, b)))
        return x.cpu().detach().numpy(), flops
    
    sol = torch.linalg.lstsq(A, b, rcond=rcond, driver="gelsd") 
    return sol[0].cpu().detach().numpy()

def solve(a, b, rcond=0.01, device=None):
    if isinstance(device, str):
        device = torch.device(device)
    if device.type == "cuda":
        sol = torch.linalg.lstsq(torch.tensor(a, device=device), torch.tensor(b, device=device), rcond=rcond)[0]
        return sol.cpu().detach().numpy()
    sol = np.linalg.lstsq(a, b, rcond=rcond)
    return sol[0]

def solver_gradientdescent(A, b, x, mask, lr=0.1, minloss=0.001, maxiter=1000):
    m = A.shape[0]
    At = A.t()
    lr = lr / m
    minloss = minloss * 2 * m
    for _ in range(maxiter):
        hypothesis = torch.matmul(A, x)
        loss = hypothesis - b
        # cost = torch.sum(loss ** 2)
        # if cost < minloss:
        #     break
        # avg gradient per example
        gradient = torch.matmul(At, loss)
        gradient = torch.clip(gradient, min=-1, max=1)
        # update
        x = x - lr * torch.mul(gradient, mask)
    return x

def neural_collaboration(fc, pruning_rate=0.1, inputs=None, outputs=None, core_flops=None):
    device = torch.device('cuda' if fc.weight.is_cuda else 'cpu')
    w = fc.weight_orig.data.cpu().numpy()
    mask = fc.weight_mask.data.cpu().numpy().astype(bool)
    inputs = inputs.data.cpu().numpy().reshape((-1,inputs.shape[-1]))
    outputs = outputs.data.cpu().numpy().reshape((-1,outputs.shape[-1]))

    w, mask = w.T, mask.T
    nrows, ncols = w.shape
    nsamples, ncols = outputs.shape

    #core_flops = 0
    if inputs.shape[0] > nsamples:
        inputs = inputs[:nsamples]
    for i in range(ncols):
        mask_col = mask[:, i]
        a = np.copy(inputs[:, mask_col])
        b = outputs[:,i]
        if a.size < 1:
            continue
        if np.isnan(a).any():
            continue
        w_new, flops = solve_svd(a, b, device=device)
        core_flops[0] += flops
        index_j = 0
        for j in range(nrows):
            if mask_col[j]:
                w[j,i] = w_new[index_j]
                index_j += 1
            else:
                w[j,i] = 0
    
    fc.weight_orig.data = torch.tensor(w.T, device=device)

def neural_collaboration_parallel(fc, pruning_rate=0.1, inputs=None, outputs=None):      
    device = torch.device('cuda' if fc.weight.is_cuda else 'cpu')
    w = fc.weight_orig.data.to(device).t()
    mask = fc.weight_mask.data.to(device).t()
    w = torch.mul(w, mask)
    inputs = inputs.data.to(device).reshape((-1, inputs.shape[-1]))
    outputs = outputs.data.to(device).reshape((-1, outputs.shape[-1]))
    w_new = solver_gradientdescent(inputs, outputs, w, mask)
    fc.weight_orig.data = torch.tensor(w_new.t(), device=device)

def lasso(fc, pruning_rate=0.1, inputs=None, outputs=None):   
    device = torch.device('cuda' if fc.weight.is_cuda else 'cpu')
    inputs = inputs.data.cpu().numpy().reshape((-1,inputs.shape[-1]))
    outputs = outputs.data.cpu().numpy().reshape((-1,outputs.shape[-1]))
    fit_intercept = False
    if fc.bias is not None and not isinstance(fc.bias, bool):
        fit_intercept = True

    alpha = pruning_rate / 10
    for _ in range(100):
        lasso = Lasso(alpha=alpha, max_iter=1000, tol=0.001, fit_intercept=fit_intercept)  # Set alpha to control sparsity level
        lasso.fit(inputs, outputs)

        w = lasso.coef_
        total_ele = w.size
        zero_ele = np.sum(w == 0).item()
        if fit_intercept:
            bias = lasso.intercept_
            total_ele += bias.size
            zero_ele += np.sum(bias == 0).item()
        current_rate = zero_ele / total_ele
        if np.abs(current_rate - pruning_rate) < 0.01:
            break
        if current_rate < pruning_rate:
            alpha += 0.0005
        else:
            alpha -= 0.0005

    fc.weight_orig.data = torch.tensor(w, device=device)
    if fit_intercept:
        fc.bias_orig.data = torch.tensor(bias, device=device)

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
