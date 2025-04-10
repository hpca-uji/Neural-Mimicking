import torch
import torch.nn as nn
import torch.nn.utils.prune as prune
import numpy as np
import scipy.optimize as opt
from torch.autograd import Variable
from torch.optim import LBFGS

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
        max_size = x.shape[1]*self.store_outputs_factor
        if output.shape[0] > max_size:
            self.output = output[:max_size]
        else:
            self.output = output
        self.output = self.output.to(torch.device('cpu'))
        if self.fc.bias is not None and not isinstance(self.fc.bias, bool):
            return output + self.fc.bias
        return output

    def forward_with_pruning(self, x):
        self.pruning_method(fc=self.fc, pruning_rate=self.pruning_rate, inputs=x, outputs=self.output)
        return self.fc(x)
    
    def forward_get_size(self, x):
        output = self.fc(x)
        print(f"Batch,in,out;{x.shape[0]};{x.shape[1]};{output.shape[1]};")
        return output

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

    def prune(self, method, rate=0.5, input_data=None, collab_f=None, input_data_for_collab=None, store_outputs_factor=10):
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
                    fc.store_outputs_factor = store_outputs_factor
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
            fc.make_noprunable()

    def apply_pruning(self):
        for fc in self.fc_layers:
            fc.apply_pruning()

    def forward_get_size(self, train_data, test_data):
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.to(device)
        print(f"Number of batches for training/testing: {len(train_data)}; {len(test_data)}")
        for inputs, labels in train_data:
            inputs, labels = inputs.to(device), labels.to(device)  # Move inputs and labels to the device
            for fc in self.fc_layers:
                fc.forward = fc.forward_get_size
            self.forward(inputs)
            for fc in self.fc_layers:
                fc.forward = fc.forward_default
            break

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

    def forward(self, x):
        return self.model(x)

def l1(fc, pruning_rate=0.1, inputs=None, outputs=None):
    prune.l1_unstructured(fc, name='weight', amount=pruning_rate)

def random(fc, pruning_rate=0.1, inputs=None, outputs=None):
    prune.random_unstructured(fc, name='weight', amount=pruning_rate)

def lobs_woodfury(fc, pruning_rate=0.1, inputs=None, outputs=None):
    eps = 1e-6
    # Add bias to weights an 1 to inputs
    device = fc.weight.device
    if fc.bias is not None and not isinstance(fc.bias, bool):
        bias = fc.bias.data
        wb = torch.concat((fc.weight.data, bias.view(bias.shape[0], 1)), axis=1).t()
        inputs = torch.concat((inputs, torch.ones(inputs.shape[0], 1, device=device)), axis=1)
    else:
        bias = False
        wb = torch.clone(fc.weight.data).t()

    # Compute hessian inverse matrix
    hessian = 1e6 * torch.eye(inputs.shape[1], device=device)
    batch_size = inputs.shape[0]
    i = 0
    for b in range(batch_size):
        inp = inputs[b]
        # denominator: [1,100] x [100,100] x [100,1]
        # numerator: [100,100] x [100,1] x [1,100] x [100,100]
        aux = torch.matmul(inp, hessian)
        denominator = batch_size + torch.matmul(aux, inp.t())
        numerator = torch.matmul(torch.matmul(hessian, inp.t()),aux)
        hessian = hessian - numerator * (1.0/denominator)

    # Rank weights to prune
    d_in, d_out = wb.shape
    ranks = torch.pow(wb, 2)
    for row in range(d_in):
        ranks[row, :] = ranks[row, :] / (hessian[row, row] + eps)
    ranks = ranks.flatten()
    ranks = torch.argsort(ranks)

    # Pruning
    mask = torch.ones(d_in, d_out, device=device)
    pruning_weights = int(d_in * d_out * pruning_rate)
    for i in range(pruning_weights):
        row = int(ranks[i] / d_out)
        col = int(ranks[i] % d_out)
        dw = hessian[:, row] * (-1 * wb[row, col] / (hessian[row, row] + eps))
        wb[:, col] += dw
        mask[row, col] = 0
        wb = torch.mul(wb, mask)

    wb = wb.t()
    mask = mask.t()
    if fc.bias is not None and not isinstance(fc.bias, bool):
        fc.bias.data = wb[:,-1]
        prune.custom_from_mask(fc, "bias", mask=mask[:,-1].clone().detach())
        wb = wb[:,:-1]
        mask = mask[:,:-1]
    fc.weight.data = wb
    prune.custom_from_mask(fc, "weight", mask=mask.clone().detach())

def lobs(fc, pruning_rate=0.1, inputs=None, outputs=None):
    # https://github.com/EgoRedMC/pytorch_OBS
    eps = 1e-6
    # Add bias to weights an 1 to inputs
    device = fc.weight.device
    if fc.bias is not None and not isinstance(fc.bias, bool):
        bias = fc.bias.data
        wb = torch.concat((fc.weight.data, bias.view(bias.shape[0], 1)), axis=1).t()
        inputs = torch.concat((inputs, torch.ones(inputs.shape[0], 1, device=device)), axis=1)
    else:
        bias = False
        wb = torch.clone(fc.weight.data).t()

    # Compute hessian inverse matrix
    hessian = None
    batch_size = 64
    n_batches = int(inputs.shape[0] / batch_size)
    for i in range(n_batches):
        this_hessian = inputs[i*batch_size:i*batch_size+batch_size,:,None]
        this_hessian = torch.matmul(this_hessian, torch.transpose(this_hessian, 1, 2))
        this_hessian = torch.mean(this_hessian, axis=0)
        if hessian is None:
            hessian = this_hessian
        else:
            hessian = hessian + this_hessian
    hessian = hessian / n_batches
    hessian = torch.linalg.pinv(hessian)

    # Rank weights to prune
    d_in, d_out = wb.shape
    ranks = torch.pow(wb, 2)
    for row in range(d_in):
        ranks[row, :] = ranks[row, :] / (hessian[row, row] + eps)
    ranks = ranks.flatten()
    ranks = torch.argsort(ranks)

    # Pruning
    mask = torch.ones(d_in, d_out, device=device)
    pruning_weights = int(d_in * d_out * pruning_rate)
    for i in range(pruning_weights):
        row = int(ranks[i] / d_out)
        col = int(ranks[i] % d_out)
        dw = hessian[:, row] * (-1 * wb[row, col] / (hessian[row, row] + eps))
        wb[:, col] += dw
        mask[row, col] = 0
        wb = torch.mul(wb, mask)

    wb = wb.t()
    mask = mask.t()
    if fc.bias is not None and not isinstance(fc.bias, bool):
        fc.bias.data = wb[:,-1]
        prune.custom_from_mask(fc, "bias", mask=mask[:,-1].clone().detach())
        wb = wb[:,:-1]
        mask = mask[:,:-1]
    fc.weight.data = wb
    prune.custom_from_mask(fc, "weight", mask=mask.clone().detach())

def taylor_expansion(fc, pruning_rate=0.1, inputs=None, outputs=None):
    # https://github.com/NVlabs/Taylor_pruning
    pass

def nnrelief(fc, pruning_rate=0.1, inputs=None, outputs=None):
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

def nnrelief_paper(fc, pruning_rate=0.1, inputs=None, outputs=None):
    device = torch.device('cuda' if fc.weight.is_cuda else 'cpu')
    weight = fc.weight.data

    if len(inputs.shape) > 2:
        inputs = inputs.reshape((-1,inputs.shape[-1]))

    x_avg = torch.mean(torch.abs(inputs), axis=0, keepdim=True)
    numerator = torch.abs(x_avg * weight)

    if fc.bias is not None and not isinstance(fc.bias, bool):
        bias = fc.bias.data
        numerator = torch.concat((numerator, bias.view(bias.shape[0], 1)), axis=1)
    denominator = torch.sum(numerator, axis=1, keepdim=True)

    w_contribution = numerator / denominator

    # Pruning
    rows, cols = w_contribution.shape
    ranks = torch.argsort(w_contribution.flatten())
    mask = torch.ones(rows, cols, device=device)
    pruning_weights = int(rows * cols * pruning_rate)
    for i in range(pruning_weights):
        row = int(ranks[i] / cols)
        col = int(ranks[i] % cols)
        mask[row, col] = 0

    if fc.bias is not None and not isinstance(fc.bias, bool):
        prune.custom_from_mask(fc, "bias", mask=mask[:,-1].clone().detach())
        mask = mask[:,:-1]
    prune.custom_from_mask(fc, "weight", mask=mask.clone().detach())

def neural_collaboration_qr(fc, pruning_rate=0.1, inputs=None, outputs=None):
    def solve_qr(A, b, rcond=0.001):
        A, b = torch.tensor(A), torch.tensor(b)
        sol = torch.linalg.lstsq(A, b, rcond=rcond, driver="gelsy") 
        return sol[0].cpu().detach().numpy()
    device = torch.device('cuda' if fc.weight.is_cuda else 'cpu')
    w = fc.weight_orig.data.cpu().numpy()
    mask = fc.weight_mask.data.cpu().numpy().astype(bool)
    inputs = inputs.data.cpu().numpy().reshape((-1,inputs.shape[-1]))
    outputs = outputs.data.cpu().numpy().reshape((-1,outputs.shape[-1]))

    w, mask = w.T, mask.T
    nrows, ncols = w.shape
    nsamples, ncols = outputs.shape
    if inputs.shape[0] > nsamples:
        inputs = inputs[:nsamples]
    for i in range(ncols):
        mask_col = mask[:, i]
        a = np.copy(inputs[:, mask_col])
        b = outputs[:,i]
        if a.size < 1:
            continue
        w_new = solve_qr(a, b)
        index_j = 0
        for j in range(nrows):
            if mask_col[j]:
                w[j,i] = w_new[index_j]
                index_j += 1
            else:
                w[j,i] = 0
    
    fc.weight_orig.data = torch.tensor(w.T, device=device)

def neural_collaboration_svd(fc, pruning_rate=0.1, inputs=None, outputs=None):
    def solve_svd(A, b, rcond=0.001, device=None):
        if isinstance(device, str):
            device = torch.device(device)
        A, b = torch.tensor(A, device=device), torch.tensor(b, device=device)
        if device.type == "cuda":
            # calculate the economy sVD for the data matrix x
            u,s,vt = torch.linalg.svd(A, full_matrices=False, driver="gesvda")
            # Mask to remove the zeroes
            m = (torch.abs(s) / torch.max(torch.abs(s))) > rcond
            u, s, vt = u[:,m], s[m], vt[m, :]
            # if torch.allclose(torch.mm(torch.mm(u, torch.diag(s)), vt), A, rtol=rcond, atol=1):
            #    print(A - torch.mm(torch.mm(u, torch.diag(s)), vt))
            # solve Ax = b for the best possible approximate solution
            # in terms of least squares
            x = torch.matmul(vt.T, torch.matmul(torch.diag(1/s),torch.matmul(u.T, b)))
            return x.cpu().detach().numpy()
        sol = torch.linalg.lstsq(A, b, rcond=rcond, driver="gelsd") 
        return sol[0].cpu().detach().numpy()
    device = torch.device('cuda' if fc.weight.is_cuda else 'cpu')
    w = fc.weight_orig.data.cpu().numpy()
    mask = fc.weight_mask.data.cpu().numpy().astype(bool)
    inputs = inputs.data.cpu().numpy().reshape((-1,inputs.shape[-1]))
    outputs = outputs.data.cpu().numpy().reshape((-1,outputs.shape[-1]))

    w, mask = w.T, mask.T
    nrows, ncols = w.shape
    nsamples, ncols = outputs.shape
    if inputs.shape[0] > nsamples:
        inputs = inputs[:nsamples]
    for i in range(ncols):
        mask_col = mask[:, i]
        a = np.copy(inputs[:, mask_col])
        b = outputs[:,i]
        if a.size < 1:
            continue
        w_new = solve_svd(a, b, device=device)
        index_j = 0
        for j in range(nrows):
            if mask_col[j]:
                w[j,i] = w_new[index_j]
                index_j += 1
            else:
                w[j,i] = 0
    
    fc.weight_orig.data = torch.tensor(w.T, device=device)

def neural_collaboration_sgd(fc, pruning_rate=0.1, inputs=None, outputs=None):     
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
    device = torch.device('cuda' if fc.weight.is_cuda else 'cpu')
    w = fc.weight_orig.data.to(device).t()
    mask = fc.weight_mask.data.to(device).t()
    w = torch.mul(w, mask)
    inputs = inputs.data.to(device).reshape((-1, inputs.shape[-1]))
    outputs = outputs.data.to(device).reshape((-1, outputs.shape[-1]))
    if inputs.shape[0] > outputs.shape[0]:
        inputs = inputs[:outputs.shape[0]]
    w_new = solver_gradientdescent(inputs, outputs, w, mask)
    fc.weight_orig.data = w_new.t().clone().detach().to(device)

def neural_collaboration_lbfgs_slow(fc, pruning_rate=0.1, inputs=None, outputs=None):
    def solver_lbfgs(A, b, x, mask, tol=1e-3, maxiter=10):
        def masked_loss_and_grad(v):
            v_masked = torch.mul(torch.tensor(v, dtype=A.dtype), mask)
            residual = torch.matmul(A, v_masked) - b
            loss = torch.sum(residual ** 2).item()
            grad = 2 * torch.matmul(A.t(), residual).cpu().numpy() * mask.cpu().numpy()
            return loss, grad

        x_np = x.cpu().numpy()
        result = opt.minimize(masked_loss_and_grad, x_np, method='L-BFGS-B', jac=True, tol=tol, options={'maxiter': maxiter})
        #if not result.success:
        #    print(f"L-BFGS did not converge. Message: {result.message}")

        return torch.tensor(result.x, dtype=A.dtype, device=A.device)

    device = torch.device('cpu')
    w = fc.weight_orig.data.to(device).t()
    mask = fc.weight_mask.data.to(device).t()
    w = torch.mul(w, mask)
    inputs = inputs.data.to(device).reshape((-1, inputs.shape[-1]))
    outputs = outputs.data.to(device).reshape((-1, outputs.shape[-1]))
    if inputs.shape[0] > outputs.shape[0]:
        inputs = inputs[:outputs.shape[0]]
    
    for i in range(w.shape[1]):
        w[:,i] = solver_lbfgs(inputs, outputs[:,i], w[:,i], mask[:,i])
    device = torch.device('cuda' if fc.weight.is_cuda else 'cpu')
    fc.weight_orig.data = w.t().clone().detach().to(device)

def neural_collaboration_lbfgs(fc, pruning_rate=0.1, inputs=None, outputs=None):
    def solver_lbfgs(A, b, x, mask, tol=1e-3, maxiter=10):
        x = Variable(x.clone(), requires_grad=True)
        optimizer = LBFGS([x], tolerance_grad=tol)
        def masked_loss_and_grad(v):
            v_masked = torch.mul(torch.tensor(v, dtype=A.dtype), mask)
            residual = torch.matmul(A, v_masked) - b
            loss = torch.sum(residual ** 2).item()
            grad = 2 * torch.matmul(A.t(), residual) * mask
            return loss, grad

        def closure():
            loss, grad = masked_loss_and_grad(x)
            x.grad = grad
            return loss

        for _ in range(0, maxiter):
            optimizer.step(closure)

        return torch.tensor(x, dtype=A.dtype, device=A.device)

    device = torch.device('cuda' if fc.weight.is_cuda else 'cpu')
    w = fc.weight_orig.data.to(device).t()
    mask = fc.weight_mask.data.to(device).t()
    w = torch.mul(w, mask)
    inputs = inputs.data.to(device).reshape((-1, inputs.shape[-1]))
    outputs = outputs.data.to(device).reshape((-1, outputs.shape[-1]))
    if inputs.shape[0] > outputs.shape[0]:
        inputs = inputs[:outputs.shape[0]]

    w = solver_lbfgs(inputs, outputs, w, mask)
    fc.weight_orig.data = w.t().clone().detach().to(device)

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


'''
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

def neural_collaboration_gmres(fc, pruning_rate=0.1, inputs=None, outputs=None):
    def solver_gmres(A, b, x, mask, tol=1e-3, maxiter=1000):
        def masked_matvec(v):
            v_masked = torch.mul(torch.tensor(v, dtype=A.dtype, device=A.device), mask)
            result = torch.matmul(A, v_masked).cpu().numpy()
            return result
        
        A_op = LinearOperator((A.shape[0], A.shape[1]), matvec=masked_matvec)
        
        x_np = x.cpu().numpy()
        b_np = b.cpu().numpy()

        x_new, exit_code = gmres(A_op, b_np, x0=x_np, tol=tol, maxiter=maxiter)
        if exit_code != 0:
            print(f"GMRES did not converge. Exit code: {exit_code}")

        return torch.tensor(x_new, dtype=A.dtype, device=A.device)

    device = torch.device('cuda' if fc.weight.is_cuda else 'cpu')
    w = fc.weight_orig.data.to(device).t()
    mask = fc.weight_mask.data.to(device).t()
    w = torch.mul(w, mask)
    inputs = inputs.data.to(device).reshape((-1, inputs.shape[-1]))
    outputs = outputs.data.to(device).reshape((-1, outputs.shape[-1]))
    if inputs.shape[0] > outputs.shape[0]:
        inputs = inputs[:outputs.shape[0]]
    
    for i in range(w.shape[1]):
        w[:,i] = solver_gmres(inputs, outputs[:,i], w[:,i], mask[:,i])
    fc.weight_orig.data = torch.tensor(w.t(), device=device)

def neural_collaboration_cg(fc, pruning_rate=0.1, inputs=None, outputs=None):
    def solver_cg(A, b, x, mask, tol=1e-3, maxiter=1000):
        def masked_matvec(v):
            v_masked = torch.mul(torch.tensor(v, dtype=A.dtype), mask)
            result = torch.matmul(A, v_masked).cpu().numpy()
            return result
        
        A_op = LinearOperator((A.shape[0], A.shape[1]), matvec=masked_matvec)
        
        x_np = x.cpu().numpy()
        b_np = b.cpu().numpy()

        x_new, exit_code = cg(A_op, b_np, x0=x_np, tol=tol, maxiter=maxiter)
        if exit_code != 0:
            print(f"Conjugate Gradient did not converge. Exit code: {exit_code}")

        return torch.tensor(x_new, dtype=A.dtype, device=A.device)

    device = torch.device('cuda' if fc.weight.is_cuda else 'cpu')
    w = fc.weight_orig.data.to(device).t()
    mask = fc.weight_mask.data.to(device).t()
    w = torch.mul(w, mask)
    inputs = inputs.data.to(device).reshape((-1, inputs.shape[-1]))
    outputs = outputs.data.to(device).reshape((-1, outputs.shape[-1]))
    
    w_new = solver_cg(inputs, outputs, w, mask)
    fc.weight_orig.data = torch.tensor(w_new.t(), device=device)

'''