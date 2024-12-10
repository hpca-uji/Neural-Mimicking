import time

import torch
import torch.nn as nn
import math

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

# Define WrappedGPT class
class Wrapped:
    """
    This class wraps a GPT layer for specific operations.
    """
    def __init__(self, layer, initial_method = None, layer_id=0, layer_name="none"):
        self.layer = layer
        self.dev = self.layer.weight.device
        self.rows = layer.weight.data.shape[0]
        self.columns = layer.weight.data.shape[1]
        self.nsamples = 0

        self.initial_method = initial_method
        if self.initial_method == "sparsegpt":
            self.H = torch.zeros((self.columns, self.columns), device=self.dev)

        self.scaler_row = torch.zeros((self.columns), device=self.dev)
        self.sum_metric_row = torch.zeros((self.columns), device=self.dev)
        
        self.mean = torch.zeros((self.columns), device=self.dev)
        self.var = torch.zeros((self.columns), device=self.dev)
        self.ntokens = 0
        
        self.layer_id = layer_id 
        self.layer_name = layer_name

    def add_batch(self, inp, out):
        if len(inp.shape) == 2:
            inp = inp.unsqueeze(0)
        tmp = inp.shape[0]
        if isinstance(self.layer, nn.Linear):
            if len(inp.shape) == 3:
                inp = inp.reshape((-1, inp.shape[-1]))
            inp = inp.t()
        inp = inp.type(torch.float32)

        mean_inp = torch.mean(inp, dim=1, keepdim=True)

        var_inp = torch.var(inp, dim=1, unbiased=False, keepdim=True)
        num_inp = inp.shape[1]
        self.var = var_inp if self.ntokens == 0 else (self.var * self.ntokens + var_inp * num_inp) / (self.ntokens + num_inp)
        self.mean = mean_inp if self.ntokens == 0 else (self.mean * self.ntokens + mean_inp * num_inp) / (self.ntokens + num_inp)
        self.ntokens += num_inp
        
        self.scaler_row *= self.nsamples / (self.nsamples+tmp)
        self.sum_metric_row *= self.nsamples / (self.nsamples+tmp)
        self.nsamples += tmp

        self.scaler_row += torch.norm(inp, p=2, dim=1) ** 2  / self.nsamples
        self.sum_metric_row += torch.sum(inp, dim=1) / self.nsamples

        if self.initial_method == "sparsegpt":
            inp = math.sqrt(2 / self.nsamples) * inp.float()
            self.H += inp.matmul(inp.t())

    def free(self):
        self.H = None
        torch.cuda.empty_cache()

def sub_modules(module):
    layers = []
    for name1, child in module.named_children():
        layers += [child]
    return layers

def find_layers(module, layers=[nn.Linear], name=""):
    """
    Recursively find the layers of a certain type in a module.

    Args:
        module (nn.Module): PyTorch module.
        layers (list): List of layer types to find.
        name (str): Name of the module.

    Returns:
        dict: Dictionary of layers of the given type(s) within the module.
    """
    if type(module) in layers:
        return {name: module}
    res = {}
    for name1, child in module.named_children():
        res.update(
            find_layers(
                child, layers=layers, name=name + "." + name1 if name != "" else name1
            )
        )
    return res

def return_reorder_indice(input_tensor):
    """
    For instance:
    [[1., -2., 3.],
    [-2, 2., -4],
    [5., 6., -7],
    [-6, -7, -4]]
    return indices of
    [[-2.,  3.,  1.],
    [-2., -4.,  2.],
    [-7.,  6.,  5.],
    [-6., -7., -4.]]
    Description: The relative order in the positive number remains unchanged, and the relative order in the negative number is flipped.
    """
    positive_tensor = input_tensor.clone()
    negative_tensor = input_tensor.clone()

    positive_mask = positive_tensor > 0
    negative_mask = negative_tensor < 0

    positive_indices = (
        torch.arange(0, input_tensor.shape[1], device=input_tensor.device)
        .to(torch.float64)
        .repeat(input_tensor.shape[0], 1)
    )
    negative_indices = (
        torch.arange(0, input_tensor.shape[1], device=input_tensor.device)
        .to(torch.float64)
        .repeat(input_tensor.shape[0], 1)
    )

    positive_indices[~positive_mask] = float("inf")
    negative_indices[~negative_mask] = float("inf")

    positive_value, _ = torch.sort(positive_indices, dim=1)
    negative_value, _ = torch.sort(negative_indices, dim=1)

    positive_value = torch.flip(positive_value, dims=[1])

    negative_value[negative_value == float("inf")] = 0
    positive_value[positive_value == float("inf")] = 0

    reorder_indice = (positive_value + negative_value).to(torch.int64)

    return reorder_indice

def prune_DSnoT(args, model, dataloader, device=torch.device("cuda:0")):
    layers = sub_modules(model)
    for i in range(len(layers)):
        layer = layers[i]
        subset = find_layers(layer)
        wrapped_layers = {}
        for name in subset:
            wrapped_layers[name] = Wrapped(
                subset[name],
                initial_method=args.initial_method
            )

        def add_batch(name):
            def tmp(_, inp, out):
                wrapped_layers[name].add_batch(inp[0].data, out.data)

            return tmp

        handles = []
        for name in wrapped_layers:
            handles.append(subset[name].register_forward_hook(add_batch(name)))
             
        for i, (batch_i, batch_l) in enumerate(dataloader):
            with torch.no_grad():
                images, labels = batch_i.to(device), batch_l.to(device)
                model(images)
            if i + 1 == args.nsamples:
                break

        for h in handles:
            h.remove()
    
        for name in subset:
            #print(f"pruning layer {i} name {name}")

            DSnoT_metric = subset[name].weight.data * wrapped_layers[name].sum_metric_row.reshape((1, -1))

            if args.initial_method == "wanda":
                initial_metric = torch.abs(subset[name].weight.data) * torch.sqrt(
                    wrapped_layers[name].scaler_row.reshape((1, -1))
                )
            elif args.initial_method == "magnitude":
                initial_metric = torch.abs(subset[name].weight.data)
            elif args.initial_method == "sparsegpt":
                W = subset[name].weight.data.clone()
                if isinstance(subset[name], nn.Conv2d):
                    W = W.flatten(1)
                W = W.float()

                H = wrapped_layers[name].H
                # del wrapped_layers[name].H
                dead = torch.diag(H) == 0
                H[dead, dead] = 1
                W[:, dead] = 0

                percdamp = 0.01
                damp = percdamp * torch.mean(torch.diag(H))
                diag = torch.arange(
                    wrapped_layers[name].columns, device=wrapped_layers[name].dev
                )
                H[diag, diag] += damp
                H = torch.linalg.cholesky(H)
                H = torch.cholesky_inverse(H)
                H = torch.linalg.cholesky(H, upper=True)
                Hinv = H

                initial_metric = W**2 / (torch.diag(Hinv).reshape((1, -1))) ** 2

            weight_mask = torch.zeros_like(initial_metric) == 1

            _, sorted_initial_indice = torch.sort(
                initial_metric, dim=-1, stable=True
            )

            sparsity_num = int(initial_metric.shape[1] * args.sparsity_ratio)
            res_sparsity_num = sorted_initial_indice.shape[1] - sparsity_num

            initial_prune_indices, initial_res_indices = torch.split(
                sorted_initial_indice,
                split_size_or_sections=[sparsity_num, res_sparsity_num],
                dim=1,
            )
            try:
                weight_mask.scatter_(1, initial_prune_indices, True)
            except:
                print(f"Scatter 1, {weight_mask.shape}, {initial_prune_indices}")

            metric_for_regrowing = DSnoT_metric.clone()
            wanda_metric = torch.abs(subset[name].weight.data) * torch.sqrt(
                wrapped_layers[name].scaler_row.reshape((1, -1))
            )

            try:
                metric_for_regrowing.scatter_(1, initial_res_indices, 0)
            except:
                print(f"Scatter 2, {metric_for_regrowing.shape}, {initial_res_indices}")

            reconstruction_error = torch.sum(
                    metric_for_regrowing, dim=1, keepdim=True
            )
            initialize_error_sign = torch.sign(reconstruction_error)

            if args.pow_of_var_regrowing:
                metric_for_regrowing /= torch.pow(
                        wrapped_layers[name].var.reshape((1, -1)),
                        args.pow_of_var_regrowing,
                )

            _, regrowing_indices_block = torch.sort(
                        metric_for_regrowing, dim=1, stable=True
                )

            try:
                wanda_metric.scatter_(1, initial_prune_indices, float("inf"))
            except:
                print(f"Scatter 3, {wanda_metric.shape}, {initial_prune_indices}")

            wanda_res_indices, _ = torch.split(
                    torch.sort(wanda_metric, dim=1, stable=True)[1],
                    split_size_or_sections=[res_sparsity_num, sparsity_num],
                    dim=1,
            )
            reorder_indice_of_pruning_indice = return_reorder_indice(
                    torch.gather(DSnoT_metric, 1, wanda_res_indices)
            )

            try:
                pruning_indices_block = torch.gather(wanda_res_indices, 1, reorder_indice_of_pruning_indice)
            except:
                print(f"Gather 4, {wanda_res_indices.shape}, {reorder_indice_of_pruning_indice}")


            indice_indice_list_for_regrowing = torch.zeros(
                    (reconstruction_error.shape[0], 2),
                    device=reconstruction_error.device,
                    dtype=torch.long,
            )
            last_one = regrowing_indices_block.shape[-1] - 1
            indice_indice_list_for_regrowing[:, 1] = last_one

            update_num_for_regrowing = torch.ones(
                    (reconstruction_error.shape[0], 2),
                    device=reconstruction_error.device,
                    dtype=torch.long,
            )
            update_num_for_regrowing[:, 1] = -1

            indice_indice_list_for_pruning = torch.zeros(
                    (reconstruction_error.shape[0], 2),
                    device=reconstruction_error.device,
                    dtype=torch.long,
            )
            last_one = pruning_indices_block.shape[-1] - 1
            indice_indice_list_for_pruning[:, 1] = last_one

            update_num_for_pruning = torch.ones(
                    (reconstruction_error.shape[0], 2),
                    device=reconstruction_error.device,
                    dtype=torch.long,
            )
            update_num_for_pruning[:, 1] = -1

            update_mask = torch.ones_like(
                    reconstruction_error, dtype=torch.bool
            )
            cycle_time = 0
            while not ( torch.all(update_mask == False) or cycle_time >= args.max_cycle_time ):
                cycle_time += 1
                        
                # regrowing
                #print('re growing')
                indice_of_indice_indice_list_for_regrowing = (
                    (reconstruction_error > 0).int().to(torch.int64)
                )

                indice_indice_for_regrowing = torch.gather(
                    indice_indice_list_for_regrowing,
                    1,
                    indice_of_indice_indice_list_for_regrowing,
                )

                regrowing_indice = torch.gather(
                    regrowing_indices_block,
                    1,
                    indice_indice_for_regrowing.to(torch.int64),
                )

                regrowing_metric = DSnoT_metric.gather(1, regrowing_indice.to(torch.int64))

                update_num_for_regrowing.gather(1, indice_of_indice_indice_list_for_regrowing)
                indice_indice_list_for_regrowing.scatter_(1, indice_of_indice_indice_list_for_regrowing,
                    indice_indice_for_regrowing + update_num_for_regrowing,
                )

                # pruning
                #print('pruning')
                indice_of_indice_indice_list_for_pruning = (
                    (reconstruction_error < 0).int().to(torch.int64)
                )

                indice_indice_for_pruning = torch.gather(indice_indice_list_for_pruning, 1, indice_of_indice_indice_list_for_pruning,)

                pruning_indice = torch.gather(pruning_indices_block, 1, indice_indice_for_pruning.to(torch.int64), )

                pruning_metric = DSnoT_metric.gather(1, pruning_indice.to(torch.int64))

                try:
                    update_num_for_pruning.gather(1, indice_of_indice_indice_list_for_pruning)
                except:
                    print()

                try:
                    indice_indice_list_for_pruning.scatter_(1, indice_of_indice_indice_list_for_pruning, 
                        indice_indice_for_pruning + update_num_for_pruning, )
                except:
                    print()

                # change mask
                #print('change mask')
                reconstruction_error_after = (
                    reconstruction_error + pruning_metric - regrowing_metric
                )

                if args.without_same_sign == str(True):
                    update_mask = update_mask & (
                        abs(reconstruction_error) > args.update_threshold
                    )
                else:
                    update_mask = (
                        update_mask
                        & (abs(reconstruction_error) > args.update_threshold)
                        & (
                            initialize_error_sign
                            == torch.sign(reconstruction_error_after)
                        )
                    )

                    weight_mask.scatter_(1, pruning_indice, update_mask)
                    weight_mask.scatter_(1, regrowing_indice, ~update_mask)

                    reconstruction_error += torch.where(
                        update_mask,
                        pruning_metric,
                        torch.zeros_like(pruning_metric),
                    )
                    reconstruction_error -= torch.where(
                        update_mask,
                        regrowing_metric,
                        torch.zeros_like(regrowing_metric),
                    )

            
            subset[name].weight.data[weight_mask] = 0
    torch.cuda.empty_cache()


