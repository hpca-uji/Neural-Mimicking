import time

import torch
import torch.nn as nn
from .dsnot_layerwrapper import Wrapped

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


def check_sparsity(model):

    layers = [model.layer1, model.layer2, model.layer3]
    count = 0
    total_params = 0
    for i in range(len(layers)):
        layer = layers[i]
        subset = find_layers(layer)

        sub_count = 0
        sub_params = 0
        for name in subset:
            W = subset[name].weight.data
            count += (W == 0).sum().item()
            total_params += W.numel()

            sub_count += (W == 0).sum().item()
            sub_params += W.numel()

        print(f"layer {i} sparsity {float(sub_count)/sub_params:.6f}")

    return float(count) / total_params


def prepare_calibration_input(args, model, dataloader, device):
    layers = [model.layer1, model.layer2, model.layer3]

    dtype = next(iter(model.parameters())).dtype
    inps = torch.zeros(
        (args.nsamples, model.seqlen, model.config.hidden_size),
        dtype=dtype,
        device=device,
    )
    inps.requires_grad = False
    cache = {"i": 0}

    class Catcher(nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module

        def forward(self, inp, **kwargs):
            inps[cache["i"]] = inp
            cache["i"] += 1
            raise ValueError

    layers[0] = Catcher(layers[0])
    for batch in dataloader:
        try:
            model(batch[0].to(device))
        except ValueError:
            pass
    layers[0] = layers[0].module
    outs = torch.zeros_like(inps)
    return inps, outs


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
    model.eval()
    layers = sub_modules(model)
    for i in range(len(layers)):
        layer = layers[i]
        subset = find_layers(layer, layers=[nn.Linear, nn.Conv2d])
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
             
        for b, (batch_i, batch_l) in enumerate(dataloader):
            with torch.no_grad():
                images, labels = batch_i.to(device), batch_l.to(device)
                model(images)
            if b + 1 == args.nsamples:
                break

        for h in handles:
            h.remove()
    
        for name in subset:
            #print(f"pruning layer {i} name {name}")

            # 2D view of the weight (identity for nn.Linear, flattened for nn.Conv2d).
            # It's a view (not a copy), so in-place edits on it modify the real weight.
            weight_data = subset[name].weight.data
            weight2d = weight_data.view(weight_data.shape[0], -1)

            DSnoT_metric = weight2d * wrapped_layers[name].sum_metric_row.reshape((1, -1))

            if args.initial_method == "wanda":
                initial_metric = torch.abs(weight2d) * torch.sqrt(
                    wrapped_layers[name].scaler_row.reshape((1, -1))
                )
            elif args.initial_method == "magnitude":
                initial_metric = torch.abs(weight2d)
            elif args.initial_method == "sparsegpt":
                W = weight2d.clone()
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

            weight_mask.scatter_(1, initial_prune_indices, True)

            metric_for_regrowing = DSnoT_metric.clone()
            wanda_metric = torch.abs(weight2d) * torch.sqrt(
                wrapped_layers[name].scaler_row.reshape((1, -1))
            )

            metric_for_regrowing.scatter_(1, initial_res_indices, 0)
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

            wanda_metric.scatter_(1, initial_prune_indices, float("inf"))
            wanda_res_indices, _ = torch.split(
                    torch.sort(wanda_metric, dim=1, stable=True)[1],
                    split_size_or_sections=[res_sparsity_num, sparsity_num],
                    dim=1,
            )
            reorder_indice_of_pruning_indice = return_reorder_indice(
                    torch.gather(DSnoT_metric, 1, wanda_res_indices)
            )
            pruning_indices_block = torch.gather(
                    wanda_res_indices, 1, reorder_indice_of_pruning_indice
            )

            indice_indice_list_for_regrowing = torch.zeros(
                    (reconstruction_error.shape[0], 2),
                    device=torch.device('cpu'),
                    dtype=torch.long,
            )
            regrow_last_one = regrowing_indices_block.shape[-1] - 1
            indice_indice_list_for_regrowing[:, 1] = regrow_last_one

            update_num_for_regrowing = torch.ones(
                    (reconstruction_error.shape[0], 2),
                    device=torch.device('cpu'),
                    dtype=torch.long,
            )
            update_num_for_regrowing[:, 1] = -1

            indice_indice_list_for_pruning = torch.zeros(
                    (reconstruction_error.shape[0], 2),
                    device=torch.device('cpu'),
                    dtype=torch.long,
            )
            prune_last_one = pruning_indices_block.shape[-1] - 1
            indice_indice_list_for_pruning[:, 1] = prune_last_one

            update_num_for_pruning = torch.ones(
                    (reconstruction_error.shape[0], 2),
                    device=torch.device('cpu'),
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
                    (reconstruction_error > 0).int().to(torch.int64).cpu()
                )

                indice_indice_for_regrowing = torch.gather(
                    indice_indice_list_for_regrowing.cpu(),
                    1,
                    indice_of_indice_indice_list_for_regrowing.cpu(),
                )

                regrowing_indice = torch.gather(
                    regrowing_indices_block.cpu(),
                    1,
                    indice_indice_for_regrowing.to(torch.int64).cpu(),
                )

                regrowing_metric = DSnoT_metric.cpu().gather(
                    1, regrowing_indice.to(torch.int64).cpu()
                )

                indice_indice_list_for_regrowing.scatter_(
                    1,
                    indice_of_indice_indice_list_for_regrowing.cpu(),
                    indice_indice_for_regrowing.cpu()
                    + update_num_for_regrowing.gather(
                        1, indice_of_indice_indice_list_for_regrowing.cpu()
                    ),
                )
                # Clamp so the pointer never runs past the available
                # candidate indices, no matter how many cycles are spent
                # on a row whose reconstruction_error keeps the same sign.
                indice_indice_list_for_regrowing.clamp_(0, regrow_last_one)

                # pruning
                #print('pruning')
                indice_of_indice_indice_list_for_pruning = (
                    (reconstruction_error < 0).int().to(torch.int64)
                )

                indice_indice_for_pruning = torch.gather(
                    indice_indice_list_for_pruning.cpu(),
                    1,
                    indice_of_indice_indice_list_for_pruning.cpu(),
                )

                pruning_indice = torch.gather(
                    pruning_indices_block.cpu(),
                    1,
                    indice_indice_for_pruning.to(torch.int64).cpu(),
                )
                
                pruning_metric = DSnoT_metric.cpu().gather(
                    1, pruning_indice.to(torch.int64).cpu()
                 )

                indice_indice_list_for_pruning.scatter_(
                    1,
                    indice_of_indice_indice_list_for_pruning.cpu(),
                    indice_indice_for_pruning.cpu()
                    + update_num_for_pruning.gather(
                                1, indice_of_indice_indice_list_for_pruning.cpu()
                    ),
                )
                # Same rationale as above: keep the pruning-side pointer
                # within bounds regardless of cycle_time / layer size.
                indice_indice_list_for_pruning.clamp_(0, prune_last_one)
            
                # change mask
                #print('change mask')
                reconstruction_error_after = (
                    reconstruction_error.cpu() + pruning_metric - regrowing_metric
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
                            == torch.sign(reconstruction_error_after.cuda())
                        )
                    )
                    
                    weight_mask.scatter_(1, pruning_indice.cuda(), update_mask)
                    weight_mask.scatter_(1, regrowing_indice.cuda(), ~update_mask)
                    
                    reconstruction_error += torch.where(
                        update_mask,
                        pruning_metric.cuda(),
                        torch.zeros_like(pruning_metric.cuda()),
                    )
                    
                    reconstruction_error -= torch.where(
                        update_mask,
                        regrowing_metric.cuda(),
                        torch.zeros_like(regrowing_metric.cuda()),
                    )


            weight2d[weight_mask] = 0
    torch.cuda.empty_cache()


