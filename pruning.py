import torch
import torch.nn as nn
import math
import numpy as np
import torch.nn.functional as F
import torch.nn.utils.prune as prune

def apply_exact_pruning_rate(scores, ratio):
    """
    Garantiza que la tasa de poda sea exacta resolviendo empates en el umbral.
    """
    num_elements = scores.numel()
    num_prune = int(num_elements * ratio)
    num_keep = num_elements - num_prune
    
    if num_keep == 0:
        return torch.zeros_like(scores)
    if num_keep == num_elements:
        return torch.ones_like(scores)

    # 1. Encontrar el umbral exacto usando el cuantil
    q = torch.quantile(scores.view(-1), ratio)
    
    # 2. Separar estrictamente mayores e iguales
    mask_high = scores > q
    mask_equals = scores == q
    
    n_high = mask_high.sum().item()
    n_need = num_keep - n_high 
    
    mask = mask_high.clone()
    
    # 3. Muestrear aleatoriamente los empates si faltan elementos
    if n_need > 0:
        equals_indices = torch.nonzero(mask_equals.view(-1), as_tuple=False).squeeze()
        if equals_indices.dim() == 0:
            equals_indices = equals_indices.unsqueeze(0)
            
        perm = torch.randperm(equals_indices.size(0), device=scores.device)[:n_need]
        selected_indices = equals_indices[perm]
        
        mask_flat = mask.view(-1)
        mask_flat[selected_indices] = True
        mask = mask_flat.view_as(scores)
        
    return mask.float()


def get_pruning_mask(weights, criterion='l1', ratio=0.5, inputs=None, layer=None):
    """
    Genera una máscara binaria para podar los pesos garantizando la tasa exacta.
    
    :param weights: Tensor de pesos de la capa original.
    :param criterion: 'l1', 'random', 'l-obs', 'neural_relief'.
    :param ratio: Fracción de pesos a podar (0.0 a 1.0).
    :param inputs: Activaciones de entrada a la capa (requerido para L-OBS y Neural Relief).
    :param layer: Referencia a la capa (útil para desempaquetar parámetros).
    """
    if ratio == 0.0:
        return torch.ones_like(weights)

    if criterion == 'l1':
        scores = torch.abs(weights)
        return apply_exact_pruning_rate(scores, ratio)

    elif criterion == 'random':
        scores = torch.rand_like(weights)
        return apply_exact_pruning_rate(scores, ratio)

    elif criterion == 'l-obs':
        if inputs is None:
            raise ValueError("L-OBS requiere el parámetro 'inputs'.")
        with torch.no_grad():
            if isinstance(layer, nn.Conv2d):
                X_unf = F.unfold(inputs, kernel_size=layer.kernel_size, 
                                 padding=layer.padding, stride=layer.stride, 
                                 dilation=layer.dilation)
                X_2d = X_unf.transpose(1, 2).reshape(-1, X_unf.size(1))
            else:
                X_2d = inputs.view(-1, inputs.size(-1))
            
            H_diag = torch.mean(X_2d ** 2, dim=0) 
            
            if isinstance(layer, nn.Conv2d):
                H_diag = H_diag.view(1, weights.size(1), weights.size(2), weights.size(3)).expand_as(weights)
            else:
                H_diag = H_diag.view(1, -1).expand_as(weights)
            
            scores = (weights ** 2) * H_diag
            return apply_exact_pruning_rate(scores, ratio)

    elif criterion == 'neural_relief':
        # Implementación vectorizada basada en el código de flujo de activaciones (FC pruning)
        if inputs is None or layer is None:
            raise ValueError("Neural Relief requiere los parámetros 'inputs' y 'layer'.")
            
        with torch.no_grad():
            # 1. Obtener la magnitud promedio absoluta de las entradas (x_batch)
            if isinstance(layer, nn.Conv2d):
                X_unf = F.unfold(inputs, kernel_size=layer.kernel_size, 
                                 padding=layer.padding, stride=layer.stride, 
                                 dilation=layer.dilation)
                X_2d = X_unf.transpose(1, 2).reshape(-1, X_unf.size(1))
                
                # Media del valor absoluto de los parches de entrada
                x_mean_abs = X_2d.abs().mean(dim=0)
                
                # Expandir para multiplicar elemento a elemento: |W| * E[|X|]
                W_flat = weights.view(weights.size(0), -1)
                scores_flat = W_flat.abs() * x_mean_abs.view(1, -1)
                scores = scores_flat.view_as(weights)
                
                # Check de neuronas "muertas" (filtros enteros que dan 0 tras ReLU)
                z = layer(inputs)
                dead_neurons = F.relu(z).mean(dim=(0, 2, 3)) == 0
                scores[dead_neurons, :, :, :] = 0.0

            else: # Capas Lineales (FC)
                X_2d = inputs.view(-1, inputs.size(-1))
                x_mean_abs = X_2d.abs().mean(dim=0)
                
                # Equivalente exacto a: importances = torch.mean(torch.abs(x_batch * fc_weight[i]), dim=0)
                scores = weights.abs() * x_mean_abs.view(1, -1)
                
                # Check de neuronas "muertas" (Si avg_neuron_val == 0, podamos la neurona entera)
                z = layer(inputs)
                dead_neurons = F.relu(z).mean(dim=0) == 0
                scores[dead_neurons, :] = 0.0

            # 2. Aplicamos la retención exacta usando las importancias del flujo
            return apply_exact_pruning_rate(scores, ratio)

    else:
        raise ValueError(f"Criterio de poda no soportado: {criterion}")


def apply_simple_pruning(model, criterion='l1', ratio=0.5, calibration_samples=None):
    """
    Aplica poda simple a todo el modelo. Si el criterio está basado en datos (L-OBS, Neural Relief),
    utiliza hooks para capturar las activaciones internas exactas de cada capa de forma secuencial.
    """
    captured_inputs = {}
    hooks = []
    
    # 1. Si el criterio requiere datos, capturamos las activaciones internas de cada capa primero
    if criterion in ['l-obs', 'neural_relief']:
        if calibration_samples is None:
            raise ValueError(f"El criterio '{criterion}' requiere 'calibration_samples' para calcular la máscara.")
        
        def make_hook(name):
            def hook(module, input, output):
                # input es una tupla (x,), extraemos el tensor de activaciones de entrada
                captured_inputs[name] = input[0].detach()
            return hook

        # Registrar los hooks temporales
        for name, module in model.named_modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                if 'attn' not in name.lower():
                    hooks.append(module.register_forward_hook(make_hook(name)))
        
        # Pasar el lote de calibración para activar los ganchos y poblar 'captured_inputs'
        model.eval()
        with torch.no_grad():
            model(calibration_samples)
            
        # Remover los ganchos del modelo inmediatamente para liberar memoria
        for hook in hooks:
            hook.remove()

    # 2. Aplicar la poda capa por capa usando sus respectivas activaciones intermitentes
    for name, module in model.named_modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            if 'attn' not in name.lower():
                # Recuperar las activaciones específicas de esta capa (será None para L1/Random)
                layer_inputs = captured_inputs.get(name, None)
                
                # Generar la máscara cumpliendo con la nueva firma obligatoria
                mask = get_pruning_mask(
                    module.weight.data, 
                    criterion=criterion, 
                    ratio=ratio, 
                    inputs=layer_inputs, 
                    layer=module
                )
                
                # Aplicar máscara a los pesos
                module.weight.data *= mask    
                prune.custom_from_mask(module, "weight", mask=mask.clone().detach())
                
                # Registrar el gancho backward para congelar los gradientes de pesos podados durante Fine-Tuning
                # module.register_full_backward_hook(
                #     lambda m, grad_in, grad_out, mask=mask: tuple(g * mask if g is not None else None for g in grad_in)
                # )
                
    return model

def force_pruning_masks(model):
    for name, module in model.named_modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            if hasattr(module, "weight_mask"):
                prune.remove(module, "weight")
                
def count_sparsity(model, only_trainable=False, verbose=False):
    """
    Calcula el porcentaje de parámetros de la red que son exactamente cero.

    Útil después de llamar a prune.remove(...), cuando los ceros ya están
    materializados directamente dentro de module.weight.

    Args:
        model: modelo PyTorch.
        only_trainable: si True, cuenta solo parámetros con requires_grad=True.
        verbose: si True, imprime estadísticas por parámetro.

    Returns:
        dict con número total de parámetros, número de ceros y porcentaje.
    """
    total_params = 0
    zero_params = 0

    for name, param in model.named_parameters():
        if only_trainable and not param.requires_grad:
            continue

        num_params = param.numel()
        num_zeros = torch.count_nonzero(param == 0).item()

        total_params += num_params
        zero_params += num_zeros

        if verbose:
            pct = 100.0 * num_zeros / num_params if num_params > 0 else 0.0
            print(
                f"{name:60s} | "
                f"zeros: {num_zeros:10d}/{num_params:10d} "
                f"({pct:6.2f}%)"
            )

    zero_percentage = 100.0 * zero_params / total_params if total_params > 0 else 0.0

    return zero_percentage
