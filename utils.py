import torch
import torch.nn as nn
import copy
import math
import numpy as np
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR, LambdaLR

class EarlyStopping:
    def __init__(self, patience=5, delta=0.0):
        self.patience = patience
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.delta = delta
        self.best_model_wts = None

    def __call__(self, val_accuracy, model):
        score = val_accuracy
        if self.best_score is None:
            self.best_score = score
            self.best_model_wts = copy.deepcopy(model.state_dict())
        elif score < self.best_score + self.delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.best_model_wts = copy.deepcopy(model.state_dict())
            self.counter = 0

def evaluate_model(model, dataloader, device):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (preds == labels).sum().item()
    return correct / total

def estimate_proportional_calibration_size(model, input_samples, alpha_muestras, device, debug=False):
    """
    Estima cuántas IMÁGENES de calibración hacen falta teniendo en cuenta que una
    muestra puede reutilizar los mismos pesos varias veces.

    - Linear clásico: una imagen aporta 1 aplicación por neurona.
    - Linear aplicado sobre tokens/secuencia: una imagen aporta tantos usos como tokens.
    - Conv2d: una imagen aporta H_out * W_out aplicaciones del mismo kernel por filtro.

    Para cada capa calculamos:
        muestras_necesarias_capa = ceil(alpha_muestras * pesos_por_neurona / aplicaciones_por_muestra)

    El tamaño final de calibración es el máximo de todas las capas podables.
    """
    layer_stats = []
    hooks = []
    output_shapes = {}
    
    def _first_tensor(obj):
        """Devuelve el primer tensor contenido en obj, útil para hooks con salidas tuple/list."""
        if torch.is_tensor(obj):
            return obj
        if isinstance(obj, (list, tuple)):
            for item in obj:
                tensor = _first_tensor(item)
                if tensor is not None:
                    return tensor
        if isinstance(obj, dict):
            for item in obj.values():
                tensor = _first_tensor(item)
                if tensor is not None:
                    return tensor
        return None

    def make_hook(layer_name):
        def hook(_module, _inputs, output):
            tensor = _first_tensor(output)
            if tensor is not None:
                output_shapes[layer_name] = tuple(tensor.shape)
        return hook

    for name, module in model.named_modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            if 'attn' not in name.lower() and module.weight is not None:
                hooks.append(module.register_forward_hook(make_hook(name)))

    was_training = model.training
    model.eval()
    with torch.no_grad():
        _ = model(input_samples[:1].to(device))
    if was_training:
        model.train()

    for hook in hooks:
        hook.remove()

    max_required_samples = 1
    bottleneck_layer = None

    for name, module in model.named_modules():
        if not isinstance(module, (nn.Conv2d, nn.Linear)):
            continue
        if 'attn' in name.lower() or module.weight is None:
            continue

        pesos_por_neurona = int(module.weight[0].numel())
        output_shape = output_shapes.get(name)

        if isinstance(module, nn.Conv2d) and output_shape is not None and len(output_shape) >= 4:
            aplicaciones_por_muestra = int(np.prod(output_shape[2:]))  # H_out * W_out
        elif isinstance(module, nn.Linear) and output_shape is not None and len(output_shape) > 2:
            # En capas lineales aplicadas a secuencias/tokens, la última dimensión es out_features.
            aplicaciones_por_muestra = int(np.prod(output_shape[1:-1]))
        else:
            aplicaciones_por_muestra = 1

        aplicaciones_por_muestra = max(1, aplicaciones_por_muestra)
        muestras_necesarias = max(1, math.ceil(alpha_muestras * pesos_por_neurona / aplicaciones_por_muestra))

        stat = {
            "name": name,
            "type": module.__class__.__name__,
            "weight_shape": tuple(module.weight.shape),
            "output_shape": output_shape,
            "weights_per_neuron": pesos_por_neurona,
            "applications_per_sample": aplicaciones_por_muestra,
            "required_calibration_samples": muestras_necesarias,
        }
        layer_stats.append(stat)

        if muestras_necesarias > max_required_samples:
            max_required_samples = muestras_necesarias
            bottleneck_layer = stat

    if bottleneck_layer is None:
        raise RuntimeError("No se encontró ninguna capa Conv2d/Linear podable para estimar la calibración.")

    if debug:
        print("\n=== Estimación proporcional del tamaño de calibración ===")
        for stat in layer_stats:
            print(
                f"-> Capa '{stat['name']}' ({stat['type']}): "
                f"pesos/neuron={stat['weights_per_neuron']}, "
                f"aplicaciones/muestra={stat['applications_per_sample']}, "
                f"muestras_necesarias={stat['required_calibration_samples']}, "
                f"weight_shape={stat['weight_shape']}, output_shape={stat['output_shape']}"
            )

        print(
            f"-> Capa limitante: '{bottleneck_layer['name']}' "
            f"con {bottleneck_layer['required_calibration_samples']} muestras."
        )

    return max_required_samples, bottleneck_layer, layer_stats

def get_warmup_cosine_scheduler(
    optimizer,
    warmup_epochs=5,
    total_epochs=50,
    eta_min=1e-6,
    start_factor=0.1,
):
    """
    Safe warmup + cosine scheduler.

    Handles edge cases like:
      - total_epochs = 1
      - total_epochs <= warmup_epochs
      - warmup_epochs = 0
    """

    if total_epochs <= 1:
        # No real scheduling possible with a single epoch.
        return LambdaLR(optimizer, lr_lambda=lambda epoch: 1.0)

    warmup_epochs = max(0, int(warmup_epochs))
    total_epochs = int(total_epochs)

    # Leave at least one epoch for cosine if possible
    warmup_epochs = min(warmup_epochs, total_epochs - 1)

    cosine_epochs = total_epochs - warmup_epochs
    cosine_epochs = max(1, cosine_epochs)

    if warmup_epochs == 0:
        return CosineAnnealingLR(
            optimizer,
            T_max=cosine_epochs,
            eta_min=eta_min,
        )

    warmup_scheduler = LinearLR(
        optimizer,
        start_factor=start_factor,
        end_factor=1.0,
        total_iters=warmup_epochs,
    )

    cosine_scheduler = CosineAnnealingLR(
        optimizer,
        T_max=cosine_epochs,
        eta_min=eta_min,
    )

    scheduler = SequentialLR(
        optimizer,
        schedulers=[warmup_scheduler, cosine_scheduler],
        milestones=[warmup_epochs],
    )

    return scheduler

def freeze_backbone(
    model: nn.Module,
    model_name: str,
    verbose: bool = False,
):
    """
    Freeze the whole model, then unfreeze only:

      - ResNet-50:       fc
      - ViT-B/16:        heads
      - SqueezeNet v1.1: classifier

    Returns:
        model, trainable_params
    """

    model_name_norm = model_name.lower().replace("-", "").replace("_", "").replace(".", "")

    # ------------------------------------------------------------
    # 1. Freeze everything
    # ------------------------------------------------------------
    for param in model.parameters():
        param.requires_grad = False

    trainable_modules = []

    # ------------------------------------------------------------
    # 2. Select architecture-specific trainable modules
    # ------------------------------------------------------------
    if "resnet50" in model_name_norm or (
        hasattr(model, "layer4") and hasattr(model, "fc")
    ):
        trainable_modules = [
            ("fc", model.fc),
        ]

    elif "vit" in model_name_norm or (
        hasattr(model, "encoder") and hasattr(model, "heads")
    ):
        if not hasattr(model.encoder, "layers"):
            raise ValueError("ViT model has no model.encoder.layers attribute.")

        encoder_layers = list(model.encoder.layers.named_children())
        if len(encoder_layers) == 0:
            raise ValueError("ViT model.encoder.layers is empty.")

        last_encoder_name, last_encoder_block = encoder_layers[-1]

        trainable_modules = [
            ("heads", model.heads),
        ]

    elif "squeezenet" in model_name_norm or (
        hasattr(model, "features") and hasattr(model, "classifier")
    ):
        if len(model.features) == 0:
            raise ValueError("SqueezeNet model.features is empty.")

        trainable_modules = [
            ("classifier", model.classifier),
        ]

    else:
        raise ValueError(
            f"Unsupported model_name='{model_name}'. "
            "Expected one of: resnet50, vit_b_16 / vitb16, squeezenet1_1."
        )

    # ------------------------------------------------------------
    # 3. Unfreeze selected modules
    # ------------------------------------------------------------
    for module_name, module in trainable_modules:
        for param in module.parameters():
            param.requires_grad = True

    # ------------------------------------------------------------
    # 4. Collect trainable parameters for optimizer
    # ------------------------------------------------------------
    trainable_params = [p for p in model.parameters() if p.requires_grad]

    if len(trainable_params) == 0:
        raise RuntimeError("No trainable parameters found after freezing.")

    # ------------------------------------------------------------
    # 5. Print summary
    # ------------------------------------------------------------
    if verbose:
        total_params = sum(p.numel() for p in model.parameters())
        trainable_count = sum(p.numel() for p in trainable_params)

        print("\n=== FREEZE POLICY ===")
        print(f"Model: {model_name}")
        print("Trainable modules:")
        for module_name, _ in trainable_modules:
            print(f"  - {module_name}")

        print(
            f"Trainable parameters: {trainable_count:,}/{total_params:,} "
            f"({100.0 * trainable_count / total_params:.4f}%)"
        )

        print("\nTrainable parameter tensors:")
        for name, param in model.named_parameters():
            if param.requires_grad:
                print(f"  - {name}: {tuple(param.shape)}")

    return model, trainable_params

def unfreeze_all(model):
    for param in model.parameters():
        param.requires_grad = True
    return model

def set_frozen_batchnorm_eval(model: nn.Module):
    """
    Keeps frozen BatchNorm layers from updating running_mean/running_var.

    Call this after model.train() inside each training epoch.
    """
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            has_trainable_params = any(
                p.requires_grad for p in module.parameters(recurse=False)
            )
            if not has_trainable_params:
                module.eval()

def train_loop(model, train_loader, val_loader, device, epochs, optimizer, criterion_loss, model_path, scheduler=None, warmup_epochs=5):
    best_acc = 0.0
    best_weights = copy.deepcopy(model.state_dict())
    early_stopping = EarlyStopping(patience=5)

    for epoch in range(epochs):
        model.train()
        set_frozen_batchnorm_eval(model)
        running_loss = 0.0
        
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion_loss(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * inputs.size(0)
            
        epoch_loss = running_loss / len(train_loader.dataset)
        val_acc = evaluate_model(model, val_loader, device)
        
        current_lr = optimizer.param_groups[0]['lr']
        print(f"Epoch [{epoch+1}/{epochs}] - Loss: {epoch_loss:.4f}, Val Acc: {val_acc:.4f} | LR: {current_lr:.6f}")
        
        if scheduler is not None:
            scheduler.step()
        
        if val_acc > best_acc:
            best_acc = val_acc
            best_weights = copy.deepcopy(model.state_dict())
            if model_path:
                import os
                os.makedirs(os.path.dirname(model_path), exist_ok=True)
                torch.save(best_weights, model_path)
                print(f"  -> Nuevo mejor modelo guardado en {model_path}")

        if epoch >= warmup_epochs:
            early_stopping(val_acc, model)
            if early_stopping.early_stop:
                print("Early stopping ejecutado.")
                break

    model.load_state_dict(best_weights)
    return model, best_acc

def capture_activations(model, batch_x, layer_name):
    """
    Ejecuta un forward pass rápido y extrae las activaciones de una capa específica.
    """
    activations = []
    def hook(module, input, output):
        # Desprender y aplanar las características manteniendo el tamaño del lote (B, -1)
        activations.append(output.detach().cpu().view(output.size(0), -1))
        
    # Buscar el módulo por su nombre jerárquico
    target_module = dict(model.named_modules())[layer_name]
    handle = target_module.register_forward_hook(hook)
    
    model.eval()
    with torch.no_grad():
        model(batch_x)
        
    handle.remove()
    return activations[0]