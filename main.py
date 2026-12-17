import os
import argparse
import math
import time
import sys
import json
import torch
import torch.nn as nn
import numpy as np

from models import get_transferlearning_model_f
from datasets import get_dataset_f

from neural_mimic import apply_neural_mimicking
from pruning import *
from utils import *

def best_hyperparameters(args):
    """
    Configura dinámicamente el optimizador, lr y épocas basándose en las mejores 
    prácticas online si el usuario no los especificó explícitamente por consola.
    """
    # Normalizar los strings para evitar fallos por guiones, guiones bajos o mayúsculas
    model = args.model_name.lower().replace('-', '').replace('_', '')
    dataset = args.dataset_name.lower().replace('-', '').replace('_', '')
    
    # Diccionario con el mapeo de las 12 combinaciones 
    # (Siguiendo la regla: Priorizar AdamW y escoger el LR más bajo si había opciones)
    best = {
        # --- VISION TRANSFORMER (ViT-B/16) ---
        ('vit', 'cifar100'):       {'optimizer': 'adamw', 'lr': 2e-5, 'epochs': 15},
        ('vit', 'imagenette'):     {'optimizer': 'adamw', 'lr': 1e-5, 'epochs': 13},
        ('vit', 'tinyimagenet'):   {'optimizer': 'adamw', 'lr': 3e-5, 'epochs': 20},
        ('vit', 'imagenet1k'):     {'optimizer': 'adamw', 'lr': 5e-5, 'epochs': 35},
        
        # --- RESNET-50 ---
        ('resnet50', 'cifar100'):     {'optimizer': 'adamw', 'lr': 5e-4, 'epochs': 35, 'freeze_backbone_epochs': 3},
        ('resnet50', 'imagenette'):   {'optimizer': 'adamw', 'lr': 1e-3, 'epochs': 25},
        ('resnet50', 'tinyimagenet'): {'optimizer': 'sgd',   'lr': 1e-2, 'epochs': 45}, 
        ('resnet50', 'imagenet1k'):   {'optimizer': 'sgd',   'lr': 1e-2, 'epochs': 55}, 
        
        # --- SQUEEZENET (v1.1) ---
        ('squeezenet', 'cifar100'):     {'optimizer': 'adam', 'lr': 1e-3, 'epochs': 50},
        ('squeezenet', 'imagenette'):   {'optimizer': 'adam', 'lr': 1e-3, 'epochs': 35},
        ('squeezenet', 'tinyimagenet'): {'optimizer': 'adam', 'lr': 1e-3, 'epochs': 55},
        ('squeezenet', 'imagenet1k'):   {'optimizer': 'sgd',  'lr': 1e-2, 'epochs': 55},
    }

    # Definición de capas ideales según la nomenclatura nativa de torchvision
    compare_layer = {
        'vit': 'encoder',         # Procesa secuencias/atención antes del slicing del token [CLS]
        'resnet50': 'avgpool',    # Pooling global adaptativo justo antes de la capa fc
        'squeezenet': 'features', # Extractor convolucional (Fire modules) completo antes de classifier
    }
    
    # Resolver la combinación correspondiente
    matched_key = None
    for (m_k, d_k) in best.keys():
        if m_k in model and d_k in dataset:
            matched_key = (m_k, d_k)
            break
            
    if matched_key is None:
        print(f"[AVISO] No se encontró una recomendación específica para {args.model_name} + {args.dataset_name}.")
        print("        Se mantendrán los valores por defecto de la línea de comandos.")
        # Por seguridad asignamos None si la arquitectura es desconocida
        args.compare_layer = None 
        return args

    rec = best[matched_key]
    
    # Inyectar de manera fija la capa asignada al modelo coincidente
    args.compare_layer = compare_layer[matched_key[0]]
    
    # Analizar sys.argv para saber si el usuario escribió explícitamente los parámetros
    opt_explicit = any(arg.startswith('--optimizer') for arg in sys.argv)
    lr_explicit = any(arg.startswith('--lr') for arg in sys.argv)
    epochs_explicit = any(arg.startswith('--epochs') for arg in sys.argv)
    freeze_epochs_explicit = any(arg.startswith('--freeze_backbone_epochs') for arg in sys.argv)

    # Sobreescribir únicamente las variables que NO hayan sido declaradas explícitamente
    if not opt_explicit:
        args.optimizer = rec['optimizer']
    if not lr_explicit:
        args.lr = rec['lr']
    if not epochs_explicit:
        args.epochs = rec['epochs']
    if not freeze_epochs_explicit and 'freeze_backbone_epochs' in rec:
        args.freeze_backbone_epochs = rec['freeze_backbone_epochs']

    print(f"\n--> [HPO] Hiperparámetros resueltos para {args.model_name} + {args.dataset_name}:")
    print(f"    - Optimizador:  {args.optimizer.upper()} {'(Manual)' if opt_explicit else '(Best)'}")
    print(f"    - Learning Rate:{args.lr} {'(Manual)' if lr_explicit else '(Best)'}")
    print(f"    - Épocas Máx:   {args.epochs} {'(Manual)' if epochs_explicit else '(Best)'}")
    print(f"    - Freeze Backbone: {getattr(args, 'freeze_backbone_epochs', 0)} épocas {'(Manual)' if freeze_epochs_explicit else '(Best)'}")
    print(f"    - Planificador: CosineAnnealingLR con Warmup de 5 épocas.\n")
    
    return args

def main():
    parser = argparse.ArgumentParser(description="Neural-Mimicking vs Fine-Tuning con Muestras de Calibración Dinámicas")
    parser.add_argument('--mode', type=str, required=True, 
                        choices=['initial_train', 'prune_only', 'nm', 'baseline_ft'], 
                        help="Modo de ejecución del script")
    parser.add_argument('--model_name', type=str, default='resnet50', help="Nombre del modelo")
    parser.add_argument('--dataset_name', type=str, default='cifar100', help="Nombre del dataset")
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--epochs', type=int, default=10, help="Épocas de entrenamiento")
    
    # NUEVO PARÁMETRO: Factor multiplicador para el tamaño de la calibración
    parser.add_argument('--alpha_muestras', type=float, default=10.0, 
                        help="Factor alpha para calcular el número de muestras de calibración basándose en la capa más grande")
    
    # Parámetros de poda
    parser.add_argument('--ratio', type=float, default=0.5, help="Sparsity ratio (Poda)")
    parser.add_argument('--criterion', type=str, default='l1', choices=['l1', 'random', 'l-obs', 'neural_relief'])
    
    # NM Args
    parser.add_argument('--solver', type=str, default='l-bfgs', choices=['l-bfgs', 'sgd', 'svd', 'rrqr'])
    
    # Opciones de Optimizador
    parser.add_argument('--optimizer', type=str, default='adam', choices=['adam', 'adamw', 'sgd'])
    parser.add_argument('--lr', type=float, default=1e-3, help="Learning Rate Máximo (post-warmup)")
    parser.add_argument('--freeze_backbone_epochs', type=int, default=0,
                        help="Épocas de linear probing (backbone congelado, solo se entrena la cabeza) antes del fine-tuning completo")

    args = parser.parse_args()
    args = best_hyperparameters(args)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"=== Inicializando Datos y Modelo ===")
    # train_data_augmentation = True if args.mode in ['initial_train', 'baseline_ft'] else False
    train_data_augmentation = False
    train_data, test_data, num_classes = get_dataset_f(args.dataset_name)(batch_size=args.batch_size, size=224, training_augmentation=train_data_augmentation)
    model = get_transferlearning_model_f(args.model_name)(num_classes=num_classes)
    model = model.to(device)
    

    control_batch_x, _ = next(iter(test_data))
    control_batch_x = control_batch_x.to(device)
    dense_activations = capture_activations(model, control_batch_x, args.compare_layer)

    # ==========================================
    # CÁLCULO DINÁMICO DEL TAMAÑO DE CALIBRACIÓN
    # ==========================================
    num_calibration_samples = estimate_proportional_calibration_size(model, input_samples=control_batch_x, alpha_muestras=args.alpha_muestras, device=device)[0]

    calibration_tensors = []
    collected_count = 0
    for batch_x, _ in train_data:
        calibration_tensors.append(batch_x)
        collected_count += batch_x.size(0)
        if collected_count >= num_calibration_samples:
            break

    # Concatenamos y recortamos al tamaño exacto solicitado para no pasarnos
    calibration_samples = torch.cat(calibration_tensors, dim=0)[:num_calibration_samples].to(device)
    print(f"-> Conjunto de calibración estructurado correctamente. Shape: {calibration_samples.shape}")

    mode_time = time.perf_counter()
    # ==========================================
    # MODO 3: NEURAL-MIMICKING
    # ==========================================
    if args.mode == 'nm':
        print(f"=== Ejecutando Neural-Mimicking ({args.criterion}, Solver={args.solver}, Ratio={args.ratio}) ===")
        calibration_samples_cpu = calibration_samples.detach().cpu()
        model = model.cpu()
        torch.cuda.empty_cache()
        model = apply_neural_mimicking(model, calibration_samples_cpu,
                                       criterion=args.criterion,
                                       solver=args.solver,
                                       ratio=args.ratio)
        model = model.to(device)

        final_accuracy = evaluate_model(model, test_data, device)
        final_ratio = count_sparsity(model)
        print(f"Precisión Post-Neural-Mimicking: {final_accuracy:.4f}")
        print(f"Ratio de Sparsity Final: {final_ratio:.4f} (Objetivo: {args.ratio})")
        
        # =========================================================================
        #  CÁLCULO DE LA SIMILITUD POST-PROCESAMIENTO
        # =========================================================================
        # Capturamos las activaciones en la misma capa tras haber modificado/entrenado el modelo
        pruned_activations = capture_activations(model, control_batch_x, args.compare_layer)
        
        # 1. Similitud del Coseno Promedio por muestra del lote
        cos_sim_tensor = torch.nn.functional.cosine_similarity(dense_activations, pruned_activations, dim=1)
        sim_cosine = float(cos_sim_tensor.mean().item())
        
        # 2. Error Cuadrático Medio absoluto
        sim_mse = float(torch.nn.functional.mse_loss(dense_activations, pruned_activations).item())
        
        print(f"\n=== MÓDULO COMPARATIVO DE COMPRESIÓN ===")
        print(f"-> Similitud de Coseno: {sim_cosine:.6f} (Cercano a 1 es óptimo)")
        print(f"-> Error Cuadrático Medio (MSE): {sim_mse:.6f} (Cercano a 0 es óptimo)")
    
    else:
        sim_cosine = None
        sim_mse = None

    # ==========================================
    # MODO 4: FINE-TUNING DE ENTRENAMIENTO
    # ==========================================
    print(f"=== Fase 1: Poda Estándar ({args.criterion}, Ratio={args.ratio}) ===")
    model = apply_simple_pruning(model, criterion=args.criterion, ratio=args.ratio, calibration_samples=calibration_samples)
    # Materializar los pesos podados ANTES del fine-tuning.
    # prune.custom_from_mask registra un forward pre-hook que recalcula weight = weight_orig * weight_mask
    # en cada forward pass, integrándolo en el grafo de autograd. Eso causa "backward through graph a second
    # time" durante el fine-tuning porque el grafo del hook se libera tras cada backward. Al llamar
    # force_pruning_masks primero eliminamos esos hooks, y añadimos gradient hooks para mantener la sparsity.
    force_pruning_masks(model)
    for name, module in model.named_modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            if 'attn' not in name.lower() and module.weight.data.numel() > 0:
                sparsity_mask = (module.weight.data != 0).float().detach()
                module.weight.register_hook(lambda grad, m=sparsity_mask: grad * m)

    print(f"=== Fase 2: Fine-Tuning Grid Search ({args.optimizer}, LR={args.lr}) ===")
    criterion_loss = nn.CrossEntropyLoss()

    def make_optimizer(params):
        if args.optimizer == 'adam':
            return torch.optim.Adam(params, lr=args.lr, betas=(0.9, 0.999), weight_decay=1e-3)
        elif args.optimizer == 'adamw':
            return torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.999), weight_decay=1e-3)
        else:
            return torch.optim.SGD(params, lr=args.lr, momentum=0.9, weight_decay=1e-3)

    if args.freeze_backbone_epochs > 0:
        print(f"=== Fase 2a: Linear probing ({args.freeze_backbone_epochs} épocas, backbone congelado) ===")
        model, head_params = freeze_backbone(model, args.model_name)
        head_optimizer = make_optimizer(head_params)
        model, _ = train_loop(
            model, train_data, test_data, device, args.freeze_backbone_epochs,
            head_optimizer, criterion_loss, model_path=None
        )
        model = unfreeze_all(model)
        print("=== Backbone descongelado, continuando con el fine-tuning completo ===")

    optimizer = make_optimizer(model.parameters())
    scheduler = get_warmup_cosine_scheduler(optimizer, warmup_epochs=1, total_epochs=args.epochs)
    mode_time = time.perf_counter()
    model, final_accuracy = train_loop(model, train_data, test_data, device, args.epochs, optimizer,
                                    criterion_loss, model_path=None, scheduler=scheduler)
    final_accuracy = evaluate_model(model, test_data, device)
    final_ratio = count_sparsity(model)
    
    mode_time = time.perf_counter() - mode_time
    print(f"Precisión Final (Baseline FT): {final_accuracy:.4f}")
    print(f"Ratio de Sparsity Final: {final_ratio:.4f} (Objetivo: {args.ratio})")
       
    # =========================================================================
    # CIERRE UNIFICADO DEL MAIN: ESCRITURA EXCLUSIVA EN JSON LINES
    # =========================================================================
    output_file = "results.jsonl"
    summary_dict = vars(args).copy()
    summary_dict["final_accuracy"] = final_accuracy
    summary_dict["final_sparsity_ratio"] = final_ratio
    summary_dict["activation_cosine_similarity"] = sim_cosine
    summary_dict["activation_mse"] = sim_mse
    summary_dict["mode_time"] = mode_time
    with open(output_file, "a", encoding="utf-8") as f:
        f.write(json.dumps(summary_dict) + "\n")

if __name__ == '__main__':
    main()