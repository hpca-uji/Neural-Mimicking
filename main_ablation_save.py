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

from main import best_hyperparameters

def main():
    parser = argparse.ArgumentParser(description="Neural-Mimicking vs Fine-Tuning con Muestras de Calibración Dinámicas")
    parser.add_argument('--mode', type=str, required=True, 
                        choices=['initial_train', 'prune_only', 'nm', 'baseline_ft'], 
                        help="Modo de ejecución del script")
    parser.add_argument('--model_name', type=str, default='resnet50', help="Nombre del modelo")
    parser.add_argument('--dataset_name', type=str, default='cifar100', help="Nombre del dataset")
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--epochs', type=int, default=10, help="Épocas de entrenamiento")
    parser.add_argument('--jsonl', type=str, default="results2_ablations.jsonl", help="Output file JSON Lines para resultados")
    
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
    num_calibration_samples = max(2000, num_calibration_samples)  # Garantizamos un mínimo de 2000 muestras para estabilidad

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
        torch.cuda.empty_cache()
        model = apply_neural_mimicking(model, calibration_samples_cpu, 
                                       criterion=args.criterion, 
                                       solver=args.solver, 
                                       ratio=args.ratio)
        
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
        model = apply_simple_pruning(model, criterion=args.criterion, ratio=args.ratio, calibration_samples=calibration_samples)

        pruned_activations = capture_activations(model, control_batch_x, args.compare_layer)
        
        # 1. Similitud del Coseno Promedio por muestra del lote
        cos_sim_tensor = torch.nn.functional.cosine_similarity(dense_activations, pruned_activations, dim=1)
        sim_cosine = float(cos_sim_tensor.mean().item())
        
        # 2. Error Cuadrático Medio absoluto
        sim_mse = float(torch.nn.functional.mse_loss(dense_activations, pruned_activations).item())
        
        print(f"\n=== MÓDULO COMPARATIVO DE COMPRESIÓN ===")
        print(f"-> Similitud de Coseno: {sim_cosine:.6f} (Cercano a 1 es óptimo)")
        print(f"-> Error Cuadrático Medio (MSE): {sim_mse:.6f} (Cercano a 0 es óptimo)")

    # # ==========================================
    # # MODO 4: FINE-TUNING DE ENTRENAMIENTO
    # # ==========================================
    # print(f"=== Fase 1: Poda Estándar ({args.criterion}, Ratio={args.ratio}) ===")
    # model = apply_simple_pruning(model, criterion=args.criterion, ratio=args.ratio, calibration_samples=calibration_samples)
    
    # print(f"=== Fase 2: Fine-Tuning Grid Search ({args.optimizer}, LR={args.lr}) ===")
    # freeze = False  # Congelamos el backbone durante el entrenamiento inicial para preservar las características preentrenadas
    # if freeze:
    #     model, trainable_params = freeze_backbone(model, args.model_name)
    # else:
    #     trainable_params = model.parameters()
    # criterion_loss = nn.CrossEntropyLoss()
    
    # if args.optimizer == 'adam':
    #     optimizer = torch.optim.Adam(trainable_params, lr=args.lr, betas=(0.9, 0.999), weight_decay=1e-3)
    # elif args.optimizer == 'adamw':
    #     optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, betas=(0.9, 0.999), weight_decay=1e-3)
    # else:
    #     optimizer = torch.optim.SGD(trainable_params, lr=args.lr, momentum=0.9, weight_decay=1e-3)

    # scheduler = get_warmup_cosine_scheduler(optimizer, warmup_epochs=1, total_epochs=args.epochs)
    # mode_time = time.perf_counter()
    # model, final_accuracy = train_loop(model, train_data, test_data, device, args.epochs, optimizer, 
    #                                 criterion_loss, model_path=None, scheduler=scheduler)
    force_pruning_masks(model)

    os.makedirs("weights", exist_ok=True)
    checkpoint_path = f"weights/{args.model_name}_ratio{args.ratio}.pth"
    torch.save(model.state_dict(), checkpoint_path)
    print(f"Modelo podado guardado en: {checkpoint_path}")

    final_accuracy = evaluate_model(model, test_data, device)
    final_ratio = count_sparsity(model)
    
    mode_time = time.perf_counter() - mode_time
    print(f"Precisión Final (Baseline FT): {final_accuracy:.4f}")
    print(f"Ratio de Sparsity Final: {final_ratio:.4f} (Objetivo: {args.ratio})")
       
    # =========================================================================
    # CIERRE UNIFICADO DEL MAIN: ESCRITURA EXCLUSIVA EN JSON LINES
    # =========================================================================
    output_file = args.jsonl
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