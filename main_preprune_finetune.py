import os
import argparse
import time
import json
import torch
import torch.nn as nn

from models import get_transferlearning_model_f
from datasets import get_dataset_f

from pruning import count_sparsity
from utils import evaluate_model, get_warmup_cosine_scheduler, freeze_backbone, unfreeze_all, train_loop

from main import best_hyperparameters

def load_pruned_backbone(model, checkpoint_path):
    """
    Carga un checkpoint podado (Neural-Mimicking o poda simple) guardado por
    main2_ablation_save.py. Ese checkpoint es el mismo para cualquier dataset
    downstream, por lo que la cabeza de clasificación final (fc / classifier /
    heads.head) tiene un número de clases distinto al del dataset actual y se
    omite al cargar, dejándola con su inicialización nueva para este dataset.
    """
    state_dict = torch.load(checkpoint_path, map_location="cpu")
    model_state = model.state_dict()

    matched_state = {}
    skipped_keys = []
    for key, tensor in state_dict.items():
        if key in model_state and model_state[key].shape == tensor.shape:
            matched_state[key] = tensor
        else:
            skipped_keys.append(key)

    model.load_state_dict(matched_state, strict=False)
    if skipped_keys:
        print(f"-> Claves omitidas por incompatibilidad de forma (cabeza específica del dataset): {skipped_keys}")

    return model


def restore_pruning_masks(model):
    """
    force_pruning_masks() (llamado antes de guardar el checkpoint) elimina la
    reparametrización de torch.nn.utils.prune y materializa los ceros
    directamente en los pesos, así que al cargar el checkpoint ya no quedan
    máscaras activas. Reconstruimos la máscara a partir de qué pesos son
    exactamente cero y registramos un gradient hook que la mantiene congelada
    durante el fine-tuning.
    """
    num_masked_layers = 0
    for name, module in model.named_modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            if 'attn' not in name.lower() and module.weight.data.numel() > 0:
                sparsity_mask = (module.weight.data != 0).float().detach()
                module.weight.register_hook(lambda grad, m=sparsity_mask: grad * m)
                num_masked_layers += 1
    print(f"-> Máscaras de poda reconstruidas en {num_masked_layers} capas Conv2d/Linear.")
    return model


def main():
    parser = argparse.ArgumentParser(description="Fine-Tuning en dataset downstream de modelos pre-podados")
    parser.add_argument('--model_name', type=str, default='resnet50', help="Nombre del modelo")
    parser.add_argument('--dataset_name', type=str, default='cifar100', help="Nombre del dataset downstream")
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--epochs', type=int, default=10, help="Épocas de entrenamiento")

    # Parámetros de poda (usados únicamente para localizar el checkpoint pre-podado)
    parser.add_argument('--ratio', type=float, default=0.5, help="Sparsity ratio del checkpoint pre-podado")
    parser.add_argument('--criterion', type=str, default='l1', choices=['l1', 'random', 'l-obs', 'neural_relief'])

    # Opciones de Optimizador
    parser.add_argument('--optimizer', type=str, default='adam', choices=['adam', 'adamw', 'sgd'])
    parser.add_argument('--lr', type=float, default=1e-3, help="Learning Rate Máximo (post-warmup)")
    parser.add_argument('--freeze_backbone_epochs', type=int, default=0,
                        help="Épocas de linear probing (backbone congelado, solo se entrena la cabeza) antes del fine-tuning completo")

    args = parser.parse_args()
    args = best_hyperparameters(args)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"=== Inicializando Datos y Modelo ===")
    train_data_augmentation = False
    train_data, test_data, num_classes = get_dataset_f(args.dataset_name)(batch_size=args.batch_size, size=224, training_augmentation=train_data_augmentation)
    model = get_transferlearning_model_f(args.model_name)(num_classes=num_classes)

    # ==========================================
    # CARGA DEL MODELO PRE-PODADO (Independiente del dataset downstream)
    # ==========================================
    checkpoint_path = f"weights/{args.model_name}_ratio{args.ratio}.pth"
    print(f"=== Cargando checkpoint pre-podado: {checkpoint_path} ===")
    model = load_pruned_backbone(model, checkpoint_path)
    model = model.to(device)
    model = restore_pruning_masks(model)

    initial_ratio = count_sparsity(model)
    print(f"-> Sparsity tras cargar el checkpoint: {initial_ratio:.4f} (Objetivo: {args.ratio})")

    # ==========================================
    # FINE-TUNING EN EL DATASET DOWNSTREAM
    # ==========================================
    print(f"=== Fine-Tuning Grid Search ({args.optimizer}, LR={args.lr}) ===")
    criterion_loss = nn.CrossEntropyLoss()

    def make_optimizer(params):
        if args.optimizer == 'adam':
            return torch.optim.Adam(params, lr=args.lr, betas=(0.9, 0.999), weight_decay=1e-3)
        elif args.optimizer == 'adamw':
            return torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.999), weight_decay=1e-3)
        else:
            return torch.optim.SGD(params, lr=args.lr, momentum=0.9, weight_decay=1e-3)

    if args.freeze_backbone_epochs > 0:
        print(f"=== Fase 0: Linear probing ({args.freeze_backbone_epochs} épocas, backbone congelado) ===")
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
    output_file = "results_preprune_finetune.jsonl"
    summary_dict = vars(args).copy()
    summary_dict["initial_sparsity_ratio"] = initial_ratio
    summary_dict["final_accuracy"] = final_accuracy
    summary_dict["final_sparsity_ratio"] = final_ratio
    summary_dict["mode_time"] = mode_time
    with open(output_file, "a", encoding="utf-8") as f:
        f.write(json.dumps(summary_dict) + "\n")

if __name__ == '__main__':
    main()
