import argparse
import os
import json
import time
import torch
import torch.nn as nn

from models import get_transferlearning_model_f
from datasets import get_dataset_f
from pruning import apply_simple_pruning, force_pruning_masks, count_sparsity
from utils import evaluate_model, get_warmup_cosine_scheduler, train_loop, freeze_backbone, unfreeze_all

from main import best_hyperparameters


def main():
    parser = argparse.ArgumentParser(description="Poda L1 + Fine-tuning desde pesos ImageNet1k para downstream dataset")
    parser.add_argument('--model_name',   type=str, default='resnet50')
    parser.add_argument('--dataset_name', type=str, default='cifar100')
    parser.add_argument('--batch_size',   type=int, default=64)
    parser.add_argument('--epochs',       type=int, default=10)
    parser.add_argument('--optimizer',    type=str, default='adam', choices=['adam', 'adamw', 'sgd'])
    parser.add_argument('--lr',           type=float, default=1e-3)
    parser.add_argument('--freeze_backbone_epochs', type=int, default=0,
                        help="Épocas de linear probing (backbone congelado, solo se entrena la cabeza) antes del fine-tuning completo")
    parser.add_argument('--ratio', type=float, default=0.5, help="Sparsity ratio de la poda L1")
    args = parser.parse_args()
    args = best_hyperparameters(args)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    train_data, test_data, num_classes = get_dataset_f(args.dataset_name)(
        batch_size=args.batch_size, size=224, training_augmentation=False
    )
    model = get_transferlearning_model_f(args.model_name)(num_classes=num_classes)
    model = model.to(device)

    print(f"=== Poda L1 + Fine-tuning {args.model_name} en {args.dataset_name} (ratio={args.ratio}) ===")
    print(f"Accuracy antes de podar: ", end="", flush=True)
    base_acc = evaluate_model(model, test_data, device)
    print(f"{base_acc:.4f}")

    mode_time = time.perf_counter()
    print(f"=== Fase 1: Poda L1 (ratio={args.ratio}) ===")
    model = apply_simple_pruning(model, criterion='l1', ratio=args.ratio)
    # Materializar los pesos podados antes del fine-tuning: prune.custom_from_mask registra un
    # forward pre-hook que recalcula weight = weight_orig * weight_mask en cada forward pass,
    # integrándolo en el grafo de autograd, lo que rompe el "backward through graph a second
    # time" durante el fine-tuning. force_pruning_masks elimina esos hooks materializando los
    # ceros, y los gradient hooks mantienen la sparsity durante el entrenamiento.
    force_pruning_masks(model)
    for name, module in model.named_modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            if 'attn' not in name.lower() and module.weight.data.numel() > 0:
                sparsity_mask = (module.weight.data != 0).float().detach()
                module.weight.register_hook(lambda grad, m=sparsity_mask: grad * m)

    pruned_acc = evaluate_model(model, test_data, device)
    pruned_ratio = count_sparsity(model)
    print(f"Accuracy tras podar (antes de fine-tuning): {pruned_acc:.4f}")
    print(f"Ratio de sparsity tras podar: {pruned_ratio:.4f} (objetivo: {args.ratio})")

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

    print(f"=== Fase 2: Fine-Tuning ({args.optimizer}, LR={args.lr}, Epochs={args.epochs}) ===")
    optimizer = make_optimizer(model.parameters())
    scheduler = get_warmup_cosine_scheduler(optimizer, warmup_epochs=1, total_epochs=args.epochs)

    model, best_acc = train_loop(
        model, train_data, test_data, device, args.epochs,
        optimizer, criterion_loss, model_path=None, scheduler=scheduler
    )
    final_acc = evaluate_model(model, test_data, device)
    final_ratio = count_sparsity(model)
    mode_time = time.perf_counter() - mode_time

    print(f"\nAccuracy final: {final_acc:.4f}  (best durante entrenamiento: {best_acc:.4f})")
    print(f"Ratio de sparsity final: {final_ratio:.4f} (objetivo: {args.ratio})")
    print(f"Tiempo de poda + fine-tuning: {mode_time:.1f}s")

    record = {
        "mode":                   "prune_finetune",
        "model_name":             args.model_name,
        "dataset_name":           args.dataset_name,
        "ratio":                  args.ratio,
        "optimizer":              args.optimizer,
        "lr":                     args.lr,
        "epochs":                 args.epochs,
        "freeze_backbone_epochs": args.freeze_backbone_epochs,
        "base_accuracy":          base_acc,
        "pruned_accuracy":        pruned_acc,
        "pruned_sparsity_ratio":  pruned_ratio,
        "best_acc_during_train":  best_acc,
        "final_accuracy":         final_acc,
        "final_sparsity_ratio":   final_ratio,
        "mode_time":              mode_time,
    }
    with open("results_prune_finetune.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


if __name__ == "__main__":
    main()
