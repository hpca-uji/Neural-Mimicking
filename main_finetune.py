import argparse
import os
import sys
import json
import time
import torch
import torch.nn as nn

from models import get_transferlearning_model_f
from datasets import get_dataset_f
from utils import evaluate_model, get_warmup_cosine_scheduler, train_loop, freeze_backbone, unfreeze_all

from main import best_hyperparameters


def main():
    parser = argparse.ArgumentParser(description="Fine-tuning desde pesos ImageNet1k para downstream dataset")
    parser.add_argument('--model_name',   type=str, default='resnet50')
    parser.add_argument('--dataset_name', type=str, default='cifar100')
    parser.add_argument('--batch_size',   type=int, default=64)
    parser.add_argument('--epochs',       type=int, default=10)
    parser.add_argument('--optimizer',    type=str, default='adam', choices=['adam', 'adamw', 'sgd'])
    parser.add_argument('--lr',           type=float, default=1e-3)
    parser.add_argument('--freeze_backbone_epochs', type=int, default=0,
                        help="Épocas de linear probing (backbone congelado, solo se entrena la cabeza) antes del fine-tuning completo")
    args = parser.parse_args()
    args = best_hyperparameters(args)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    train_data, test_data, num_classes = get_dataset_f(args.dataset_name)(
        batch_size=args.batch_size, size=224, training_augmentation=False
    )
    model = get_transferlearning_model_f(args.model_name)(num_classes=num_classes)
    model = model.to(device)

    print(f"=== Fine-tuning {args.model_name} en {args.dataset_name} ===")
    print(f"Accuracy antes del fine-tuning: ", end="", flush=True)
    base_acc = evaluate_model(model, test_data, device)
    print(f"{base_acc:.4f}")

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

    t0 = time.perf_counter()
    model, best_acc = train_loop(
        model, train_data, test_data, device, args.epochs,
        optimizer, criterion_loss, model_path=None, scheduler=scheduler
    )
    elapsed = time.perf_counter() - t0

    final_acc = evaluate_model(model, test_data, device)
    print(f"\nAccuracy final: {final_acc:.4f}  (best durante entrenamiento: {best_acc:.4f})")
    print(f"Tiempo de fine-tuning: {elapsed:.1f}s")

    os.makedirs("weights", exist_ok=True)
    checkpoint_path = f"weights/{args.model_name}_{args.dataset_name}.pth"
    torch.save({
        'model_state_dict':     model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'epoch':                args.epochs,
        'accuracy':             final_acc,
    }, checkpoint_path)
    print(f"Checkpoint guardado en: {checkpoint_path}")

    record = {
        "mode":         "finetune",
        "model_name":   args.model_name,
        "dataset_name": args.dataset_name,
        "optimizer":    args.optimizer,
        "lr":           args.lr,
        "epochs":       args.epochs,
        "freeze_backbone_epochs": args.freeze_backbone_epochs,
        "base_accuracy":  base_acc,
        "final_accuracy": final_acc,
        "elapsed_seconds": elapsed,
        "checkpoint": checkpoint_path,
    }
    with open("results_finetune.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


if __name__ == "__main__":
    main()
