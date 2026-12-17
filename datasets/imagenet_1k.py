import torch
import torchvision
import torchvision.transforms as transforms
from torchvision.transforms.functional import InterpolationMode
import os

from .utils import *


def download_imagenet1k():
    raise Exception(
        "Download ImagenNet1k from the official ImageNet website and place it under DATA_DIR/imagenet1k/"
    )


def load_imagenet1k(batch_size=64, size=224, n_samples=None, training_augmentation=True):
    if not os.path.isdir(f"{DATA_DIR}/imagenet1k/"):
        download_imagenet1k()

    mean = [0.485, 0.456, 0.406]
    std  = [0.229, 0.224, 0.225]

    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(
            size,
            scale=(0.08, 1.0),
            ratio=(3 / 4, 4 / 3),
            interpolation=InterpolationMode.BICUBIC,
        ),
        transforms.RandomHorizontalFlip(p=0.5),

        # Strong standard augmentation.
        transforms.RandAugment(num_ops=2, magnitude=9),

        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),

        # Regularization after normalization.
        transforms.RandomErasing(
            p=0.25,
            scale=(0.02, 0.2),
            ratio=(0.3, 3.3),
        ),
    ])

    test_transform = transforms.Compose([
        transforms.Resize(
            int(size / 0.875),
            interpolation=InterpolationMode.BICUBIC,
        ),
        transforms.CenterCrop(size),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])

    num_classes = 1000

    trainset = torchvision.datasets.ImageNet(
        root=f"{DATA_DIR}/imagenet1k/",
        split="train",
        transform=train_transform if training_augmentation else test_transform,
    )

    if n_samples is not None:
        trainset = get_reduced_dataset(trainset, n_samples)

    testset = torchvision.datasets.ImageNet(
        root=f"{DATA_DIR}/imagenet1k/",
        split="val",
        transform=test_transform,
    )

    trainloader = torch.utils.data.DataLoader(
        trainset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=8,
        pin_memory=True,
        persistent_workers=True,
        drop_last=True,
    )

    testloader = torch.utils.data.DataLoader(
        testset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=8,
        pin_memory=True,
        persistent_workers=True,
    )

    return trainloader, testloader, num_classes