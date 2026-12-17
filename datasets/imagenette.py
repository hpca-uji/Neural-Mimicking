import torch
import torchvision
import torchvision.transforms as transforms
from torchvision.transforms.functional import InterpolationMode
from .utils import *

def load_imagenette(batch_size=64, size=224, training_augmentation=False):
    mean = [0.485, 0.456, 0.406]
    std  = [0.229, 0.224, 0.225]

    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(
            size,
            scale=(0.5, 1.0),
            ratio=(3/4, 4/3),
            interpolation=InterpolationMode.BICUBIC,
        ),
        transforms.RandomHorizontalFlip(p=0.5),

        # Strong but standard augmentation
        transforms.RandAugment(num_ops=2, magnitude=9),

        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),

        # Regularization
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

    num_classes = 10

    trainset = torchvision.datasets.ImageFolder(
        root=f"{DATA_DIR}/imagenette2/train",
        transform=train_transform if training_augmentation else test_transform,
    )

    testset = torchvision.datasets.ImageFolder(
        root=f"{DATA_DIR}/imagenette2/val",
        transform=test_transform,
    )

    trainloader = torch.utils.data.DataLoader(
        trainset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=8,
        pin_memory=True,
    )

    testloader = torch.utils.data.DataLoader(
        testset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=8,
        pin_memory=True,
    )

    return trainloader, testloader, num_classes