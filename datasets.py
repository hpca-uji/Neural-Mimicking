import torch
import torchvision
import torchvision.transforms as transforms
import random

def get_n_inputs_from_dataloader(dataloader, n):
    """
    Function to fetch n samples from a DataLoader.

    Args:
        dataloader (DataLoader): PyTorch DataLoader object.
        n (int): Number of samples to fetch.

    Returns:
        Tensor: A batch of `n` samples (images) and their corresponding labels.
    """
    if n == 0:
        return None, None
    all_samples = []
    all_labels = []

    # Accumulate samples until we have `n`
    for inputs, labels in dataloader:
        all_samples.append(inputs)
        all_labels.append(labels)
        
        # Check if we reached `n` samples
        if len(torch.cat(all_samples)) >= n:
            break
    
    # Concatenate all batches collected so far and limit to `n` samples
    samples_batch = torch.cat(all_samples)[:n]
    labels_batch = torch.cat(all_labels)[:n]
    
    return samples_batch, labels_batch

def get_reduced_dataset(dataset, n_samples):
    return torch.utils.data.random_split(dataset, [n_samples, len(dataset)-n_samples])[0]
    # indices = torch.arange(n_samples)
    # return torch.utils.data.Subset(dataset, indices)

def get_balanced_batch_images(dataloader, batch_size, num_classes=10):
    if batch_size == 0:
        return None
    samples_per_class = batch_size / num_classes
    
    batch_samples = []
    batch_labels = [0] * num_classes
    total_samples = 0

    for inputs, labels in dataloader:
        for input, label in zip(inputs, labels):
            if batch_labels[label] < samples_per_class:
                batch_samples.append(input)
                batch_labels[label] += 1
                total_samples += 1
        
        if total_samples >= batch_size:
            break
    
    # Concatenate all batches collected so far and limit to `n` samples
    batch_samples = torch.stack(batch_samples)[:batch_size]
    
    return batch_samples

def load_cifar10(batch_size=64, size=32):
    train_transform = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.RandomHorizontalFlip(),  # Data augmentation
        transforms.RandomCrop(size, padding=4),  # Data augmentation
        transforms.ToTensor(),  # Convert images to PyTorch tensors
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])


    test_transform = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),  # Convert images to PyTorch tensors
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    # Load CIFAR-10 dataset
    trainset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=train_transform)
    trainloader = torch.utils.data.DataLoader(trainset, batch_size=batch_size, shuffle=True, num_workers=2)
    testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=test_transform)
    testloader = torch.utils.data.DataLoader(testset, batch_size=batch_size, shuffle=False, num_workers=2)
    classes = ('plane', 'car', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck')
    return trainloader, testloader

def load_tinyimagenet(batch_size=64, size=256, n_samples=None):
    transform = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),  # Convert images to PyTorch tensors
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])
    
    trainset = torchvision.datasets.ImageFolder(root="./data/imagenette2/train", transform=transform)
    if n_samples is not None:
        trainset = get_reduced_dataset(trainset, n_samples)

    testset = torchvision.datasets.ImageFolder(root="./data/imagenette2/val", transform=transform)
    trainloader = torch.utils.data.DataLoader(trainset, batch_size=batch_size, shuffle=False, num_workers=2)
    testloader = torch.utils.data.DataLoader(testset, batch_size=batch_size, shuffle=False, num_workers=2)
    
    return trainloader, testloader