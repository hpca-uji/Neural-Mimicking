from .utils import *
from .cifar import load_cifar10, load_cifar100
from .imagenette import load_imagenette
from .mnist import load_mnist
from .imagenet_1k import download_imagenet1k, load_imagenet1k
from .tiny_imagenet import download_tinyimagenet, load_tinyimagenet


def get_dataset_f(name):
    name = name.lower()
    if name == "imagenet1k":
        return load_imagenet1k
    if name == "mnist":
        return load_mnist
    if name == "imagenette":
        return load_imagenette
    if name == "tiny_imagenet":
        return load_tinyimagenet
    if name == "cifar10":
        return load_cifar10
    if name == "cifar100":
        return load_cifar100
    raise Exception(f"Wrong dataset name: '{name}'")