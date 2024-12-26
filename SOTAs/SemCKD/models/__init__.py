from .base import *
from .pruning import *
from .torchvision_transferlearning import *


def get_transferlearning_model_f(name):
    if name == "resnet18":
        return create_resnet18_transferlearning
    if name == "resnet50":
        return create_resnet50_transferlearning
    if name == "alexnet":
        return create_alexnet_transferlearning
    if name == "squeezenet":
        return create_squeezenet1_1_transferlearning
    if name == "vit":
        return create_vit_transferlearning
    raise Exception(f"Wrong model name: '{name}'")
