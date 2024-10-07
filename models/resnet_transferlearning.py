#=========================================================================================
# 
#   PyTorch pretained Resnet model for Transfer Learning
# 
#=========================================================================================
import torch
import torchvision

from .pruning import PruningModel, FCPrune
from .conv import Conv2dIm2Col
from .base import _weights_init

def convert_model(model, layers_to_convert):
    def conv_to_Conv2dIm2Col(conv):
        def weights_unfold(w):
            return w.view(w.size(0), -1)

        new_conv = Conv2dIm2Col(in_planes=conv.in_channels,
                                planes=conv.out_channels,
                                kernel_size=conv.kernel_size[0],
                                stride=conv.stride[0],
                                padding=conv.padding[0],
                                bias=hasattr(conv, "bias") and conv.bias is not None)      
        new_conv.fc.fc.weight.data = weights_unfold(conv.weight.data)
        if hasattr(conv, "bias") and conv.bias is not None:
            new_conv.fc.fc.bias.data = weights_unfold(conv.bias.data)[:,0]
        
        return new_conv
    def fc_to_FCPrune(fc):
        w = fc.weight.data
        out_features, in_features = w.shape
        linear = FCPrune(in_features, out_features)
        linear.fc = fc
        linear.weight = linear.fc.weight
        linear.bias = linear.fc.bias
        return linear
    
    fc_layers = []
    for layer_name in layers_to_convert:
        layer_name_split = layer_name.split(".")
        layer = model
        sublayer = getattr(layer, layer_name_split[0])
        for sublayer_name in layer_name_split[1:]:
            layer = sublayer
            sublayer = getattr(layer, sublayer_name)
        if isinstance(sublayer, torch.nn.Conv2d):
            sublayer = conv_to_Conv2dIm2Col(sublayer)
            fc_layers.append(sublayer.fc)
        elif isinstance(sublayer, torch.nn.Linear):
            sublayer = fc_to_FCPrune(sublayer)
            fc_layers.append(sublayer)
        setattr(layer, layer_name_split[-1], sublayer)

    model = PruningModel(model)
    model.fc_layers = fc_layers
    return model

def replace_top(model, layer_name, num_classes):
    layer_name_split = layer_name.split(".")
    layer = model
    sublayer = getattr(model, layer_name_split[0])
    for sublayer_name in layer_name_split[1:]:
        layer = sublayer
        sublayer = getattr(layer, sublayer_name)
    
    out_features, in_features = sublayer.weight.data.shape
    bias = False
    if hasattr(sublayer, "bias") and sublayer.bias is not None:
        bias = True
    new_fc = torch.nn.Linear(in_features, num_classes, bias=bias)
    new_fc.apply(_weights_init)
    setattr(layer, layer_name_split[-1], sublayer)
    return model

def create_resnet18(num_class=10):
    m = torchvision.models.resnet18(weights="IMAGENET1K_V1")
    m = replace_top(m, "fc", num_class)
    layers = ["conv1", 
              "layer1.0.conv1", "layer1.0.conv2",
              "layer1.1.conv1", "layer1.1.conv2",
              "layer2.0.conv1", "layer2.0.conv2",
              "layer2.0.downsample.0",
              "layer2.1.conv1", "layer2.1.conv2",
              "layer3.0.conv1", "layer3.0.conv2",
              "layer3.0.downsample.0",
              "layer3.1.conv1", "layer3.1.conv2",
              "layer4.0.conv1", "layer4.0.conv2",
              "layer4.0.downsample.0",
              "layer4.1.conv1", "layer4.1.conv2",
              "fc"
              ]
    m = convert_model(m, layers)
    return m
