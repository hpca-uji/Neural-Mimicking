#=========================================================================================
# 
#   PyTorch pretained Resnet model for Transfer Learning
# 
#=========================================================================================
import torch
import torchvision

from .pruning import PruningModel, FCPrune
from .smp_custom_layers import SMP_Conv2dIm2Col, SMP_BN, SMP_RELU, SMP_ADAPT_AVG_POOL, SMP_MAX_POOL, SMP_SHORTCUT
from .base import _weights_init
from .masked_nn import MaskedLinear
from .smp_modified_resnet import resnet50 

def convert_model_old(model, layers_to_convert):
    def conv_to_Conv2dIm2Col(conv):
        def weights_unfold(w):
            return w.view(w.size(0), -1)

        new_conv = SMP_Conv2dIm2Col(in_planes=conv.in_channels,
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

def replace_model_layers(model):
    def conv_to_Conv2dIm2Col(conv):
        def weights_unfold(w):
            return w.view(w.size(0), -1)

        new_conv = SMP_Conv2dIm2Col(in_planes=conv.in_channels,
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
    
    def bn_to_SMP_BN(bn):
        new_bn = SMP_BN(bn.num_features)
        new_bn.weight = bn.weight
        new_bn.bias = bn.bias
        new_bn.running_mean = bn.running_mean
        new_bn.running_var = bn.running_var
        return new_bn

    fc_layers = []
    for key, module in model._modules.items():
        if type(module) is FCPrune or type(module) is SMP_Conv2dIm2Col:
            pass
        elif type(module) is torch.nn.Conv2d:
            new_conv = conv_to_Conv2dIm2Col(module)
            fc_layers += [new_conv.fc]
            setattr(model, key, new_conv)
        elif type(module) is torch.nn.BatchNorm2d:
            new_bn = bn_to_SMP_BN(module)
            setattr(model, key, new_bn)
        elif type(module) is torch.nn.Linear:
            new_fc = fc_to_FCPrune(module)
            fc_layers += [new_fc]
            setattr(model, key, new_fc)
        elif type(module) is torch.nn.ReLU:
            new_relu = SMP_RELU()
            setattr(model, key, new_relu)
        elif type(module) is torch.nn.AdaptiveAvgPool2d:
            new_avg_pool = SMP_ADAPT_AVG_POOL()
            setattr(model, key, new_avg_pool)
        elif type(module) is torch.nn.MaxPool2d:
            new_max_pool = SMP_MAX_POOL()
            setattr(model, key, new_max_pool)
        elif 'shortcut' in key:
            new_shortcut = SMP_SHORTCUT()
            setattr(model, key, new_shortcut)
        else:
            _, new_fc_layers = replace_model_layers(module)
            if len(new_fc_layers) > 0:
               fc_layers += [*new_fc_layers]
    return model, fc_layers

def convert_model(model):
    model, fc_layers = replace_model_layers(model)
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
    new_fc = MaskedLinear(in_features, num_classes, bias) #torch.nn.Linear(in_features, num_classes, bias=bias)
    new_fc.apply(_weights_init)
    setattr(layer, layer_name_split[-1], new_fc)
    return model

def replace_top_conv(model, layer_name, num_classes):
    layer_name_split = layer_name.split(".")
    layer = model
    sublayer = getattr(model, layer_name_split[0])
    for sublayer_name in layer_name_split[1:]:
        layer = sublayer
        sublayer = getattr(layer, sublayer_name)
    
    out_features, in_features, kernel_h, kernel_w = sublayer.weight.data.shape
    bias = False
    if hasattr(sublayer, "bias") and sublayer.bias is not None:
        bias = True
    new_fc = torch.nn.Conv2d(in_features, num_classes, kernel_size=(kernel_h,kernel_w), bias=bias)
    new_fc.apply(_weights_init)
    setattr(layer, layer_name_split[-1], new_fc)
    return model

def list_models():
    print(torchvision.models.list_models())
    for m in torchvision.models.get_model_weights("vit_b_16"):
        print(m)

def create_resnet18_transferlearning(num_classes=10):
    m = torchvision.models.resnet18(weights="IMAGENET1K_V1")
    if num_classes != 1000:
        m = replace_top(m, "fc", num_classes)
    m = convert_model(m)
    m.last_layer = m.model.fc
    return m

def create_resnet50_transferlearning(num_classes=10):
    m = resnet50(pretrained=True)
    if num_classes != 1000:
        m = replace_top(m, "fc", num_classes)
    m = convert_model(m)
    m.last_layer = m.model.fc
    return m

def create_alexnet_transferlearning(num_classes=10):
    m = torchvision.models.alexnet(weights="IMAGENET1K_V1")
    if num_classes != 1000:
        m = replace_top(m, "classifier.6", num_classes)
    m = convert_model(m)
    m.last_layer = m.model.classifier[6]
    return m

def create_squeezenet1_1_transferlearning(num_classes=10):
    m = torchvision.models.squeezenet1_1(weights="IMAGENET1K_V1")
    if num_classes != 1000:
        m = replace_top_conv(m, "classifier.1", num_classes)
    m = convert_model(m)
    m.last_layer = m.model.classifier[1]
    return m

def create_vit_transferlearning(num_classes=10):
    m = torchvision.models.vit_b_16(weights="IMAGENET1K_V1")
    if num_classes != 1000:
        m = replace_top(m, "heads.head", num_classes)
    m = convert_model(m)
    m.last_layer = m.model.heads.head
    return m
