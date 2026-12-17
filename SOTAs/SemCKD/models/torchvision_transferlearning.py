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

def convert_model_old(model, layers_to_convert):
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

def replace_model_layers(model):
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
    for key, module in model._modules.items():
        if type(module) is FCPrune or type(module) is Conv2dIm2Col:
            pass
        elif type(module) is torch.nn.Conv2d:
            new_conv = conv_to_Conv2dIm2Col(module)
            fc_layers += [new_conv.fc]
            setattr(model, key, new_conv)
        elif type(module) is torch.nn.Linear:
            new_fc = fc_to_FCPrune(module)
            fc_layers += [new_fc]
            setattr(model, key, new_fc)
        else:
            _, new_fc_layers = replace_model_layers(module)
            new_fc_layers = [layer for layer in new_fc_layers]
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
    new_fc = torch.nn.Linear(in_features, num_classes, bias=bias)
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

def load_finetuned_flat_weights(model, checkpoint_path):
    """
    Carga un checkpoint de finetune.py (dict con 'model_state_dict' plano, mismos nombres
    que torchvision) en el modelo TODAVÍA SIN envolver en PruningModel/FCPrune. Hay que
    hacerlo aquí, antes de convert_model(): una vez envuelto, cada Conv2d/Linear pasa a
    vivir dentro de FCPrune/Conv2dIm2Col con nombres y (para las conv) formas distintas
    (aplanadas vía weights_unfold), así que un load_state_dict directo sobre el modelo ya
    envuelto no encuentra ninguna clave en común y falla en silencio con strict=False.
    convert_model() ya copia los pesos de cada submódulo al construir su wrapper, así que
    cargarlos aquí antes es suficiente para que sobrevivan al envoltorio.
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    return checkpoint.get('accuracy', None)

def create_resnet18_transferlearning(num_classes=10, checkpoint_path=None):
    m = torchvision.models.resnet18(weights="IMAGENET1K_V1")
    if num_classes != 1000:
        m = replace_top(m, "fc", num_classes)
    if checkpoint_path is not None:
        load_finetuned_flat_weights(m, checkpoint_path)
    m = convert_model(m)
    m.last_layer = m.model.fc
    return m

def create_resnet50_transferlearning(num_classes=10, checkpoint_path=None):
    m = torchvision.models.resnet50(weights="IMAGENET1K_V1")
    if num_classes != 1000:
        m = replace_top(m, "fc", num_classes)
    if checkpoint_path is not None:
        load_finetuned_flat_weights(m, checkpoint_path)
    m = convert_model(m)
    m.last_layer = m.model.fc
    return m

def create_alexnet_transferlearning(num_classes=10, checkpoint_path=None):
    m = torchvision.models.alexnet(weights="IMAGENET1K_V1")
    if num_classes != 1000:
        m = replace_top(m, "classifier.6", num_classes)
    if checkpoint_path is not None:
        load_finetuned_flat_weights(m, checkpoint_path)
    m = convert_model(m)
    m.last_layer = m.model.classifier[6]
    return m

def create_squeezenet1_1_transferlearning(num_classes=10, checkpoint_path=None):
    m = torchvision.models.squeezenet1_1(weights="IMAGENET1K_V1")
    if num_classes != 1000:
        m = replace_top_conv(m, "classifier.1", num_classes)
    if checkpoint_path is not None:
        load_finetuned_flat_weights(m, checkpoint_path)
    m = convert_model(m)
    m.last_layer = m.model.classifier[1]
    return m

def create_vit_transferlearning(num_classes=10, checkpoint_path=None):
    m = torchvision.models.vit_b_16(weights="IMAGENET1K_V1")
    if num_classes != 1000:
        m = replace_top(m, "heads.head", num_classes)
    if checkpoint_path is not None:
        load_finetuned_flat_weights(m, checkpoint_path)
    m = convert_model(m)
    m.last_layer = m.model.heads.head
    return m
