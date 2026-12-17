#=========================================================================================
# 
#   PyTorch pretained Resnet model for Transfer Learning
# 
#=========================================================================================
import types
import torch
import torchvision
from torchvision.models.squeezenet import Fire
from torchvision.models.vision_transformer import Encoder, EncoderBlock

from .pruning import PruningModel, FCPrune
from .smp_custom_layers import SMP_Conv2dIm2Col, SMP_BN, SMP_RELU, SMP_ADAPT_AVG_POOL, SMP_MAX_POOL, SMP_SHORTCUT
from .base import _weights_init
from .masked_nn import MaskedLinear
from .smp_modified_resnet import resnet50

# ---------------------------------------------------------------------------------------
# Off-the-shelf torchvision architectures (SqueezeNet, VisionTransformer) were never written
# with the {'x': tensor, 'threshold': value} protocol that SMP threads through every layer
# (needed by MaskedLinear to compute its adaptive mask). replace_model_layers() only swaps
# leaf Conv2d/BatchNorm2d/Linear/... modules; it can't rewrite the plain-tensor arithmetic
# (torch.cat, residual adds, flatten...) inside a block's own hand-written forward(). These
# adapters patch just enough of those forward() methods so the dict keeps flowing correctly,
# reusing torchvision's original (now leaf-converted) submodules and pretrained weights.
# ---------------------------------------------------------------------------------------

def _smp_sequential_forward(self, x_input):
    """Generic dict-aware replacement for nn.Sequential.forward, used for any Sequential
    (or subclass, e.g. MLPBlock/heads) whose children mix SMP_* dict layers, bare FCPrune
    (dict-in, tensor-out) and untouched plain-tensor layers (GELU, Dropout, ...)."""
    if isinstance(x_input, dict):
        x, threshold = x_input['x'], x_input['threshold']
    else:
        x, threshold = x_input, 1
    for module in self:
        if isinstance(module, FCPrune):
            x = module({'x': x, 'threshold': threshold})
        elif getattr(module, '_smp_dict_io', False):
            x = module({'x': x, 'threshold': threshold})['x']
        else:
            x = module(x)
    return {'x': x, 'threshold': threshold}

def _smp_fire_forward(self, x_input):
    """Dict-aware replacement for torchvision's SqueezeNet Fire block."""
    threshold = x_input['threshold'] if isinstance(x_input, dict) else 1
    x = self.squeeze_activation(self.squeeze(x_input))
    e1x1 = self.expand1x1_activation(self.expand1x1(x))
    e3x3 = self.expand3x3_activation(self.expand3x3(x))
    out = torch.cat([e1x1['x'], e3x3['x']], 1)
    return {'x': out, 'threshold': threshold}

def _smp_resnet_forward(self, x_input):
    """Dict-aware replacement for ResNet.forward/_forward_impl (top-level model).
    replace_model_layers() reconecta conv1/bn1/relu/maxpool/layer1-4/avgpool/fc como
    módulos SMP_*/FCPrune que exigen el protocolo {'x','threshold'}, pero nunca toca el
    forward() propio de ResNet, que seguía pasando un tensor plano de una capa a otra y
    rompía en cuanto llegaba a la primera capa dict-only (conv1)."""
    threshold = x_input['threshold'] if isinstance(x_input, dict) else 1
    x = x_input['x'] if isinstance(x_input, dict) else x_input
    x = self.conv1({'x': x, 'threshold': threshold})['x']
    x = self.bn1({'x': x, 'threshold': threshold})['x']
    x = self.relu({'x': x, 'threshold': threshold})['x']
    x = self.maxpool({'x': x, 'threshold': threshold})['x']
    x = self.layer1({'x': x, 'threshold': threshold})['x']
    x = self.layer2({'x': x, 'threshold': threshold})['x']
    x = self.layer3({'x': x, 'threshold': threshold})['x']
    x = self.layer4({'x': x, 'threshold': threshold})['x']
    x = self.avgpool({'x': x, 'threshold': threshold})['x']
    return self.fc({'x': x, 'threshold': threshold})

def _smp_squeezenet_forward(self, x_input):
    """Dict-aware replacement for torchvision's SqueezeNet.forward (top-level model)."""
    threshold = x_input['threshold'] if isinstance(x_input, dict) else 1
    x = x_input if isinstance(x_input, dict) else {'x': x_input, 'threshold': threshold}
    x = self.features(x)
    x = self.classifier(x)
    return torch.flatten(x['x'], 1)

def _smp_encoder_block_forward(self, x_input):
    """Dict-aware replacement for torchvision's ViT EncoderBlock.forward."""
    threshold = x_input['threshold'] if isinstance(x_input, dict) else 1
    input = x_input['x'] if isinstance(x_input, dict) else x_input
    x = self.ln_1(input)
    x, _ = self.self_attention(x, x, x, need_weights=False)
    x = self.dropout(x)
    x = x + input

    y = self.ln_2(x)
    y = self.mlp({'x': y, 'threshold': threshold})['x']
    return {'x': x + y, 'threshold': threshold}

def _smp_encoder_forward(self, x_input):
    """Dict-aware replacement for torchvision's ViT Encoder.forward."""
    threshold = x_input['threshold'] if isinstance(x_input, dict) else 1
    x = x_input['x'] if isinstance(x_input, dict) else x_input
    x = x + self.pos_embedding
    x = self.dropout(x)
    x = self.layers({'x': x, 'threshold': threshold})['x']
    x = self.ln(x)
    return {'x': x, 'threshold': threshold}

def _smp_vit_forward(self, x_input):
    """Dict-aware replacement for torchvision's VisionTransformer.forward (top-level model)."""
    threshold = x_input['threshold'] if isinstance(x_input, dict) else 1
    x = x_input['x'] if isinstance(x_input, dict) else x_input

    n, c, h, w = x.shape
    p = self.patch_size
    n_h, n_w = h // p, w // p
    x = self.conv_proj({'x': x, 'threshold': threshold})['x']
    x = x.reshape(n, self.hidden_dim, n_h * n_w)
    x = x.permute(0, 2, 1)

    batch_class_token = self.class_token.expand(n, -1, -1)
    x = torch.cat([batch_class_token, x], dim=1)

    x = self.encoder({'x': x, 'threshold': threshold})['x']
    x = x[:, 0]

    x = self.heads({'x': x, 'threshold': threshold})
    return x['x'] if isinstance(x, dict) else x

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
        bias = fc.bias is not None
        # Copy the pretrained weights into FCPrune's own (dict-aware, maskable) MaskedLinear
        # instead of discarding it in favor of the plain fc passed in — that used to leave a
        # bare nn.Linear that can't handle the {'x','threshold'} dict every caller sends it.
        linear = FCPrune(in_features, out_features, bias=bias)
        linear.fc.weight.data = w.clone()
        if bias:
            linear.fc.bias.data = fc.bias.data.clone()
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
        bias = fc.bias is not None
        # Copy the pretrained weights into FCPrune's own (dict-aware, maskable) MaskedLinear
        # instead of discarding it in favor of the plain fc passed in — that used to leave a
        # bare nn.Linear that can't handle the {'x','threshold'} dict every caller sends it.
        linear = FCPrune(in_features, out_features, bias=bias)
        linear.fc.weight.data = w.clone()
        if bias:
            linear.fc.bias.data = fc.bias.data.clone()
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
        elif type(module) is Fire:
            _, new_fc_layers = replace_model_layers(module)
            module.forward = types.MethodType(_smp_fire_forward, module)
            module._smp_dict_io = True
            if len(new_fc_layers) > 0:
               fc_layers += [*new_fc_layers]
        elif type(module) is EncoderBlock:
            _, new_fc_layers = replace_model_layers(module)
            module.forward = types.MethodType(_smp_encoder_block_forward, module)
            module._smp_dict_io = True
            if len(new_fc_layers) > 0:
               fc_layers += [*new_fc_layers]
        elif type(module) is Encoder:
            _, new_fc_layers = replace_model_layers(module)
            module.forward = types.MethodType(_smp_encoder_forward, module)
            module._smp_dict_io = True
            if len(new_fc_layers) > 0:
               fc_layers += [*new_fc_layers]
        elif isinstance(module, torch.nn.Sequential):
            _, new_fc_layers = replace_model_layers(module)
            module.forward = types.MethodType(_smp_sequential_forward, module)
            module._smp_dict_io = True
            if len(new_fc_layers) > 0:
               fc_layers += [*new_fc_layers]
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
    # Plain nn.Linear on purpose: replace_model_layers() below wraps every nn.Linear it finds
    # in an FCPrune (mirroring what replace_top_conv does for Conv2d). Creating a MaskedLinear
    # here directly would bypass that wrapping, leaving a layer that's never added to
    # fc_layers and that still demands the {'x','threshold'} dict its raw nn.Linear siblings
    # in the same nn.Sequential don't produce.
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
    vivir dentro de FCPrune/SMP_Conv2dIm2Col con nombres y (para las conv) formas distintas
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
    m.model.forward = types.MethodType(_smp_resnet_forward, m.model)
    m.last_layer = m.model.fc
    return m

def create_resnet50_transferlearning(num_classes=10, checkpoint_path=None):
    m = resnet50(pretrained=True)
    if num_classes != 1000:
        m = replace_top(m, "fc", num_classes)
    if checkpoint_path is not None:
        load_finetuned_flat_weights(m, checkpoint_path)
    m = convert_model(m)
    m.model.forward = types.MethodType(_smp_resnet_forward, m.model)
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
    m.model.forward = types.MethodType(_smp_squeezenet_forward, m.model)
    m.last_layer = m.model.classifier[1]
    return m

def create_vit_transferlearning(num_classes=10, checkpoint_path=None):
    m = torchvision.models.vit_b_16(weights="IMAGENET1K_V1")
    if num_classes != 1000:
        m = replace_top(m, "heads.head", num_classes)
    if checkpoint_path is not None:
        load_finetuned_flat_weights(m, checkpoint_path)
    m = convert_model(m)
    m.model.forward = types.MethodType(_smp_vit_forward, m.model)
    m.last_layer = m.model.heads.head
    return m
