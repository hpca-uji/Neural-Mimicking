#=========================================================================================
# 
#   PyTorch pretained Resnet model for Transfer Learning
# 
#=========================================================================================
import types
import torch
import torchvision


def _load_model(self, path='model.pth', verbose=False):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    self.load_state_dict(checkpoint['model_state_dict'], strict=False)
    self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    epoch = checkpoint['epoch']
    if verbose:
        print(f"Model loaded from {path}, starting from epoch {epoch}")
    return epoch

def _evaluate_f(self, testloader, verbose=True):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    self.to(device)
    self.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for data in testloader:
            images, labels = data[0].to(device), data[1].to(device)
            outputs = self(images)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    acc = 100 * correct / total
    if verbose:
        print(f'Acc. on test: {acc:.3f}%', flush=True)
    return acc

def _check_pruning_rate(self):
    zeros = 0
    total = 0
    for param in self.parameters():
        numel = param.numel()
        zeros += numel - param.nonzero().size(0)
        total += numel
    return zeros / total if total > 0 else 0

def _add_model_methods(model):
    model.load_model = types.MethodType(_load_model, model)
    model.evaluate_f = types.MethodType(_evaluate_f, model)
    model.check_pruning_rate = types.MethodType(_check_pruning_rate, model)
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
    return _add_model_methods(m)

def create_resnet50_transferlearning(num_classes=10):
    m = torchvision.models.resnet50(weights="IMAGENET1K_V1")
    if num_classes != 1000:
        m = replace_top(m, "fc", num_classes)
    return _add_model_methods(m)

def create_alexnet_transferlearning(num_classes=10):
    m = torchvision.models.alexnet(weights="IMAGENET1K_V1")
    if num_classes != 1000:
        m = replace_top(m, "classifier.6", num_classes)
    return _add_model_methods(m)

def create_squeezenet1_1_transferlearning(num_classes=10):
    m = torchvision.models.squeezenet1_1(weights="IMAGENET1K_V1")
    if num_classes != 1000:
        m = replace_top_conv(m, "classifier.1", num_classes)
    return _add_model_methods(m)

def create_vit_transferlearning(num_classes=10):
    m = torchvision.models.vit_b_16(weights="IMAGENET1K_V1")
    if num_classes != 1000:
        m = replace_top(m, "heads.head", num_classes)
    return _add_model_methods(m)
