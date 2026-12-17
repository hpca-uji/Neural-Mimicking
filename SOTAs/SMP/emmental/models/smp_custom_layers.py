import torch.nn.functional as F
from .base import *
from .pruning import FCPrune

class SMP_Conv2dIm2Col(nn.Module):
    # Marks this module as consuming/producing the {'x': tensor, 'threshold': value} protocol,
    # so generic forward adapters (see torchvision_transferlearning.py) know how to chain it.
    _smp_dict_io = True

    def __init__(self, in_planes, planes, kernel_size=3, stride=1, padding=1, bias=False):
        super(SMP_Conv2dIm2Col, self).__init__()
        self.in_channels = in_planes
        self.out_channels = planes
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.bias = bias
        self.fc = FCPrune((in_planes * kernel_size * kernel_size), planes, bias=bias)
        nn.init.kaiming_normal_(self.fc.weight)
        if bias:
            nn.init.constant_(self.fc.bias, 0)

    def im2col(self, input, kernel_size, stride, padding):
        input_padded = F.pad(input, (padding, padding, padding, padding))
        patches = input_padded.unfold(2, kernel_size, stride).unfold(3, kernel_size, stride)
        patches = patches.contiguous().view(patches.size(0), patches.size(1), -1, patches.size(-2) * patches.size(-1))
        patches = patches.permute(0, 2, 1, 3).contiguous().view(patches.size(0), -1, patches.size(2) * patches.size(3))
        return patches

    def forward(self, x_input):
        x = x_input["x"]
        threshold = x_input["threshold"]
        batch_size, _, height, width = x.size()
        x_cols = self.im2col(x, self.kernel_size, self.stride, self.padding)
        x_cols = x_cols.view(-1, self.in_channels * self.kernel_size * self.kernel_size)
        out = self.fc({'x':x_cols,  'threshold':threshold})
        out_height = (height + 2 * self.padding - self.kernel_size) // self.stride + 1
        out_width = (width + 2 * self.padding - self.kernel_size) // self.stride + 1
        out = out.view(batch_size, out_height, out_width, self.out_channels)
        out = out.permute(0, 3, 1, 2).contiguous()
        return {'x':out,  'threshold':threshold}


class SMP_BN(nn.Module):
    _smp_dict_io = True

    def __init__(self, num_features, eps=1e-05, momentum=0.1):
        super(SMP_BN, self).__init__()
        self.eps = eps
        self.momentum = momentum
        self.num_features = num_features
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))
        self.register_buffer("running_mean", torch.zeros(num_features))
        self.register_buffer("running_var", torch.ones(num_features))

    def forward(self, x_input):
        # El backbone en SMP se mantiene siempre congelado (solo se entrenan mask_scores),
        # así que las estadísticas de BatchNorm tampoco deben moverse del checkpoint
        # fine-tuneado. Antes, en modo train() (que es el modo activo durante todo
        # SMPTrainer.training_step), se recalculaban mean/var del batch actual y se
        # actualizaban running_mean/running_var vía EMA -- es decir, aunque los pesos de
        # las conv quedaran congelados, la normalización iba derivando batch a batch
        # durante las 50 épocas, hasta quedar descalibrada respecto a esos pesos fijos.
        input = x_input["x"]
        mean = self.running_mean.view(1, -1, 1, 1)
        var = self.running_var.view(1, -1, 1, 1)
        input_n = (input - mean) / torch.sqrt(var + self.eps)
        out = input_n * self.weight.view(1, -1, 1, 1) + self.bias.view(1, -1, 1, 1)
        return {'x':out,
         'threshold':x_input["threshold"]}


class SMP_RELU(nn.Module):
    _smp_dict_io = True

    def __init__(self):
        super(SMP_RELU, self).__init__()

    def forward(self, x_input):
        input = x_input["x"]
        out = F.relu(input)
        return {'x':out,  'threshold':x_input["threshold"]}


class SMP_AVG_POOL(nn.Module):

    def __init__(self):
        super(SMP_AVG_POOL, self).__init__()

    def forward(self, x_input):
        input = x_input["x"]
        out = F.avg_pool2d(input, input.size()[3])
        out = out.view(out.size(0), -1)
        return {'x':out,  'threshold':x_input["threshold"]}


class SMP_ADAPT_AVG_POOL(nn.Module):
    _smp_dict_io = True

    def __init__(self):
        super(SMP_ADAPT_AVG_POOL, self).__init__()
        self.adaptive = nn.AdaptiveAvgPool2d((1, 1))

    def forward(self, x_input):
        input = x_input["x"]
        out = self.adaptive(input)
        out = torch.flatten(out, 1)
        return {'x':out,  'threshold':x_input["threshold"]}


class SMP_MAX_POOL(nn.Module):
    _smp_dict_io = True

    def __init__(self):
        super(SMP_MAX_POOL, self).__init__()
        self.max_pool2d = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

    def forward(self, x_input):
        input = x_input["x"]
        out = self.max_pool2d(input)
        return {'x':out,  'threshold':x_input["threshold"]}


class SMP_SHORTCUT(nn.Module):

    def __init__(self, is_First_Block_In_Layer=False, planes=0):
        super(SMP_SHORTCUT, self).__init__()
        if is_First_Block_In_Layer:
            self.shortcut = LambdaLayer((lambda x: F.pad(x[:, :, ::2, ::2], (0, 0, 0, 0, planes // 4, planes // 4), "constant", 0)))
        else:
            self.shortcut = nn.Sequential()

    def forward(self, a_input, b_input):
        input_a = a_input["x"]
        input_b = b_input["x"]
        out = self.shortcut(input_b) + input_a
        return {'x':out, 
         'threshold':a_input["threshold"]}

# okay decompiling __pycache__/conv.cpython-36.pyc
