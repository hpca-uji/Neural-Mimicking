import torch
import torch.nn as nn
import numpy as np

from models.conv import Conv2dIm2Col
from models.base import _weights_init

# Im2Col -> Cov2D(Img) = Fold(FC(Unfold(Img)))
def conv_to_Conv2dIm2Col(conv):
    def weights_unfold(w):
        return w.view(w.size(0), -1)


    new_conv = Conv2dIm2Col(in_planes=conv.in_channels,
                            planes=conv.out_channels,
                            kernel_size=conv.kernel_size[0],
                            stride=conv.stride[0],
                            padding=conv.padding[0],
                            bias=hasattr(conv, "bias") and conv.bias is not None)
    
    weight = conv.weight
    
    new_conv.fc.fc.weight.data = weights_unfold(conv.weight.data)
    if hasattr(conv, "bias") and conv.bias is not None:
        new_conv.fc.fc.bias.data = weights_unfold(conv.bias.data)[:,0]
    
    return new_conv


conv = torch.nn.Conv2d(3, 5, 3, stride=1, padding=0, dilation=1, groups=1, bias=True, padding_mode='zeros', device=None, dtype=None)
conv.apply(_weights_init)
conv.train()

new_conv = conv_to_Conv2dIm2Col(conv)
new_conv.train()

inp = torch.randn(5, 3, 27, 27)

out1 = conv(inp)
out2 = new_conv(inp)

diff = out1 - out2
diff = np.abs(diff.detach().numpy())
print(np.mean(diff))
print(np.max(diff))