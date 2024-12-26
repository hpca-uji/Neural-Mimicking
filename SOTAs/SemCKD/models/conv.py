import torch.nn.functional as F

from .base import *
from .pruning import FCPrune

class Conv2dIm2Col(nn.Module):
    def __init__(self, in_planes, planes, kernel_size=3, stride=1, padding=1, bias=False):
        super(Conv2dIm2Col, self).__init__()
        self.in_channels = in_planes
        self.out_channels = planes
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.bias = bias
        
        self.fc = FCPrune(in_planes * kernel_size * kernel_size, planes, bias=bias)
        
        # Initialize weights for the fully connected layer
        nn.init.kaiming_normal_(self.fc.weight)
        if bias:
            nn.init.constant_(self.fc.bias, 0)

    def im2col(self, input, kernel_size, stride, padding):
        input_padded = F.pad(input, (padding, padding, padding, padding))
        patches = input_padded.unfold(2, kernel_size, stride).unfold(3, kernel_size, stride)
        patches = patches.contiguous().view(patches.size(0), patches.size(1), -1, patches.size(-2) * patches.size(-1))
        patches = patches.permute(0, 2, 1, 3).contiguous().view(patches.size(0), -1, patches.size(2) * patches.size(3))
        return patches
    
    def forward(self, x):
        batch_size, _, height, width = x.size()

        x_cols = self.im2col(x, self.kernel_size, self.stride, self.padding)
        x_cols = x_cols.view(-1, self.in_channels * self.kernel_size * self.kernel_size)
        
        out = self.fc(x_cols)

        out_height = (height + 2 * self.padding - self.kernel_size) // self.stride + 1
        out_width = (width + 2 * self.padding - self.kernel_size) // self.stride + 1
        out = out.view(batch_size, out_height, out_width, self.out_channels)
        out = out.permute(0, 3, 1, 2).contiguous()
        return out
