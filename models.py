import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from einops.layers.torch import Rearrange

from base import *
from pruning import *

def _weights_init(m):
    classname = m.__class__.__name__
    #print(classname)
    if isinstance(m, nn.Linear) or isinstance(m, nn.Conv2d):
        nn.init.kaiming_normal_(m.weight)
    
#=========================================================================================
# 
#   CNN Layers and models
# 
#=========================================================================================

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

class BasicBlock(nn.Module):
    expansion = 1
    def __init__(self, in_planes, planes, stride=1, option='A'):
        super(BasicBlock, self).__init__()
        self.conv1 = Conv2dIm2Col(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = Conv2dIm2Col(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes:
            self.shortcut = LambdaLayer(lambda x:
                                        F.pad(x[:, :, ::2, ::2], (0, 0, 0, 0, planes//4, planes//4), "constant", 0))
        
    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out
    
    def forward_with_pruning(self, x, prune_ammount=0.5):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out

class ResNet(PruningModel):
    def __init__(self, block, num_blocks, num_classes=10):
        super(ResNet, self).__init__()
        self.in_planes = 16

        self.conv1 = Conv2dIm2Col(3, 16, kernel_size=3, stride=1, padding=1, bias=False)
        self.fc_layers += [self.conv1.fc]
        self.bn1 = nn.BatchNorm2d(16)
        self.layer1 = self._make_layer(block, 16, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, 32, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, 64, num_blocks[2], stride=2)
        self.linear = FCPrune(64, num_classes)
        self.fc_layers += [self.linear]
        self.fc_layers = flatten_list(self.fc_layers)

        self.apply(_weights_init)

    def _make_layer(self, block, planes, num_blocks, stride):
        strides = [stride] + [1]*(num_blocks-1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_planes, planes, stride))
            self.in_planes = planes * block.expansion

        for block in layers:
            self.fc_layers += [block.conv1.fc, block.conv2.fc]

        return nn.Sequential(*layers)

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = F.avg_pool2d(out, out.size()[3])
        out = out.view(out.size(0), -1)
        out = self.linear(out)
        return out

def resnet20(num_class=10):
    return ResNet(BasicBlock, [3, 3, 3], num_classes=num_class)


#=========================================================================================
# 
#   ViT Layers and models
# 
#=========================================================================================

def posemb_sincos_2d(patches, temperature = 10000):
    _, h, w, dim, device, dtype = *patches.shape, patches.device, patches.dtype

    y, x = torch.meshgrid(torch.arange(h, device = device), torch.arange(w, device = device), indexing = 'ij')
    assert (dim % 4) == 0, 'feature dimension must be multiple of 4 for sincos emb'
    omega = torch.arange(dim // 4, device = device) / (dim // 4 - 1)
    omega = 1. / (temperature ** omega)

    y = y.flatten()[:, None] * omega[None, :]
    x = x.flatten()[:, None] * omega[None, :] 
    pe = torch.cat((x.sin(), x.cos(), y.sin(), y.cos()), dim = 1)
    return pe.type(dtype)

class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim, dropout):
        super().__init__()
        self.layernorm = nn.LayerNorm(dim)
        self.fc1 = FCPrune(dim, hidden_dim, bias=True)
        self.act1 = nn.GELU()
        self.dropout1 = nn.Dropout(dropout)
        self.fc2 = FCPrune(hidden_dim, dim, bias=True)
        self.act2 = nn.GELU()
        self.dropout2 = nn.Dropout(dropout)
        self.fc_layers = [self.fc1, self.fc2]

    def forward(self, x):
        x = self.layernorm(x)
        x = self.fc1(x)
        x = self.act1(x)
        x = self.dropout1(x)
        x = self.fc2(x)
        x = self.act2(x)
        x = self.dropout2(x)
        return x

class Attention(nn.Module):
    def __init__(self, dim, heads = 8, dim_head = 64, dropout=0.1):
        super().__init__()
        inner_dim = dim_head *  heads
        self.heads = heads

        self.layernorm = nn.LayerNorm(dim)
        self.fc_qkv = FCPrune(dim, inner_dim * 3, bias = False)
        self.softmax = nn.Softmax(dim = -1)
        self.scale = dim_head ** -0.5
        self.fc_o = FCPrune(inner_dim, dim, bias = False)
        self.dropout = nn.Dropout(dropout)

        self.fc_layers = [self.fc_qkv, self.fc_o]

    def forward(self, x):
        x = self.layernorm(x)

        qkv = self.fc_qkv(x).chunk(3, dim = -1)
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h = self.heads), qkv)

        dots = torch.matmul(q, k.transpose(-1, -2)) * self.scale

        attn = self.softmax(dots)

        out = torch.matmul(attn, v)
        out = rearrange(out, 'b h n d -> b n (h d)')
        out = self.fc_o(out)
        out = self.dropout(out)
        return out

class Transformer(nn.Module):
    def __init__(self, dim, depth, heads, dim_head, mlp_dim, dropout):
        super().__init__()
        self.layers = nn.ModuleList([])
        self.fc_layers = []
        for _ in range(depth):
            mha = Attention(dim, heads = heads, dim_head = dim_head, dropout=dropout)
            ff = FeedForward(dim, mlp_dim, dropout)
            self.layers.append(nn.ModuleList([mha, ff]))
            self.fc_layers += [*mha.fc_layers, *ff.fc_layers]

    def forward(self, x):
        for mha, ff in self.layers:
            x = mha(x) + x
            x = ff(x) + x
        return x

class SimpleViT(PruningModel):
    def __init__(self, *, image_size, patch_size, num_classes, dim, depth, heads, mlp_dim, channels = 3, dropout=0.1):
        super().__init__()
        image_height, image_width = pair(image_size)
        patch_height, patch_width = pair(patch_size)
        dim_head = int(dim // heads)

        assert image_height % patch_height == 0 and image_width % patch_width == 0, 'Image dimensions must be divisible by the patch size.'

        num_patches = (image_height // patch_height) * (image_width // patch_width)
        patch_dim = channels * patch_height * patch_width

        self.rearrange = Rearrange('b c (h p1) (w p2) -> b h w (p1 p2 c)', p1 = patch_height, p2 = patch_width)
        self.fc1 = FCPrune(patch_dim, dim, bias=True)
        self.dropout1 = nn.Dropout(dropout)

        self.transformer = Transformer(dim, depth, heads, dim_head, mlp_dim, dropout)

        self.layernorm = nn.LayerNorm(dim)
        self.fc2 = FCPrune(dim, num_classes, bias=True)   

        self.fc_layers += [self.fc1, *self.transformer.fc_layers, self.fc2]
        self.fc_layers = flatten_list(self.fc_layers)
        
        self.apply(_weights_init)

    def forward(self, img):
        *_, h, w, dtype = *img.shape, img.dtype

        x = self.rearrange(img)
        x = self.fc1(x)
        pe = posemb_sincos_2d(x)
        x = rearrange(x, 'b ... d -> b (...) d') + pe
        x = self.dropout1(x)

        x = self.transformer(x)
        x = x.mean(dim = 1)

        x = self.layernorm(x)
        x = self.fc2(x)
        return x
    
class ViT(PruningModel):
    def __init__(self, *, image_size, patch_size, num_classes, dim, depth, heads, mlp_dim, channels = 3, dropout=0.1):
        super().__init__()
        self.image_height, self.image_width = pair(image_size)
        self.patch_height, self.patch_width = pair(patch_size)
        self.channels = channels
        self.hidden_dim = dim
        dim_head = int(dim // heads)

        assert self.image_height % self.patch_height == 0 and self.image_width % self.patch_width == 0, 'Image dimensions must be divisible by the patch size.'


        n = self.image_height * self.image_width // (self.patch_height * self.patch_width)
        self.pos_embedding = nn.Parameter(torch.randn(1, n + 1, dim))

        self.fc1 = FCPrune(self.patch_height * self.patch_width * channels, dim)
        self.cls_token = torch.nn.Parameter(torch.randn(1, 1, dim))
        self.dropout1 = nn.Dropout(dropout)

        self.transformer = Transformer(dim, depth, heads, dim_head, mlp_dim, dropout)


        self.fc2 = FCPrune(dim, num_classes, bias=True) 
        self.dropout2 = nn.Dropout(dropout)

        self.fc_layers += [self.fc1, *self.transformer.fc_layers, self.fc2]
        self.fc_layers = flatten_list(self.fc_layers)
        
        self.apply(_weights_init)

    def forward(self, x):
        x = x.unfold(-2, self.patch_height, self.patch_width)
        x = x.unfold(-2, self.patch_height, self.patch_width)  # x: B x C x H/P x W/P x P x P
        x = x.permute(0, 2, 3, 4, 5, 1)  # x: B x H/P x W/P x P x P x C
        x = x.reshape(x.shape[0],
                      x.shape[1] * x.shape[2],
                      self.patch_height * self.patch_width * self.channels)  # x: B x N x P^2*C

        x = self.fc1(x)
        token = torch.broadcast_to(self.cls_token, (x.shape[0], 1, self.hidden_dim))
        x = torch.cat([token, x], dim=1)

        pos_embed = torch.broadcast_to(self.pos_embedding,
                                    (x.shape[0], self.pos_embedding.shape[1], self.pos_embedding.shape[2]))
        x = x + pos_embed
        x = self.dropout1(x)

        x = self.transformer(x)

        x = x[:,0,:]
        x = self.fc2(x)
        x = self.dropout2(x)
        return x
    
def vit_cifar10():
    return ViT(
        image_size=32,
        channels=3,
        num_classes=10,
        patch_size=4,
        dim=256,
        mlp_dim=256,
        heads=4,
        depth=4,
        dropout=0.3
    )
