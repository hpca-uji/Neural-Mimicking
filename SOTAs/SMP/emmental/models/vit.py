#=========================================================================================
# 
#   ViT Layers and models from scratch
# 
#=========================================================================================
import torch
import torch.nn as nn
from einops import rearrange
from einops.layers.torch import Rearrange

from .base import _weights_init, flatten_list, pair
from .pruning import PruningModel, FCPrune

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
    
def create_vit_cifar10():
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