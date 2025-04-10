import torch
import torch.nn as nn
import transformers

class Conv1D_hector(nn.Module):
    """
    1D-convolutional layer as defined by Radford et al. for OpenAI GPT (and also used in GPT-2).

    Basically works like a linear layer but the weights are transposed.

    Args:
        nf (`int`): The number of output features.
        nx (`int`): The number of input features.
    """

    def __init__(self, conv):
        super().__init__()

        self.nf = conv.nf
        self.nx = conv.nx
        self.linear = nn.Linear(in_features=self.nx, out_features=self.nf, bias=True)
        self.linear.weight = conv.weight
        self.linear.bias = conv.bias

    def forward(self, x):
        size_out = x.size()[:-1] + (self.nf,)
        x = x.view(-1, x.size(-1))
        x = self.linear(x)
        x = x.view(size_out)
        return x

def replace_model_layers(model):
    def replace_hector(conv):        
        nx, nf = conv.nx, conv.nf

        new_conv = Conv1D_hector(nf,nx)      
        new_conv.linear.weight = conv.weight
        new_conv.linear.bias = conv.bias
        
        return new_conv
    
    for key, module in model._modules.items():
        print(key, type(module))
        if type(module) is transformers.pytorch_utils.Conv1D:
            new_conv = replace_hector(module)
            setattr(model, key, new_conv)
        else:
            replace_model_layers(module)
    return model

new


    
