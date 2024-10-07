#=========================================================================================
# 
#   LeNet implementation from scratch
# 
#=========================================================================================
import torch.nn as nn
import torch.nn.functional as F

from .base import _weights_init
from .pruning import PruningModel, FCPrune
from .conv import Conv2dIm2Col

class LeNet(PruningModel):
    def __init__(self, num_classes):
        super(LeNet, self).__init__()

        # Features module
        self.conv1 = Conv2dIm2Col(3, 6, kernel_size=5, stride=1, padding=0, bias=True)
        self.maxpool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv2 = Conv2dIm2Col(6, 16, kernel_size=5, stride=1, padding=0, bias=True)
        self.maxpool2 = nn.MaxPool2d(kernel_size=2, stride=2)

        # Classifier
        self.fc1 = FCPrune(16 * 5 * 5, 120, bias=True)
        self.fc2 = FCPrune(120, 84, bias=True)
        self.fc3 = FCPrune(84, num_classes, bias=True)

        self.fc_layers += [self.conv1.fc, self.conv2.fc,
                           self.fc1, self.fc2, self.fc3]
        
        self.apply(_weights_init)

    def forward(self, x):
        x = self.conv1(x)
        x = F.sigmoid(x)
        x = self.maxpool1(x)
        x = self.conv2(x)
        x = F.sigmoid(x)
        x = self.maxpool2(x)

        x = x.view(x.size(0), 16 * 5 * 5)

        x = self.fc1(x)
        x = F.sigmoid(x)
        x = self.fc2(x)
        x = F.sigmoid(x)
        x = self.fc3(x)
        return x
    
def create_lenet(num_class=10):
    return LeNet(num_classes=num_class)
