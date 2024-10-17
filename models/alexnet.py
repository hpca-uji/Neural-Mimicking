#=========================================================================================
# 
#   AlexNet implementation from scratch
# 
#=========================================================================================
import torch.nn as nn
import torch.nn.functional as F

from .base import _weights_init
from .pruning import PruningModel, FCPrune
from .conv import Conv2dIm2Col

class AlexNet(PruningModel):
    def __init__(self, num_classes):
        super(AlexNet, self).__init__()

        # Features module
        self.conv1 = Conv2dIm2Col(3, 64, kernel_size=11, stride=4, padding=2, bias=True)
        self.maxpool1 = nn.MaxPool2d(kernel_size=3, stride=2, padding=0, dilation=1)
        self.conv2 = Conv2dIm2Col(64, 192, kernel_size=5, stride=1, padding=2, bias=True)
        self.maxpool2 = nn.MaxPool2d(kernel_size=3, stride=2, padding=0, dilation=1)
        self.conv3 = Conv2dIm2Col(192, 384, kernel_size=3, stride=1, padding=1, bias=True)
        self.conv4 = Conv2dIm2Col(384, 256, kernel_size=3, stride=1, padding=1, bias=True)
        self.conv5 = Conv2dIm2Col(256, 256, kernel_size=3, stride=1, padding=1, bias=True)
        self.maxpool3 = nn.MaxPool2d(kernel_size=3, stride=2, padding=0, dilation=1)

        # Pooling
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))

        # Classifier
        self.dropout1 = nn.Dropout(0.5)
        self.fc1 = FCPrune(256 * 6 * 6, 4096, bias=True)
        self.dropout2 = nn.Dropout(0.5)
        self.fc2 = FCPrune(4096, 4096, bias=True)
        self.dropout3 = nn.Dropout(0.5)
        self.fc3 = FCPrune(4096, num_classes, bias=True)

        self.fc_layers += [self.conv1.fc, self.conv2.fc, self.conv3.fc, self.conv4.fc, self.conv5.fc,
                           self.fc1, self.fc2, self.fc3]
        
        
        self.apply(_weights_init)

    def forward(self, x):
        x = self.conv1(x)
        x = F.relu(x)
        x = self.maxpool1(x)
        x = self.conv2(x)
        x = F.relu(x)
        x = self.maxpool2(x)
        x = self.conv3(x)
        x = F.relu(x)
        x = self.conv4(x)
        x = F.relu(x)
        x = self.conv5(x)
        x = self.maxpool3(x)

        x = self.avgpool(x)
        x = x.view(x.size(0), 256 * 6 * 6)

        x = self.dropout1(x)
        x = self.fc1(x)
        x = F.relu(x)
        x = self.dropout2(x)
        x = self.fc2(x)
        x = F.relu(x)
        x = self.dropout3(x)
        x = self.fc3(x)
        return x
    
def create_alexnet(num_class=10):
    return AlexNet(num_classes=num_class)
