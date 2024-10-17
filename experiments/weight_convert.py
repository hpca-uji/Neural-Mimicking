import torch
import torch.nn as nn
import torch.optim as optim

from ..pruning import *
from ..models import resnet20
from ..datasets import *


def fc_to_conv2d(conv2dim2col_layer):
    def weights_fold(w, kernel=(3,3)):
        return w.view(w.size(0), -1, *kernel)
    
    device = torch.device('cuda' if conv2dim2col_layer.fc.weight.is_cuda else 'cpu')
    in_planes = conv2dim2col_layer.in_channels
    planes = conv2dim2col_layer.out_channels
    kernel_size = conv2dim2col_layer.kernel_size
    stride = conv2dim2col_layer.stride
    padding = conv2dim2col_layer.padding
    bias = conv2dim2col_layer.bias
    conv2d = nn.Conv2d(in_planes, planes, kernel_size=kernel_size, stride=stride, padding=padding, bias=bias)

    w = conv2dim2col_layer.fc.weight.data.cpu().detach()
    w_conv = weights_fold(w, (kernel_size, kernel_size))
    conv2d.weight.data = torch.tensor(w_conv.clone().detach(), device=device)
    return conv2d


if __name__ == "__main__":
    fc_model_path = "./weights/cifar10_resnet20.pth"
    conv_model_path = "./weights/cifar10_resnet20_conv.pth"

    torch.manual_seed(0)
    model = resnet20()
    model.optimizer = optim.Adam(model.parameters(), lr=0.001)
    model.loss = nn.CrossEntropyLoss()
    train_data, test_data = load_cifar10(batch_size=128)

    epochs = model.load_model(path=fc_model_path)
    model.evaluate_f(test_data)

    with torch.no_grad():
        model.conv1 = fc_to_conv2d(model.conv1)
        for i in range(len(model.layer1[:])):
            model.layer1[i].conv1 = fc_to_conv2d(model.layer1[i].conv1)
            model.layer1[i].conv2 = fc_to_conv2d(model.layer1[i].conv2)
        for i in range(len(model.layer2[:])):
            model.layer2[i].conv1 = fc_to_conv2d(model.layer2[i].conv1)
            model.layer2[i].conv2 = fc_to_conv2d(model.layer2[i].conv2)
        for i in range(len(model.layer3[:])):
            model.layer3[i].conv1 = fc_to_conv2d(model.layer3[i].conv1)
            model.layer3[i].conv2 = fc_to_conv2d(model.layer3[i].conv2)
        model.fc_layers = []

    model.optimizer = optim.Adam(model.parameters(), lr=0.001)
    model.save_model(epoch=epochs, path=conv_model_path)

    print("Model accuracy:", end=" ")
    model.evaluate_f(test_data)