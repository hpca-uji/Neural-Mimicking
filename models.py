import torch
import torch.nn as nn
import torch.nn.functional as F

from pruning import *

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def train_f(self, train_data, test_data, num_epochs=10):
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.to(device)

        # Step 4: Training Loop
        for epoch in range(num_epochs):  # Loop over the dataset multiple times
            # Train
            self.train()
            running_loss = 0.0
            for i, data in enumerate(train_data, 0):
                inputs, labels = data[0].to(device), data[1].to(device)  # Move inputs and labels to the device
                
                self.optimizer.zero_grad()
                outputs = self(inputs)
                loss = self.loss(outputs, labels)
                loss.backward()
                self.optimizer.step()
                
                running_loss += loss.item()
                if i % 100 == 99:  # Print every 100 mini-batches
                    print(f'Epoch [{epoch + 1}/{num_epochs}], Step [{i + 1}/{len(train_data)}], Loss: {running_loss / 100:.4f}', flush=True)
                    running_loss = 0.0

            # Evaluate
            self.eval()
            correct = 0
            total = 0
            with torch.no_grad():  # Disable gradient calculation for testing
                for data in test_data:
                    images, labels = data[0].to(device), data[1].to(device)
                    outputs = self(images)
                    _, predicted = torch.max(outputs, 1)
                    total += labels.size(0)
                    correct += (predicted == labels).sum().item()
            print(f'Epoch [{epoch + 1}/{num_epochs}], Test Accuracy: {100 * correct / total:.2f}%', flush=True)

        print('Finished Training')

    def evaluate_f(self, testloader):
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.to(device)
        self.eval()  # Set the model to evaluation mode
        correct = 0
        total = 0
        with torch.no_grad():  # Disable gradient calculation for testing
            for data in testloader:
                images, labels = data[0].to(device), data[1].to(device)
                outputs = self(images)
                _, predicted = torch.max(outputs, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        print(f'Accuracy on 10,000 test images: {100 * correct / total:.2f}%')

    def save_model(self, epoch, path='model.pth', verbose=True):
        state = {
            'model_state_dict': self.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'epoch': epoch
        }
        torch.save(state, path)
        if verbose:
            print(f"Model saved to {path}")

    def load_model(self, path='model.pth', verbose=False):
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        checkpoint = torch.load(path, map_location=torch.device(device))
        self.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        epoch = checkpoint['epoch']
        
        if verbose:
            print(f"Model loaded from {path}, starting from epoch {epoch}")
        return epoch


def _weights_init(m):
    classname = m.__class__.__name__
    #print(classname)
    if isinstance(m, nn.Linear) or isinstance(m, nn.Conv2d):
        nn.init.kaiming_normal_(m.weight)

class LambdaLayer(nn.Module):
    def __init__(self, lambd):
        super(LambdaLayer, self).__init__()
        self.lambd = lambd

    def forward(self, x):
        return self.lambd(x)
    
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
        self.fc_layers = []
        self.in_planes = 16

        self.conv1 = Conv2dIm2Col(3, 16, kernel_size=3, stride=1, padding=1, bias=False)
        self.fc_layers += [self.conv1.fc]
        self.bn1 = nn.BatchNorm2d(16)
        self.layer1 = self._make_layer(block, 16, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, 32, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, 64, num_blocks[2], stride=2)
        self.linear = FCPrune(64, num_classes)
        self.fc_layers += [self.linear]

        self.apply(_weights_init)

    def _make_layer(self, block, planes, num_blocks, stride):
        strides = [stride] + [1]*(num_blocks-1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_planes, planes, stride))
            self.in_planes = planes * block.expansion

        for block in layers:
            self.fc_layers += block.conv1.fc, block.conv2.fc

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




