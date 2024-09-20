'''
Resnet from scrach: https://github.com/jdg105/linearly-replaceable-filter-pruning/blob/master/resnet.py
Solve in GPU: https://github.com/lebedov/scikit-cuda
Original paper: https://link.springer.com/article/10.1007/s10994-024-06516-z
Comparison 1: https://github.com/csyhhu/L-OBS/tree/master


TO DO:
- Random pruning
- Compare with original paper comparinsons
- Get pruning % of all weights, size comparison
'''
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init
from torch.autograd import Variable
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import torch.nn.utils.prune as prune
import numpy as np

NLAYERSTOPRUNE = 0
ACTUALLAYER = 0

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

    def save_model(self, epoch, path='model.pth'):
        state = {
            'model_state_dict': self.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'epoch': epoch
        }
        torch.save(state, path)
        print(f"Model saved to {path}")

    def load_model(self, path='model.pth'):
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        checkpoint = torch.load(path, map_location=torch.device(device))
        self.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        epoch = checkpoint['epoch']
        
        #print(f"Model loaded from {path}, starting from epoch {epoch}")
        return epoch

    def prune(self, input_data, rate=0.5, colab=True):
        global NLAYERSTOPRUNE
        NLAYERSTOPRUNE = len(self.fc_layers)
        #print(f"{NLAYERSTOPRUNE} layers to prune")

        for fc in self.fc_layers:
            fc.make_prunable(rate=rate, colab=colab)

        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.to(device)
        input_data = input_data.to(device)
        self.eval()
        with torch.no_grad():
            self.forward(input_data)
        self.train()

        for fc in self.fc_layers:
            fc.make_noprunable()

    def prune_l1(self, rate=0.5):
        for fc in self.fc_layers:
            fc.prune_l1(rate=rate)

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
    
class FCPrune(nn.Module):
    def __init__(self, in_features, out_features, bias=True):
        super(FCPrune, self).__init__()
        self.in_features = in_features
        self.out_features = out_features

        self.fc = nn.Linear(in_features, out_features, bias=bias)
        self.weight = self.fc.weight
        self.bias = self.fc.bias
        self.mask = torch.ones_like(self.fc.weight)
        self.pruning_rate = 0.0
        self.make_noprunable()

    def make_prunable(self, rate=0.5, colab=True, n_samples_for_colab=5000):
        self.forward = self.forward_with_pruning
        self.pruning_rate = rate
        self.colab = colab
        self.n_samples_for_colab = n_samples_for_colab
    
    def make_noprunable(self):
        self.forward = self.forward_default

    def prune_l1(self, rate=0.5):
        """Prune weights by zeroing out those below the threshold."""
        prune.l1_unstructured(self.fc, name='weight', amount=rate)
        prune.remove(self.fc, 'weight')

    def forward_default(self, x):
        return self.fc(x)

    def forward_with_pruning(self, x):
        self.prune_with_weight_threshold_paper(x)
        global NLAYERSTOPRUNE, ACTUALLAYER
        ACTUALLAYER += 1
        #print(f"Pruned {ACTUALLAYER} out of {NLAYERSTOPRUNE}")
        return self.fc(x)

    def count_ratio(self):
        inputs = inputs.cpu().numpy()
        w = self.fc.weight.data.cpu().numpy()
        total_ele = w.numel()
        zero_ele = torch.sum(w == 0).item()
        if self.fc.bias is not None and not isinstance(self.fc.bias, bool):   
            b = self.fc.bias.cpu().numpy()
            total_ele += b.numel()
            zero_ele += torch.sum(b == 0).item()

        z_r = zero_ele / total_ele
        print('zero is', z_r)

    def prune_with_weight_threshold_colab_manel(self, inputs):
        def solve(a, b):
            sol = np.linalg.lstsq(a, b, rcond=0.001)
            return sol[0]

        def colab(w, mask, samples):
            w, mask = w.T, mask.T
            nrows, ncols = w.shape
            nsamples, nrows = samples.shape
            outputs = np.matmul(samples, w)
            zeros = np.zeros((nsamples,))
            for i in range(ncols):
                mask_col = mask[:, i]
                a = []
                for j in range(nrows):
                    if mask_col[j]:
                        a += [np.copy(samples[:, j])]
                a = np.array(a).transpose()
                b = outputs[:,i]
                if a.size < 1:
                    continue
                w_new = solve(a, b)
                index_j = 0
                for j in range(nrows):
                    if mask_col[j]:
                        w[j,i] = w_new[index_j]
                        index_j += 1
                    else:
                        w[j,i] = 0
            return w.T

        device = torch.device('cuda' if self.fc.weight.is_cuda else 'cpu')
        inputs = inputs.cpu().numpy()
        w_cpu = self.fc.weight.data.cpu().numpy()
        x_avg = np.average(np.abs(inputs), axis=0, keepdims=True)
        w_contribution = np.abs(x_avg * w_cpu)
        if self.fc.bias is not None and not isinstance(self.fc.bias, bool):
            b_cpu = self.fc.bias.data.cpu().numpy()
            w_contribution = np.concatenate((w_contribution, np.expand_dims(b_cpu, axis=1)), axis=1)

        q = np.quantile(w_contribution, self.pruning_rate, overwrite_input=False)
        mask = w_contribution > q
        if self.fc.bias is not None and not isinstance(self.fc.bias, bool):            
            self.fc.bias.data = torch.tensor(b_cpu * mask[:,-1], device=device)
            mask = mask[:,:-1]

        if not self.colab:
            self.fc.weight.data = torch.tensor(w_cpu * mask, device=device)
            return

        if self.n_samples_for_colab > inputs.shape[0]:
            inputs = inputs[:self.n_samples_for_colab]
        self.fc.weight.data = torch.tensor(colab(w_cpu, mask, inputs) * mask, device=device)
        return

    def prune_with_weight_threshold_colab(self, inputs):
        def solve(a, b):
            sol = np.linalg.lstsq(a, b, rcond=0.001)
            return sol[0]

        def colab(w, mask, samples):
            w, mask = w.T, mask.T
            nrows, ncols = w.shape
            nsamples, nrows = samples.shape
            zeros = np.zeros((nsamples,))
            for i in range(ncols):
                mask_col = mask[:, i]
                a = np.copy(samples)
                b = []
                for j in range(nrows):
                    if not mask_col[j]:
                        b += [np.copy(a[:, j])]
                        a[:, j] = zeros
                b = np.array(b).transpose()
                if b.size < 1:
                    continue
                alpha = solve(a, b)
                index_j = 0
                for j in range(nrows):
                    if not mask_col[j]:
                        for k in range(nrows):
                            if mask_col[k]:
                                w[k, i] += alpha[k, index_j] * w[j, i]
                        index_j += 1
            return w.T

        device = torch.device('cuda' if self.fc.weight.is_cuda else 'cpu')
        inputs = inputs.cpu().numpy()
        x_avg = np.average(np.abs(inputs), axis=0, keepdims=True)
        w_contribution = np.abs(x_avg * self.fc.weight.data.cpu().numpy())
        if self.fc.bias is not None and not isinstance(self.fc.bias, bool):
            w_contribution = np.concatenate((w_contribution, np.expand_dims(self.fc.bias.data.cpu().numpy(), axis=1)), axis=1)
        q = np.quantile(w_contribution, self.pruning_rate, overwrite_input=False)
        mask = w_contribution > q
        if self.fc.bias is not None and not isinstance(self.fc.bias, bool):            
            self.fc.bias.data = torch.tensor(self.fc.bias.data.cpu().numpy() * mask[:,-1], device=device)
            mask = mask[:,:-1]

        if not self.colab:
            self.fc.weight.data = torch.tensor(self.fc.weight.data.cpu().numpy() * mask, device=device)
            return
        if self.n_samples_for_colab > inputs.shape[0]:
            inputs = inputs[:self.n_samples_for_colab]

        self.fc.weight.data = torch.tensor(colab(self.fc.weight.data.cpu().numpy(), mask, inputs) * mask, device=device)
        return

    def prune_with_weight_threshold_paper(self, inputs):
        device = torch.device('cuda' if self.fc.weight.is_cuda else 'cpu')
        inputs = inputs.cpu().numpy()
        w_cpu = self.fc.weight.data.cpu().numpy()
        numerator = np.average(np.abs(np.einsum('ij,kj->ikj',inputs, w_cpu)), axis=0)
        denominator = np.sum(numerator, axis=0, keepdims=True)
        if self.fc.bias is not None and not isinstance(self.fc.bias, bool):   
            bias = self.fc.bias.cpu().numpy()
            denominator = denominator + np.expand_dims(bias, axis=1)

        w_contribution = numerator / denominator
        q = np.quantile(w_contribution, self.pruning_rate, overwrite_input=False)
        mask = w_contribution > q
        self.fc.weight.data = torch.tensor(w_cpu * mask, device=device)
        return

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

class ResNet(Model):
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

def get_n_samples_from_dataloader(dataloader, n):
    """
    Function to fetch n samples from a DataLoader.

    Args:
        dataloader (DataLoader): PyTorch DataLoader object.
        n (int): Number of samples to fetch.

    Returns:
        Tensor: A batch of `n` samples (images) and their corresponding labels.
    """
    all_samples = []
    all_labels = []

    # Accumulate samples until we have `n`
    for inputs, labels in dataloader:
        all_samples.append(inputs)
        all_labels.append(labels)
        
        # Check if we reached `n` samples
        if len(torch.cat(all_samples)) >= n:
            break
    
    # Concatenate all batches collected so far and limit to `n` samples
    samples_batch = torch.cat(all_samples)[:n]
    labels_batch = torch.cat(all_labels)[:n]
    
    return samples_batch, labels_batch

def data_load():
    transform = transforms.Compose([
        transforms.RandomHorizontalFlip(),  # Data augmentation
        transforms.RandomCrop(32, padding=4),  # Data augmentation
        transforms.ToTensor(),  # Convert images to PyTorch tensors
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))  # Normalize to [-1, 1]
    ])

    # Load CIFAR-10 dataset
    trainset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
    trainloader = torch.utils.data.DataLoader(trainset, batch_size=64, shuffle=True, num_workers=2)
    testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)
    testloader = torch.utils.data.DataLoader(testset, batch_size=64, shuffle=False, num_workers=2)
    classes = ('plane', 'car', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck')
    return trainloader, testloader


if __name__ == "__main__":
    torch.manual_seed(0)
    model_path = "./cifar10_model.pth"
    model = resnet20()
    model.optimizer = optim.Adam(model.parameters(), lr=0.001)
    model.loss = nn.CrossEntropyLoss()
    train_data, test_data = data_load()
    #test_forward(model)

    if True: # Train
        num_epochs = 1
        model.train_f(train_data, test_data, num_epochs=num_epochs)
        model.save_model(epoch=num_epochs, path=model_path)

    if True: # Load weights
        model.load_model(path=model_path)

    if True: # Evaluate
        print("Model accuracy:", end=" ")
        model.evaluate_f(test_data)

    if False: # Prune with L1
        for p in range(1, 9, 1):
            pruning_rate = p * 0.1
            model.load_model(path=model_path)
            model.prune_l1(rate=pruning_rate)
            print(f"Pruning {pruning_rate*100:.1f}% with L1:", end=" ")
            model.evaluate_f(test_data)

    if False: # Prune with colab
        for p in range(1, 9, 1):
            pruning_rate = p * 0.1
            model.load_model(path=model_path)
            num_samples = 5000
            input_data, _ = get_n_samples_from_dataloader(train_data, num_samples)
            model.prune(input_data, rate=pruning_rate, colab=True)
            print(f"Pruning {pruning_rate*100:.1f}% with colab:", end=" ")
            model.evaluate_f(test_data)

    if False: # Prune with NO colab
        for p in range(1, 9, 1):
            pruning_rate = p * 0.1
            model.load_model(path=model_path)
            num_samples = 5000
            input_data, _ = get_n_samples_from_dataloader(train_data, num_samples)
            model.prune(input_data, rate=pruning_rate, colab=False)
            print(f"Pruning {pruning_rate*100:.1f}% with NO colab:", end=" ")
            model.evaluate_f(test_data)


