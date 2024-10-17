import torch
import torch.nn as nn
from tqdm import tqdm

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def train_f(self, train_data, test_data, num_epochs=10, verbose=True, training_with_n_samples=None):
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.to(device)
        if verbose:
            print("Training...")
        best_testacc = 0

        # Step 4: Training Loop
        for epoch in range(num_epochs):  # Loop over the dataset multiple times
            # Train
            self.train()
            running_loss = 0.0
            running_correct = 0.0
            running_total = 0.0
            n_samples_processed = 0
            for i, (inputs, labels) in enumerate(train_data):
                inputs, labels = inputs.to(device), labels.to(device)  # Move inputs and labels to the device
                
                self.optimizer.zero_grad()
                outputs = self(inputs)
                loss = self.loss(outputs, labels)

                _, predicted = torch.max(outputs, 1)
                running_total += labels.size(0)
                running_correct += (predicted == labels).sum().item()
                loss.backward()
                nn.utils.clip_grad_norm_(self.parameters(), 1)
                self.optimizer.step()
                
                running_loss += loss.item()


                n_samples_processed += labels.shape[0] # Limit training dataset to training_with_n_samples samples
                if training_with_n_samples is not None and n_samples_processed >= training_with_n_samples:
                    break

                if verbose and i % 100 == 99:  # Print every 100 mini-batches
                    print(f'Epoch [{epoch + 1}/{num_epochs}], Step [{i + 1}/{len(train_data)}], Loss: {running_loss / 100:.4f}', flush=True, end="\r")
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
            acc = 100 * correct / total
            if acc > best_testacc:
                best_testacc = acc
            if verbose:
                print(f'Epoch [{epoch + 1}/{num_epochs}], Test Acc.: {acc:.2f}%, Best Acc.: {best_testacc:.2f}', flush=True)

            if hasattr(self, "lr_scheduler") and self.lr_scheduler is not None:
                self.lr_scheduler.step()

        if verbose:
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
                outputs = self.forward(images)
                _, predicted = torch.max(outputs, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        print(f'Acc. on test: {100 * correct / total:.3f}%', flush=True)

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
        checkpoint = torch.load(path, map_location=torch.device(device), weights_only=False)
        self.load_state_dict(checkpoint['model_state_dict'], strict=False)
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        epoch = checkpoint['epoch']
        
        if verbose:
            print(f"Model loaded from {path}, starting from epoch {epoch}")
        return epoch
    
    def summary(self, input_shape=(1,32,32)):
        from torchsummary import summary
        summary(self, input_size=input_shape)

class LambdaLayer(nn.Module):
    def __init__(self, lambd):
        super(LambdaLayer, self).__init__()
        self.lambd = lambd

    def forward(self, x):
        return self.lambd(x)

def _weights_init(m):
    classname = m.__class__.__name__
    #print(classname)
    if isinstance(m, nn.Linear) or isinstance(m, nn.Conv2d):
        nn.init.kaiming_normal_(m.weight)

def pair(t):
    return t if isinstance(t, tuple) else (t, t)

def flatten_list(S):
    if S == []:
        return S
    if isinstance(S[0], list):
        return flatten_list(S[0]) + flatten_list(S[1:])
    return S[:1] + flatten_list(S[1:])

def get_lr_scheduler(optimizer, epochs, warmup):
    warmup_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer,
                                                         lr_lambda=lambda ep: (ep + 1) / warmup,
                                                         verbose=True)
    cosine_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,
                                                                  T_max=epochs,
                                                                  verbose=True)
    lr_scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer,
                                                         schedulers=[warmup_scheduler, cosine_scheduler],
                                                         milestones=[warmup],
                                                         verbose=True)
    return lr_scheduler

def children(module):
    if len(module.children()) == 0:
        module
    else:
        module_list = []
        for sub_module in module.children():
            module_list.append(children(sub_module))
        module_list.append(module)
        return module_list
        