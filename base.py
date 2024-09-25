import torch
import torch.nn as nn

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def train_f(self, train_data, test_data, num_epochs=10):
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.to(device)
        print("Training...")
        best_testacc = 0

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
                nn.utils.clip_grad_norm_(self.parameters(), 1)
                self.optimizer.step()
                
                running_loss += loss.item()
                if i % 100 == 99:  # Print every 100 mini-batches
                    print(f'\rEpoch [{epoch + 1}/{num_epochs}], Step [{i + 1}/{len(train_data)}], Loss: {running_loss / 100:.4f}', flush=True, end="")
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
            print(f'\rEpoch [{epoch + 1}/{num_epochs}], Test Acc.: {acc:.2f}%, Best Acc.: {best_testacc:.2f}', flush=True)

            if hasattr(self, "lr_scheduler"):
                self.lr_scheduler.step()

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

        print(f'Acc. on test: {100 * correct / total:.3f}%')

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

class LambdaLayer(nn.Module):
    def __init__(self, lambd):
        super(LambdaLayer, self).__init__()
        self.lambd = lambd

    def forward(self, x):
        return self.lambd(x)
    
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