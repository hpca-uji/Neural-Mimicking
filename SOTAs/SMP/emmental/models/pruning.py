import torch, torch.nn as nn, torch.nn.utils.prune as prune, numpy as np, time
from sklearn.linear_model import Lasso
from .base import *
from .masked_nn import MaskedLinear

class FCPrune(nn.Module):

    def __init__(self, in_features, out_features, bias=True):
        super(FCPrune, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.fc = MaskedLinear(in_features, out_features, bias)
        self.weight = self.fc.weight
        self.bias = self.fc.bias
        self.mask = torch.ones_like(self.fc.weight)
        self.pruning_rate = 0.0
        self.make_noprunable()

    def make_prunable(self, method, rate=0.5):
        self.forward = self.forward_with_pruning
        self.pruning_method = method
        self.pruning_rate = rate

    def prune_without_input(self, method, rate=0.5):
        method(fc=(self.fc), pruning_rate=rate)

    def make_noprunable(self):
        self.forward = self.forward_default
        self.output = None

    def apply_pruning(self):
        if hasattr(self.fc, "weight_mask"):
            prune.remove(self.fc, "weight")
        if hasattr(self.fc, "bias_mask"):
            prune.remove(self.fc, "bias")

    def forward_default(self, x_input):
        # self.fc is swapped over the pruning lifecycle (dict-aware MaskedLinear while
        # scoring/training, plain nn.Linear once apply_pruning_smp bakes in the final mask
        # via torch.nn.utils.prune so check_pruning_rate() can see real zeros). Adapt the
        # call to whichever one is currently installed instead of assuming a fixed protocol.
        if isinstance(x_input, dict):
            x, threshold = x_input['x'], x_input['threshold']
        else:
            x, threshold = x_input, 1
        if getattr(self.fc, '_smp_dict_io', False):
            return self.fc({'x': x, 'threshold': threshold})
        return self.fc(x)

    def forward_store_outputs(self, x):
        output = torch.matmul(x, self.fc.weight.transpose(0, 1))
        max_size = x.shape[1] * self.store_outputs_factor
        if output.shape[0] > max_size:
            self.output = output[:max_size]
        else:
            self.output = output
        self.output = self.output.to(torch.device("cpu"))
        if self.fc.bias is not None:
            if not isinstance(self.fc.bias, bool):
                return output + self.fc.bias
        return output

    def forward_with_pruning(self, x):
        self.pruning_method(fc=(self.fc), pruning_rate=(self.pruning_rate), inputs=x, outputs=(self.output))
        return self.fc(x)

    def forward_get_size(self, x):
        output = self.fc(x)
        print(f"Batch,in,out;{x.shape[0]};{x.shape[1]};{output.shape[1]};")
        return output

    def count_ratio(self):
        w = self.fc.weight.data.cpu().numpy()
        total_ele = w.numel()
        zero_ele = torch.sum(w == 0).item()
        if self.fc.bias is not None:
            if not isinstance(self.fc.bias, bool):
                b = self.fc.bias.cpu().numpy()
                total_ele += b.numel()
                zero_ele += torch.sum(b == 0).item()
        z_r = zero_ele / total_ele
        print("zero is", z_r)


class PruningModel(Model):

    def __init__(self, model=None):
        super(PruningModel, self).__init__()
        self.fc_layers = []
        if model is not None:
            self.model = model

    def prune(self, method, rate=0.5, input_data=None, collab_f=None, input_data_for_collab=None, store_outputs_factor=10):
        with torch.no_grad():
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.to(device)
            if input_data is not None:
                input_data = input_data.to(device)
            if input_data_for_collab is not None:
                input_data_for_collab = input_data_for_collab.to(device)
            if collab_f is not None:
                for fc in self.fc_layers:
                    fc.forward = fc.forward_store_outputs
                    fc.store_outputs_factor = store_outputs_factor

                self.forward(input_data_for_collab)
            if input_data is not None:
                for fc in self.fc_layers:
                    fc.make_prunable(method, rate=rate)

                self.forward(input_data)
            else:
                for fc in self.fc_layers:
                    fc.prune_without_input(method, rate=rate)

            if collab_f is not None:
                for fc in self.fc_layers:
                    fc.make_prunable(collab_f, rate=rate)

                self.forward(input_data_for_collab)
        for fc in self.fc_layers:
            fc.make_noprunable()

    def apply_pruning(self):
        for fc in self.fc_layers:
            fc.apply_pruning()

    def forward_get_size(self, train_data, test_data):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.to(device)
        print(f"Number of batches for training/testing: {len(train_data)}; {len(test_data)}")
        for inputs, labels in train_data:
            inputs, labels = inputs.to(device), labels.to(device)
            for fc in self.fc_layers:
                fc.forward = fc.forward_get_size

            self.forward(inputs)
            for fc in self.fc_layers:
                fc.forward = fc.forward_default

            break

    def check_pruning_rate(self):
        # layer.fc.current_mask only exists while layer.fc is still the mask-scoring
        # MaskedLinear; apply_pruning_smp() (models/smp.py) later swaps it for a plain
        # nn.Linear with the mask baked into its weights via torch.nn.utils.prune, so count
        # actual zeros across all parameters instead (matches models/pruning_old.py and
        # models/torchvision_transferlearning.py's check_pruning_rate elsewhere in this repo).
        zeros = 0
        total = 0
        for param in self.parameters():
            numel = param.numel()
            zeros += numel - param.nonzero().size(0)
            total += numel

        if total > 0:
            zeros = zeros / total
            
        return zeros

    def forward(self, x):
        return self.model(x)

