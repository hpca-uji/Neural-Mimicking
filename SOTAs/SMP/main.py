import argparse
from emmental.models import *
from emmental.datasets import *
from smp_trainer import SMPTrainingArguments, SMPTrainer
import torch.optim as optim
import numpy as np
import random

parser = argparse.ArgumentParser()
parser.add_argument('--ratio', type=float, default=0)
parser.add_argument('--epochs', type=int, default=1)
args = parser.parse_args()

seed = 1
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)

train_data, test_data, n_c = load_cifar10(batch_size=128)

model = create_resnet50_transferlearning()
model = model.cuda()

trainer = SMPTrainer(model, args.ratio)
num_epochs = args.epochs
trainer.train(model, train_data, num_epochs)

model.evaluate_f(test_data)
