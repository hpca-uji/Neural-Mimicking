from typing import Optional, Dict
from dataclasses import dataclass, field

import os
import numpy as np
import copy

import torch
from torch import nn
from transformers import TrainingArguments, AdamW
from emmental.models.binarizer import TopKBinarizer


def regularization(model: nn.Module, mode: str):
    regu, counter = 0, 0
    for name, param in model.named_parameters():
        if "mask_scores" in name:
            if mode == "l1":
                regu += torch.norm(torch.sigmoid(param), p=1) / param.numel()
            elif mode == "l0":
                regu += torch.sigmoid(param - 2 / 3 * np.log(0.1 / 1.1)).sum() / param.numel()
            else:
                ValueError("Don't know this mode.")
            counter += 1
    return regu / counter

def schedule_threshold(
    step: int,
    total_step: int,
    warmup_steps: int,
    initial_threshold: float,
    final_threshold: float,
    initial_warmup: int,
    final_warmup: int,
    final_lambda: float,
    linear: bool = False,
):
    assert total_step - final_warmup * warmup_steps > 0
    if step <= initial_warmup * warmup_steps:
        threshold = initial_threshold
    elif step > (total_step - final_warmup * warmup_steps):
        threshold = final_threshold
    else:
        spars_warmup_steps = initial_warmup * warmup_steps
        spars_schedu_steps = (final_warmup + initial_warmup) * warmup_steps
        mul_coeff = 1 - (step - spars_warmup_steps) / (total_step - spars_schedu_steps)
        if linear:
            threshold = final_threshold + (initial_threshold - final_threshold) * (mul_coeff ** 1)
        else:
            threshold = final_threshold + (initial_threshold - final_threshold) * (mul_coeff ** 3)
    regu_lambda = final_lambda * threshold / final_threshold
    return threshold, regu_lambda

@dataclass
class SMPTrainingArguments():
    mask_scores_learning_rate: float = field(
        default=1e-3,
    )
    initial_threshold: float = field(
        default=1.0,
    )
    final_threshold: float = field(
        default=1.0,
    )
    initial_warmup: int = field(
        default=1,
    )
    final_warmup: int = field(
        default=2,
    )

    pruning_method: str = field(
        default='topK',
    )
    mask_init: str = field(
        default='constant',
    )
    mask_scale: float = field(
        default=0.0,
    )
    regularization: Optional[str] = field(
        default='l1',
    )
    final_lambda: float = field(
        default=0.0
    )
    global_topk: bool = field(
        default=False
    )
    global_topk_frequency_compute: int = field(
        default=1,
    )
    
    max_steps: int = field(default=10)

    threshold_warmup_steps: int = field(default=2)

    warmup_threshold_step: Optional[int] = field(default=30)
    warmup_regu_step: Optional[int] = field(default=30)
    linear_threshold: bool = field(default=False)

    temperature: float = field(default=2.0)
    alpha_distil: float = field(default=0.5)
    alpha_ce: float = field(default=0.5)

    magnitude_topk_threshold: bool = field(default=True)
    magnitude_topk_threshold_p: float = field(default=1.0)

    threshold_hold_step: int = field(default=0)
    
    learning_rate = 3e-2 
    adam_epsilon = 0.999
    weight_decay = 1e-4

class SMPTrainer:
    threshold = 1.0
    teacher_model = None
    regu_lambda = 0
    regu_trigger = False
    threshold_mem = None

    log_regu_loss = 0
    log_cls_loss = 0

    use_qa = False
    global_step = 0
    optimizer = None

    def __init__(self, model, pruning_ratio):
        self.args = SMPTrainingArguments(final_threshold=round(1-pruning_ratio, 1))
        self.model = model
        self.teacher_model = copy.deepcopy(model)
    
    def set_teacher_model(self, teacher_model):
        self.teacher_model = teacher_model.to(self.args.device)

    def create_optimizer(self):
        """
        Setup the optimizer.

        We provide a reasonable default that works well. If you want to use something else, you can pass a tuple in the
        Trainer's init through :obj:`optimizers`, or subclass and override this method in a subclass.
        """
        if self.optimizer is None:
            no_decay = ["bias", "LayerNorm.weight"]
            for n, p in self.model.named_parameters():
                if 'mask_score' not in n:
                    p.requires_grad = False
            
            optimizer_grouped_parameters = [
                {
                    "params": [p for n, p in self.model.named_parameters() if "mask_score" in n and p.requires_grad],
                    "lr": self.args.mask_scores_learning_rate,
                },
                {
                    "params": [
                        p for n, p in self.model.named_parameters()
                        if "mask_score" not in n and p.requires_grad and not any(nd in n for nd in no_decay)
                    ],
                    "lr": self.args.learning_rate,
                    "weight_decay": self.args.weight_decay,
                },
                {
                    "params": [
                        p for n, p in self.model.named_parameters()
                        if "mask_score" not in n and p.requires_grad and any(nd in n for nd in no_decay)
                    ],
                    "lr": self.args.learning_rate,
                    "weight_decay": 0.0,
                },
            ]

            self.optimizer = AdamW(optimizer_grouped_parameters, lr=self.args.learning_rate, eps=self.args.adam_epsilon)
        return self.optimizer

    def training_step(self, model, inputs, max_training_steps) -> torch.Tensor:
        """
        Perform a training step on a batch of inputs.

        Args:
            model (:obj:`nn.Module`):
                The model to train.
            inputs (:obj:`Dict[str, Union[torch.Tensor, Any]]`):
                The inputs and targets of the model.

                The dictionary will be unpacked before being fed to the model. Most models expect the targets under the
                argument :obj:`labels`. Check your model's documentation for all accepted arguments.

        Return:
            :obj:`torch.Tensor`: The tensor with training loss on this batch.
        """
        model.train()

        num_training_steps= max_training_steps

        threshold, regu_lambda = schedule_threshold(
            step=self.global_step,
            total_step=num_training_steps,
            warmup_steps=self.args.threshold_warmup_steps,
            final_threshold=self.args.final_threshold,
            initial_threshold=self.args.initial_threshold,
            final_warmup=self.args.final_warmup,
            initial_warmup=self.args.initial_warmup,
            final_lambda=self.args.final_lambda,
        )
        
        inputs = {'x': inputs[0].to('cuda'), 'labels': inputs[1].to('cuda')}

        if 'topK' in self.args.pruning_method:
            if self.args.warmup_threshold_step is not None:
                step = self.global_step
                if self.args.threshold_hold_step > 0:
                    step = step // (self.args.threshold_hold_step + 1)
                final_threshold = self.args.final_threshold
                initial_threshold = self.args.initial_threshold
                if step > self.args.warmup_threshold_step:
                    threshold = final_threshold
                else:
                    spars_warmup_steps = 0
                    spars_schedu_steps = self.args.warmup_threshold_step
                    mul_coeff = 1 - (step - spars_warmup_steps) / spars_schedu_steps
                    if self.args.linear_threshold:
                        threshold = final_threshold + (initial_threshold - final_threshold) * (mul_coeff ** 1)
                    else:
                        threshold = final_threshold + (initial_threshold - final_threshold) * (mul_coeff ** 3)
                if self.args.warmup_regu_step is not None:
                    final_threshold = 0.1
                    initial_threshold = 0
                    if step > self.args.warmup_regu_step:
                        _threshold = final_threshold
                    else:
                        spars_warmup_steps = 0
                        spars_schedu_steps = self.args.warmup_regu_step
                        mul_coeff = 1 - (step - spars_warmup_steps) / spars_schedu_steps
                        if self.args.linear_threshold:
                            _threshold = final_threshold + (initial_threshold - final_threshold) * (mul_coeff ** 1)
                        else:
                            _threshold = final_threshold + (initial_threshold - final_threshold) * (mul_coeff ** 3)
                    regu_lambda = self.args.final_lambda * _threshold / final_threshold

            self.threshold = threshold

            if self.args.magnitude_topk_threshold:
                self.set_magnitude_topk_threshold(model, threshold)

        inputs['threshold'] = threshold

        if self.teacher_model is not None:
            loss, logits_stu = self.compute_loss(model, inputs)
    
            with torch.no_grad():
                inputs['threshold'] = 1.0
                logits_tea = self.teacher_model(inputs)

            loss_logits = (
                nn.functional.kl_div(
                    input=nn.functional.log_softmax(logits_stu / self.args.temperature, dim=-1),
                    target=nn.functional.softmax(logits_tea / self.args.temperature, dim=-1),
                    reduction="batchmean",
                )
                * (self.args.temperature ** 2)
            )

            loss = self.args.alpha_distil * loss_logits + self.args.alpha_ce * loss
        else:
            loss, _ = self.compute_loss(model, inputs)

        # Regularization
        if self.args.regularization is not None:
            regu_ = regularization(model=model, mode=self.args.regularization)
            self.regu_lambda = regu_lambda
            self.log_regu_loss += regu_
            loss = loss + regu_lambda * regu_
 
        loss.backward()
        #print('current threshold', threshold)
        return loss.detach()

    def compute_loss(self, model, inputs):    
        loss_f = nn.CrossEntropyLoss() 
        outputs = model(inputs)
        loss = loss_f(outputs, inputs['labels'])
        return loss, outputs

    def train(self, model, loader, epochs):
        self.create_optimizer()
        for e in range(epochs):
            print('epoch', e)
            for i, inputs in enumerate(loader):
                self.optimizer.zero_grad()
                loss = self.training_step(model, inputs, len(loader))        
                self.optimizer.step()
                self.global_step+=1
                #print('current epoch', e)
                #print('current loss', loss.item())
                if i == 70:
                    break
            self.adjust_lr(e, epochs)
    
    def adjust_lr(self, current_epoch, total_epoch):
        if current_epoch + 1 == total_epoch/2:
            for group in self.optimizer.param_groups:
                group['lr'] = group['lr']/10

    def set_magnitude_topk_threshold(self, model, threshold):
        with torch.no_grad():
            mag_mask_scores = []
            for i, layer in enumerate(model.fc_layers):
                p =  1 / self.args.magnitude_topk_threshold_p
                mag_mask_scores.append([
                    (p * layer.fc.mask_scores).sigmoid().mean().item(),
                ])

            sum_mag_mask_scores = [sum(j[i] for j in mag_mask_scores) for i in range(len(mag_mask_scores[0]))]

            t = threshold * len(mag_mask_scores)
            for i, layer in enumerate(model.fc_layers):
                mag_mask_score = mag_mask_scores[i]
                layer.fc.local_threshold = mag_mask_score[0] / sum_mag_mask_scores[0] * t if sum_mag_mask_scores[0] != 0 else 0
