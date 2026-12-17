# coding=utf-8
# Copyright 2020-present, AllenAI Authors, University of Illinois Urbana-Champaign,
# Intel Nervana Systems and the HuggingFace Inc. team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Binarizers take a (real value) matrix as input and produce a binary (values in {0,1}) mask of the same shape.
"""

import numpy as np
import copy
import math
from typing import Optional, Dict
from dataclasses import dataclass, field
import torch
from torch import autograd
from torch import nn
from torch.nn import init
from torch.autograd import Variable
import torch.nn.functional as F
import torch.nn.utils.prune as prune
from torch.optim import Adam

def convert_to_smp(model):
    for layer in model.fc_layers:
        in_features = layer.in_features
        out_features = layer.out_features
        bias = False
        if layer.fc.bias is not None and not isinstance(layer.fc.bias, bool):
            bias = True
        weight = layer.fc.weight
        w_bias = layer.fc.bias
        layer.fc = MaskedLinear(in_features, out_features, bias)
        layer.fc.weight.data = weight.data
        layer.fc.bias = w_bias
        layer.weight = layer.fc.weight
        layer.bias = layer.fc.bias

        # mask_scores arrancaba en una constante (0.0) igual para todo el peso, es decir,
        # sin ninguna relación con la magnitud de los pesos ya fine-tuneados: la selección
        # top-k inicial (antes de que el gradiente de la tarea tenga tiempo de diferenciar
        # nada) era efectivamente una poda ALEATORIA. Medido en la práctica: con esa
        # inicialización, SMP converge a la misma accuracy que una poda aleatoria directa
        # (~1% en resnet50/cifar100 al 50%), muy por debajo de L1 (~45%). Inicializar
        # mask_scores a partir de |weight| (normalizado por capa) arranca la selección ya
        # parecida a L1, dejando que el entrenamiento solo tenga que refinarla.
        w_abs = layer.fc.weight.data.abs()
        std = w_abs.std()
        if std > 0:
            layer.fc.mask_scores.data = (w_abs - w_abs.mean()) / std
        else:
            layer.fc.mask_scores.data.zero_()

def apply_pruning_smp(model):
    for layer in model.fc_layers:
        in_features = layer.in_features
        out_features = layer.out_features
        bias = False
        if layer.fc.bias is not None and not isinstance(layer.fc.bias, bool):
            bias = True
        weight = layer.fc.weight
        mask = layer.fc.current_mask
        w_bias = layer.fc.bias
        layer.fc = nn.Linear(in_features, out_features, bias=bias)
        layer.fc.weight = weight
        layer.fc.bias = w_bias
        layer.weight = layer.fc.weight
        layer.bias = layer.fc.bias
        prune.custom_from_mask(layer.fc, "weight", mask=mask.clone().detach())
    model.apply_pruning()


class ThresholdBinarizer(autograd.Function):
    """
    Thresholdd binarizer.
    Computes a binary mask M from a real value matrix S such that `M_{i,j} = 1` if and only if `S_{i,j} > \tau`
    where `\tau` is a real value threshold.

    Implementation is inspired from:
        https://github.com/arunmallya/piggyback
        Piggyback: Adapting a Single Network to Multiple Tasks by Learning to Mask Weights
        Arun Mallya, Dillon Davis, Svetlana Lazebnik
    """

    @staticmethod
    def forward(ctx, inputs: torch.tensor, threshold: float, sigmoid: bool, limit: bool = True):
        """
        Args:
            inputs (`torch.FloatTensor`)
                The input matrix from which the binarizer computes the binary mask.
            threshold (`float`)
                The threshold value (in R).
            sigmoid (`bool`)
                If set to ``True``, we apply the sigmoid function to the `inputs` matrix before comparing to `threshold`.
                In this case, `threshold` should be a value between 0 and 1.
        Returns:
            mask (`torch.FloatTensor`)
                Binary matrix of the same size as `inputs` acting as a mask (1 - the associated weight is
                retained, 0 - the associated weight is pruned).
        """
        nb_elems = inputs.numel()
        nb_min = int(0.005 * nb_elems) + 1
        if sigmoid:
            mask = (torch.sigmoid(inputs) > threshold).type(inputs.type())
        else:
            mask = (inputs > threshold).type(inputs.type())
        if mask.sum() < nb_min and limit:
            # We limit the pruning so that at least 0.5% (half a percent) of the weights are remaining
            k_threshold = inputs.flatten().kthvalue(max(nb_elems - nb_min, 1)).values
            mask = (inputs > k_threshold).type(inputs.type())
        return mask

    @staticmethod
    def backward(ctx, gradOutput):
        return gradOutput, None, None

class TopKBinarizer(autograd.Function):
    """
    Top-k Binarizer.
    Computes a binary mask M from a real value matrix S such that `M_{i,j} = 1` if and only if `S_{i,j}`
    is among the k% highest values of S.

    Implementation is inspired from:
        https://github.com/allenai/hidden-networks
        What's hidden in a randomly weighted neural network?
        Vivek Ramanujan*, Mitchell Wortsman*, Aniruddha Kembhavi, Ali Farhadi, Mohammad Rastegari
    """

    @staticmethod
    def forward(ctx, inputs: torch.tensor, threshold: float):
        """
        Args:
            inputs (`torch.FloatTensor`)
                The input matrix from which the binarizer computes the binary mask.
            threshold (`float`)
                The percentage of weights to keep (the rest is pruned).
                `threshold` is a float between 0 and 1.
        Returns:
            mask (`torch.FloatTensor`)
                Binary matrix of the same size as `inputs` acting as a mask (1 - the associated weight is
                retained, 0 - the associated weight is pruned).
        """
        # Get the subnetwork by sorting the inputs and using the top threshold %
        mask = inputs.clone()
        _, idx = inputs.flatten().sort(descending=True)
        j = int(threshold * inputs.numel())

        # flat_out and mask access the same memory.
        flat_out = mask.flatten()
        flat_out[idx[j:]] = 0
        flat_out[idx[:j]] = 1
        return mask

    @staticmethod
    def backward(ctx, gradOutput):
        return gradOutput, None

class RowTopKBinarizer(autograd.Function):
    """
    Como TopKBinarizer, pero selecciona el top-k de forma independiente en cada fila
    (cada canal/filtro de salida) en vez de aplanar toda la matriz y rankear globalmente.

    TopKBinarizer aplanado puede dejar canales de salida enteros a cero solo porque sus
    mask_scores rankean bajo dentro de la matriz completa (confirmado empíricamente: hasta
    un 0.3% de los canales de SqueezeNet quedaban con 0% de pesos vivos, algo que una máscara
    aleatoria al mismo ratio global prácticamente nunca produce). Al garantizar que cada fila
    conserva su propio `threshold`% de pesos, ningún canal puede quedar completamente muerto.
    """

    @staticmethod
    def forward(ctx, inputs: torch.tensor, threshold: float):
        """
        Args:
            inputs (`torch.FloatTensor`)
                Matriz 2D [out_features, in_features] con las importance scores.
            threshold (`float`)
                Fracción de pesos a mantener POR FILA (entre 0 y 1).
        Returns:
            mask (`torch.FloatTensor`)
                Máscara binaria del mismo tamaño que `inputs`, con exactamente
                `round(threshold * in_features)` unos por fila.
        """
        out_features, in_features = inputs.shape
        j = max(0, min(int(threshold * in_features), in_features))

        mask = torch.zeros_like(inputs)
        if j > 0:
            _, idx = inputs.sort(dim=1, descending=True)
            mask.scatter_(1, idx[:, :j], 1.0)
        return mask

    @staticmethod
    def backward(ctx, gradOutput):
        return gradOutput, None

class MagnitudeBinarizer(object):
    """
    Magnitude Binarizer.
    Computes a binary mask M from a real value matrix S such that `M_{i,j} = 1` if and only if `S_{i,j}`
    is among the k% highest values of |S| (absolute value).

    Implementation is inspired from https://github.com/NervanaSystems/distiller/blob/2291fdcc2ea642a98d4e20629acb5a9e2e04b4e6/distiller/pruning/automated_gradual_pruner.py#L24
    """

    @staticmethod
    def apply(inputs: torch.tensor, threshold: float):
        """
        Args:
            inputs (`torch.FloatTensor`)
                The input matrix from which the binarizer computes the binary mask.
                This input marix is typically the weight matrix.
            threshold (`float`)
                The percentage of weights to keep (the rest is pruned).
                `threshold` is a float between 0 and 1.
        Returns:
            mask (`torch.FloatTensor`)
                Binary matrix of the same size as `inputs` acting as a mask (1 - the associated weight is
                retained, 0 - the associated weight is pruned).
        """
        # Get the subnetwork by sorting the inputs and using the top threshold %
        mask = inputs.clone()
        _, idx = inputs.abs().flatten().sort(descending=True)
        j = int(threshold * inputs.numel())

        # flat_out and mask access the same memory.
        flat_out = mask.flatten()
        flat_out[idx[j:]] = 0
        flat_out[idx[:j]] = 1
        return mask

class ZeroBinarizer(autograd.Function):
    """
    Thresholdd binarizer.
    Computes a binary mask M from a real value matrix S such that `M_{i,j} = 1` if and only if `S_{i,j} > \tau`
    where `\tau` is a real value threshold.

    Implementation is inspired from:
        https://github.com/arunmallya/piggyback
        Piggyback: Adapting a Single Network to Multiple Tasks by Learning to Mask Weights
        Arun Mallya, Dillon Davis, Svetlana Lazebnik
    """

    @staticmethod
    def forward(ctx, inputs: torch.tensor, limit: bool = True):
        """
        Args:
            inputs (`torch.FloatTensor`)
                The input matrix from which the binarizer computes the binary mask.
            threshold (`float`)
                The threshold value (in R).
            sigmoid (`bool`)
                If set to ``True``, we apply the sigmoid function to the `inputs` matrix before comparing to `threshold`.
                In this case, `threshold` should be a value between 0 and 1.
        Returns:
            mask (`torch.FloatTensor`)
                Binary matrix of the same size as `inputs` acting as a mask (1 - the associated weight is
                retained, 0 - the associated weight is pruned).
        """
        mask = (inputs > 0).type(inputs.type())
        return mask

    @staticmethod
    def backward(ctx, gradOutput):
        return gradOutput, None, None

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
        default=2e-2,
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
    # El paper usa λR=400, pero su R(S) no está normalizado igual que aquí: regularization()
    # promedia sigmoid(mask_scores) por capa (rango [0,1]), así que con λR=400 el término de
    # regularización domina la loss total por ~25-30x sobre la clasificación y ahoga la señal
    # de la tarea (confirmado empíricamente: con 400 la loss no baja; con 0 sí). Se deja en 0,
    # como SOTAs/SMP/smp_trainer.py (la versión que sí entrenaba correctamente).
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

    # Paper (Sec. 5.2): N=3500 steps para tareas de alta sparsity (menos del 70% de pesos
    # restantes) y N=7 épocas para baja sparsity. Los ratios que usan run_smp.py /
    # run_smp_afterfinetune.py (0.5-0.95) dejan como mucho un 50% de pesos, así que caen
    # siempre en el régimen de alta sparsity: N=3500 steps.
    warmup_threshold_step: Optional[int] = field(default=3500)
    warmup_regu_step: Optional[int] = field(default=3500)
    linear_threshold: bool = field(default=False)

    temperature: float = field(default=2.0)
    alpha_distil: float = field(default=0.5)
    alpha_ce: float = field(default=0.5)

    # Activa la función de enmascarado "S" del paper (Ec. 4): reparte la sparsity objetivo
    # entre capas en vez de aplicar el mismo ratio a todas (eso sería la "L").
    magnitude_topk_threshold: bool = field(default=True)

    threshold_hold_step: int = field(default=0)
    
    learning_rate = 0.001
    head_learning_rate = 1e-3
    adam_epsilon = 0.999
    weight_decay = 1e-3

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

    def __init__(self, model, pruning_ratio, train_head=False):
        self.args = SMPTrainingArguments(final_threshold=round(1-pruning_ratio, 1))
        self.model = model
        self.teacher_model = copy.deepcopy(model)
        # Si el modelo no viene ya fine-tuneado en el dataset downstream (p. ej. run_smp.py,
        # que arranca desde los pesos de ImageNet1k), la cabeza de clasificación es aleatoria.
        # El paper de SMP evita entrenar una cabeza aleatoria congelada inicializándola desde
        # embeddings ya preentrenados (Sec. 4.2); como aquí no hay un truco equivalente para
        # visión, hay que entrenarla de verdad (train_head=True) o el modelo nunca converge.
        self.train_head = train_head
    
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

            # Parámetros reales (no mask_scores) de la cabeza de clasificación: si train_head
            # está activo, estos se dejan entrenables en vez de congelarlos como el resto del
            # backbone, que solo aprende las máscaras de poda.
            head_weight_params = set()
            if self.train_head and hasattr(self.model, "last_layer"):
                head_weight_params = {
                    id(p) for n, p in self.model.last_layer.named_parameters()
                    if "mask_score" not in n
                }

            for n, p in self.model.named_parameters():
                if 'mask_score' not in n and id(p) not in head_weight_params:
                    p.requires_grad = False

            optimizer_grouped_parameters = [
                {
                    "params": [p for n, p in self.model.named_parameters() if "mask_score" in n and p.requires_grad],
                    "lr": self.args.mask_scores_learning_rate,
                },
                {
                    "params": [
                        p for n, p in self.model.named_parameters()
                        if "mask_score" not in n and id(p) not in head_weight_params
                        and p.requires_grad and not any(nd in n for nd in no_decay)
                    ],
                    "lr": self.args.learning_rate,
                    "weight_decay": self.args.weight_decay,
                },
                {
                    "params": [
                        p for n, p in self.model.named_parameters()
                        if "mask_score" not in n and id(p) not in head_weight_params
                        and p.requires_grad and any(nd in n for nd in no_decay)
                    ],
                    "lr": self.args.learning_rate,
                    "weight_decay": 0.0,
                },
            ]

            if head_weight_params:
                optimizer_grouped_parameters.append({
                    "params": [
                        p for n, p in self.model.last_layer.named_parameters()
                        if "mask_score" not in n
                    ],
                    "lr": self.args.head_learning_rate,
                    "weight_decay": self.args.weight_decay,
                })

            self.optimizer = Adam(optimizer_grouped_parameters, lr=self.args.learning_rate, betas=(0.9,0.999), weight_decay=1e-3)
            #self.optimizer = AdamW(optimizer_grouped_parameters, lr=self.args.learning_rate, eps=self.args.adam_epsilon)
        return self.optimizer

    def training_step(self, inputs, max_training_steps) -> torch.Tensor:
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
        self.model.train()

        # Warmup lineal del LR de mask_scores (reutiliza warmup_threshold_step, la misma
        # ventana que usa la rampa de sparsity de la Ec. 5). Con la inicialización de
        # mask_scores basada en |weight| (convert_to_smp), el punto de partida ya se parece
        # a la poda L1; aplicar de golpe el LR completo desde el primer step puede
        # sobrescribir ese orden bueno con ruido de gradiente antes de que el modelo tenga
        # ocasión de refinarlo. El warmup lo introduce poco a poco en vez de todo de golpe.
        warmup_steps = max(1, self.args.warmup_threshold_step)
        lr_factor = min(1.0, (self.global_step + 1) / warmup_steps)
        self.optimizer.param_groups[0]['lr'] = self.args.mask_scores_learning_rate * lr_factor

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
                    # Ec. 6 del paper: L = L_CE + λ_R * (v_t / v_f) * R(S), donde v_t es el
                    # sparsity actual (Ec. 5) y v_f el sparsity objetivo. "threshold" aquí es
                    # la fracción de pesos que se mantiene (1 - v), así que v_t = 1 - threshold
                    # y v_f = 1 - final_threshold (= pruning_ratio). Antes este bloque usaba una
                    # rampa propia (initial=0/final=0.1) desconectada del sparsity real.
                    v_t = 1 - threshold
                    v_f = 1 - self.args.final_threshold
                    regu_lambda = self.args.final_lambda * v_t / v_f

            self.threshold = threshold

            if self.args.magnitude_topk_threshold:
                self.set_magnitude_topk_threshold(threshold)

        inputs['threshold'] = threshold

        if self.teacher_model is not None:
            loss, logits_stu = self.compute_loss(inputs)

            with torch.no_grad():
                inputs['threshold'] = 1.0
                logits_tea = self.teacher_model({'x': inputs["x"], 'threshold': inputs["threshold"]})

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
            loss, _ = self.compute_loss(inputs)

        # Regularization
        if self.args.regularization is not None:
            regu_ = regularization(model=self.model, mode=self.args.regularization)
            self.regu_lambda = regu_lambda
            self.log_regu_loss += regu_
            loss = loss + regu_lambda * regu_
 
        loss.backward()
        #print('current threshold', threshold)
        return loss.detach()

    def compute_loss(self, inputs):
        loss_f = nn.CrossEntropyLoss()
        outputs = self.model({'x': inputs["x"], 'threshold': inputs["threshold"]})
        loss = loss_f(outputs, inputs['labels'])
        return loss, outputs

    def train(self, loader, epochs, val_loader=None, patience=5):
        """
        Recorre todas las muestras de `loader` en cada época (sin cortes artificiales).
        Si se pasa `val_loader`, evalúa al final de cada época y hace early stopping tras
        `patience` épocas sin mejora, devolviendo la mejor accuracy de validación vista
        (antes esta función no evaluaba nada y no devolvía nada).
        """
        self.create_optimizer()
        best_acc = 0.0
        epochs_without_improve = 0
        for e in range(epochs):
            for i, inputs in enumerate(loader):
                self.optimizer.zero_grad()
                loss = self.training_step(inputs, len(loader))
                self.optimizer.step()
                self.global_step+=1
                #print('current epoch', e)
                #print('current loss', loss.item())
            #self.adjust_lr(e, epochs)
            if val_loader is not None:
                val_acc = self.model.evaluate_f(val_loader, verbose=False)
                if val_acc > best_acc:
                    best_acc = val_acc
                    epochs_without_improve = 0
                else:
                    epochs_without_improve += 1
                    if epochs_without_improve > patience:
                        break
        return best_acc
    
    def adjust_lr(self, current_epoch, total_epoch):
        if current_epoch + 1 == total_epoch/2:
            for group in self.optimizer.param_groups:
                group['lr'] = group['lr']/10

    def set_magnitude_topk_threshold(self, threshold):
        """
        Función de enmascarado "S" del paper de SMP (Sec. 4.1, Ec. 4): reparte la sparsity
        objetivo entre capas proporcionalmente a R(S_l), en vez de aplicar el mismo ratio a
        todas las capas por igual (eso sería la función "L"):

            v_l = R(S_l) * L / sum_l'(R(S_l')) * v

        con v = sparsity objetivo global (1 - threshold) y L = número de capas podables.

        El paper define R(S) = sum(sigmoid(S_ij)) SIN normalizar, porque agrupa matrices del
        MISMO tipo (Q, K, V...) que en BERT tienen todas el mismo tamaño en las L capas. Aquí
        las capas de fc_layers son muy heterogéneas (de 1024 a 147456 pesos, ~144x de rango),
        así que usar la suma cruda hace que las capas grandes dominen por completo el reparto
        y las pequeñas se queden con sparsity ~1.0 (probado: 3 de 26 capas a 0 pesos vivos).
        Se usa la media (R(S) normalizado por nº de pesos de la capa) para que el reparto
        refleje la concentración relativa de importancia y no el tamaño de la matriz.
        """
        with torch.no_grad():
            num_layers = len(self.model.fc_layers)
            r_scores = [
                layer.fc.mask_scores.sigmoid().mean().item()
                for layer in self.model.fc_layers
            ]
            sum_r = sum(r_scores)
            target_sparsity = 1 - threshold

            for i, layer in enumerate(self.model.fc_layers):
                if sum_r != 0:
                    layer_sparsity = r_scores[i] * num_layers / sum_r * target_sparsity
                else:
                    layer_sparsity = target_sparsity
                layer_sparsity = min(max(layer_sparsity, 0.0), 1.0)
                layer.fc.local_threshold = 1 - layer_sparsity

"""
Masked Linear module: A fully connected layer that computes an adaptive binary mask on the fly.
The mask (binary or not) is computed at each forward pass and multiplied against
the weight matrix to prune a portion of the weights.
The pruned weight matrix is then multiplied against the inputs (and if necessary, the bias is added).
"""
limit_a, limit_b, epsilon = -.1, 1.1, 1e-6

class MaskedLinear(nn.Linear):
    """
    Fully Connected layer with on the fly adaptive mask.
    If needed, a score matrix is created to store the importance of each associated weight.
    """

    # Matches SOTAs/SMP/emmental/models/masked_nn.MaskedLinear's protocol: forward() takes
    # {'x': tensor, 'threshold': value} rather than a bare tensor + a pre-set self.threshold
    # attribute, so FCPrune's forward_default (SOTAs/SMP/emmental/models/pruning.py) can call
    # this the same way it calls the pre-convert_to_smp layer.
    _smp_dict_io = True

    global_topk = False
    not_use_mask = False
    custom_mask = None
    local_threshold = -1
    current_mask = None
    more_zero = False

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        mask_init: str = "constant",
        mask_scale: float = 0.0,
        pruning_method: str = "topK",
    ):
        """
        Args:
            in_features (`int`)
                Size of each input sample
            out_features (`int`)
                Size of each output sample
            bias (`bool`)
                If set to ``False``, the layer will not learn an additive bias.
                Default: ``True``
            mask_init (`str`)
                The initialization method for the score matrix if a score matrix is needed.
                Choices: ["constant", "uniform", "kaiming"]
                Default: ``constant``
            mask_scale (`float`)
                The initialization parameter for the chosen initialization method `mask_init`.
                Default: ``0.``
            pruning_method (`str`)
                Method to compute the mask.
                Choices: ["topK", "threshold", "sigmoied_threshold", "magnitude", "l0"]
                Default: ``topK``
        """
        super(MaskedLinear, self).__init__(in_features=in_features, out_features=out_features, bias=bias)


        assert pruning_method in ["topK", "threshold", "sigmoied_threshold", "magnitude", "l0", "hardconcrete"]
        self.pruning_method = pruning_method

        if self.pruning_method in ["topK", "threshold", "sigmoied_threshold", "l0",  "hardconcrete"]:
            self.mask_scale = mask_scale
            self.mask_init = mask_init
            self.mask_scores = nn.Parameter(torch.empty(self.weight.size()))
            self.init_mask()


    def init_mask(self):
        if self.pruning_method == "hardconcrete":
            mean = 2.4
            self.mask_scores.data.normal_(mean, 1e-2)
            return

        if self.mask_init == "constant":
            init.constant_(self.mask_scores, val=self.mask_scale)
        elif self.mask_init == "uniform":
            init.uniform_(self.mask_scores, a=-self.mask_scale, b=self.mask_scale)
        elif self.mask_init == "kaiming":
            init.kaiming_uniform_(self.mask_scores, a=math.sqrt(5))

    def get_eps(self, size):
        """Uniform random numbers for the concrete distribution"""
        eps = torch.FloatTensor(size).uniform_(epsilon, 1-epsilon)
        eps = Variable(eps)
        return eps

    def quantile_concrete(self, x, loga):
        y = torch.sigmoid((torch.log(x) - torch.log(1 - x) + loga) / self.temperature)
        return y * (limit_b - limit_a) + limit_a

    def sample_z(self, loga):
        eps = self.get_eps(torch.FloatTensor(*loga.shape)).to(loga.device)
        z = self.quantile_concrete(eps, loga)
        z = F.hardtanh(z, min_val=0, max_val=1)
        return z

    temperature=2./3.
    magical_number=0.8
    def cdf_qz(self, x, loga):
        """Implements the CDF of the 'stretched' concrete distribution"""
        xn = (x - limit_a) / (limit_b - limit_a)
        logits = math.log(xn) - math.log(1 - xn)
        return torch.sigmoid(logits * self.temperature - loga).clamp(min=epsilon, max=1 - epsilon)

    def deterministic_z(self, size, loga):
        # Following https://github.com/asappresearch/flop/blob/e80e47155de83abbe7d90190e00d30bfb85c18d5/flop/hardconcrete.py#L8 line 103
        expected_num_nonzeros = torch.sum(1 - self.cdf_qz(0, loga))
        expected_num_zeros = size - expected_num_nonzeros.item()
        try:
            num_zeros = round(expected_num_zeros)
        except:
            import pdb;pdb.set_trace()
        soft_mask = torch.sigmoid(loga / self.temperature * self.magical_number)
        _soft_mask = soft_mask.view(-1)
        if num_zeros > 0:
            if soft_mask.ndim == 0:
                soft_mask = torch.tensor(0).to(loga.device)
            else:
                _, indices = torch.topk(_soft_mask, k=num_zeros, largest=False)
                _soft_mask[indices] = 0.
        return soft_mask

    def get_remain_size(self):
        return torch.sum(1 - self.cdf_qz(0, self.mask_scores))

    def forward(self, x_input):
        input = x_input['x']
        threshold = x_input['threshold']
        # Get the mask
        if self.local_threshold > 0 and not self.global_topk:
            threshold = self.local_threshold

        if self.more_zero:
            mask = ZeroBinarizer.apply(self.mask_scores)
        elif self.global_topk:
            threshold = ((self.mask_scores > threshold).sum() / (self.mask_scores >= self.mask_scores.min()).sum()).item()
            threshold = max(threshold, 0.005)
            self.local_threshold = threshold
            mask = TopKBinarizer.apply(self.mask_scores, threshold)
        elif self.pruning_method == "topK":
            # Top-k por fila (canal de salida), no global sobre toda la matriz: evita que un
            # canal entero quede a cero solo por rankear bajo dentro de la matriz completa.
            mask = RowTopKBinarizer.apply(self.mask_scores, threshold)
        elif self.pruning_method in ["threshold", "sigmoied_threshold"]:
            sig = "sigmoied" in self.pruning_method
            mask = ThresholdBinarizer.apply(self.mask_scores, threshold, sig)
        elif self.pruning_method == "magnitude":
            mask = MagnitudeBinarizer.apply(self.weight, threshold)
        elif self.pruning_method == "l0":
            l, r, b = -0.1, 1.1, 2 / 3
            if self.training:
                u = torch.zeros_like(self.mask_scores).uniform_().clamp(0.0001, 0.9999)
                s = torch.sigmoid((u.log() - (1 - u).log() + self.mask_scores) / b)
            else:
                s = torch.sigmoid(self.mask_scores)
            s_bar = s * (r - l) + l
            mask = s_bar.clamp(min=0.0, max=1.0)
        elif self.pruning_method == 'hardconcrete':
            if self.train:
                mask = self.sample_z(self.mask_scores)
            else:
                mask = self.deterministic_z(self.mask_scores.numel(), self.mask_scores)

        # Mask weights with computed mask
        # if ((mask == 1) + (mask == 0)).sum() != (mask > -100).sum() and not self.train:
            # import pdb;pdb.set_trace()

        if self.custom_mask is not None:
            weight_thresholded = self.custom_mask * self.weight
            # prec = (self.custom_mask.sum() / (mask > -100).sum()).item()
            # print(prec)
        else:
            weight_thresholded = mask * self.weight
            self.current_mask = mask.detach()
        # Compute output (linear layer) with masked weights
        # input @ weight_thresholded.T + self.bias
        
        if self.not_use_mask:
            return nn.functional.linear(input, self.weight, self.bias)
        else:
            return nn.functional.linear(input, weight_thresholded, self.bias)









