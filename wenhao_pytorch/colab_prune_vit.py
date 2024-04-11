import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms, datasets
import pytorch_lightning as pl
import argparse
import os
import random
import copy
import scipy.linalg
import numpy as np
from utils import get_model, get_dataset
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--api-key", help="API Key for Comet.ml")
    parser.add_argument("--dataset", default="c10", type=str, help="[c10, c100, svhn]")
    parser.add_argument("--num-classes", default=10, type=int)
    parser.add_argument("--model-name", default="vit", help="[vit]", type=str)
    parser.add_argument("--patch", default=8, type=int)
    parser.add_argument("--batch-size", default=128, type=int)
    parser.add_argument("--eval-batch-size", default=128, type=int)
    parser.add_argument("--lr", default=1e-3, type=float)
    parser.add_argument("--min-lr", default=1e-5, type=float)
    parser.add_argument("--beta1", default=0.9, type=float)
    parser.add_argument("--beta2", default=0.999, type=float)
    parser.add_argument("--off-benchmark", action="store_true")
    parser.add_argument("--max-epochs", default=200, type=int)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--weight-decay", default=5e-5, type=float)
    parser.add_argument("--warmup-epoch", default=5, type=int)
    parser.add_argument("--precision", default=16, type=int)
    parser.add_argument("--autoaugment", action="store_true")
    parser.add_argument("--criterion", default="ce")
    parser.add_argument("--label-smoothing", action="store_true")
    parser.add_argument("--smoothing", default=0.1, type=float)
    parser.add_argument("--rcpaste", action="store_true")
    parser.add_argument("--cutmix", action="store_true")
    parser.add_argument("--mixup", action="store_true")
    parser.add_argument("--dropout", default=0.0, type=float)
    parser.add_argument("--head", default=12, type=int)
    parser.add_argument("--num-layers", default=7, type=int)
    parser.add_argument("--hidden", default=384, type=int)
    parser.add_argument("--mlp-hidden", default=384, type=int)
    parser.add_argument("--off-cls-token", action="store_true")
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--project-name", default="VisionTransformer")
    args = parser.parse_args()


    def set_seed(seed):
        random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        np.random.seed(seed)
        os.environ['PYTHONHASHSEED'] = str(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        print("Seeded everything")


    set_seed(0)
    args = parser.parse_args()

    train_ds, test_ds = get_dataset(args)
    test_dl = torch.utils.data.DataLoader(test_ds, batch_size=args.eval_batch_size, num_workers=4, pin_memory=True)

    args.is_cls_token = True if not args.off_cls_token else False

    class Net(pl.LightningModule):
        def __init__(self, hparams):
            super(Net, self).__init__()
            self.model = get_model(hparams)
        def forward(self, x):
            return self.model(x)

    def validate(val_loader, model):
        global args

        model.eval()

        total = 0
        correct = 0

        with torch.no_grad():
            for i, (input, target) in enumerate(val_loader):
                #input = input.cuda(non_blocking=True)
                #target = target.cuda(non_blocking=True)
                z = model(input)
                _, predicted = torch.max(z.data, 1)
                total += input.size(0)
                correct += (predicted == target).sum().item()

        if print: print('Acc : {:2.2f}%'.format(correct / total * 100))

        return correct / total * 100

    def prune_model(model, samples, prune_amount=0.1):
        def prune(w, prune_amount):
            q = np.quantile(w, prune_amount, overwrite_input=False)
            mask = w >= q
            return mask

        def solve(a, b):
            sol = scipy.linalg.lstsq(a, b, cond=0.01, overwrite_a=True, overwrite_b=True)
            return sol[0]

        def colab(w, mask, samples):
            #print(samples.shape)
            #print(w.shape)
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
            return w
            
        def prune_weights(w, x_input, prune_amount):
            x = x_input
            x_avg = np.expand_dims(np.average(np.abs(x), axis=0), axis=1)
            w_contribution = np.abs(x_avg * w)
            #w_contribution = np.concatenate((w_contribution, np.expand_dims(b, axis=0)), axis=0)
            mask = prune(w_contribution, prune_amount)
            w = colab(w, mask, x)
            w = w * mask
            #print(w.shape)
            return w
        
        def prune_conv(weights, x_input, prune_amount):
            def im2col(x, co, ci, h, w, kh, kw, 
                       vpadding, hpadding,
                       vstride, hstride,
                       vdilation, hdilation):
                hh = (h + 2 * vpadding - vdilation * (kh - 1) - 1) // vstride + 1
                ww = (w + 2 * hpadding - hdilation * (kw - 1) - 1) // hstride + 1
                cols = np.zeros((ci * kh * kw, co * hh * ww))
                for cci in range(ci):
                    for ii in range(kh):
                        for jj in range(kw):
                            row = cci * kh * kw + ii * kw + jj
                            for cco in range(co):
                                for xx in range(hh):
                                    x_x = vstride * xx + vdilation * ii - vpadding
                                    if 0 <= x_x < h:
                                        for yy in range(ww):
                                            x_y = hstride * yy + hdilation * jj - hpadding
                                            if 0 <= x_y < w:
                                                col = cco * hh * ww + xx * ww + yy
                                                cols[col, row] = x[cco, cci, x_x, x_y]
                return cols

            def kernel2w(kernel):
                return kernel.reshape(kernel.shape[0], -1)

            def w2kernel(weights, shape):
                return weights.reshape(shape)
                
            vpadding, hpadding, vdilation, hdilation, vstride, hstride = 1, 1, 1, 1, 1, 1
            shape = weights.shape
            co, ci, kh, kw = shape
            b, ci, h, w = x_input.shape
            w_reshape = kernel2w(weights)
            x_reshape = im2col(x_input, co, ci, h, w, kh, kw, vpadding, hpadding, vstride, hstride, vdilation, hdilation)

            w_reshape = prune_weights(w_reshape, x_reshape, prune_amount)
            weights = w2kernel(w_reshape, shape)
            return weights




        with torch.no_grad():
            for i, module in enumerate(model.enc):
                x_1 = module.la1(samples)
                x_2 = x_1.view(-1, x_1.size(-1))
                layer = module.msa
                if isinstance(layer.q, nn.Linear):
                    #print('pruning q')
                    w = layer.q.weight.data.cpu().numpy()
                    if len(w.shape) > 1:
                        layer.q.weight.data = torch.tensor(prune_weights(np.copy(w), copy.deepcopy(x_2.cpu().numpy()), prune_amount=prune_amount)) #.cuda()
                    
                if isinstance(layer.k, nn.Linear):
                    #print('pruning k')
                    w = layer.k.weight.data.cpu().numpy()
                    if len(w.shape) > 1:
                        layer.k.weight.data = torch.tensor(prune_weights(np.copy(w), copy.deepcopy(x_2.cpu().numpy()), prune_amount=prune_amount)) #.cuda()

                if isinstance(layer.v, nn.Linear):
                    #print('pruning v')
                    w = layer.v.weight.data.cpu().numpy()
                    if len(w.shape) > 1:
                        layer.v.weight.data = torch.tensor(prune_weights(np.copy(w), copy.deepcopy(x_2.cpu().numpy()), prune_amount=prune_amount)) #.cuda()

                # if isinstance(layer.o, nn.Linear):
                #     #print('pruning o')
                #     w = layer.o.weight.data.cpu().numpy()
                #     if len(w.shape) > 1:
                #         layer.o.weight.data = torch.tensor(prune_weights(np.copy(w), copy.deepcopy(x.cpu().numpy()), prune_amount=prune_amount)) #.cuda()
                
                x_1 = module.la1(samples)
                x_1 = module.msa(x_1) + samples
                x_1 = module.la2(x_1)

                mlp = module.mlp
                for layer in mlp: #.children():
                    if isinstance(layer, nn.Linear):
                        w = layer.weight.data.cpu().numpy()
                        if len(w.shape) > 1:
                            layer.weight.data = torch.tensor(prune_weights(np.copy(w), copy.deepcopy(x_1.cpu().numpy()), prune_amount=prune_amount)) #.cuda()
                    if isinstance(layer, nn.Dropout):
                        continue
                    x_1 = layer(x_1)

                samples = module(samples)

                #validate(test_dl, model)
        return model

    def prune_L1_weight(model, percentile):  
        def prune_L1(weights, percentile):
            abs = np.abs(weights)
            threshold = np.quantile(abs, percentile, overwrite_input=False)
            mask = abs >= threshold
            weights = weights * mask
            return weights

        with torch.no_grad():
            for i, module in enumerate(model.enc):
                layer = module.msa
                if isinstance(layer.q, nn.Linear):
                    #print('pruning q')
                    w = layer.q.weight.data.cpu().numpy()
                    if len(w.shape) > 1:
                        layer.q.weight.data = torch.tensor(prune_L1(np.copy(w), percentile)) #.cuda()
                    
                if isinstance(layer.k, nn.Linear):
                    #print('pruning k')
                    w = layer.k.weight.data.cpu().numpy()
                    if len(w.shape) > 1:
                        layer.k.weight.data = torch.tensor(prune_L1(np.copy(w), percentile)) #.cuda()

                if isinstance(layer.v, nn.Linear):
                    #print('pruning v')
                    w = layer.v.weight.data.cpu().numpy()
                    if len(w.shape) > 1:
                        layer.v.weight.data = torch.tensor(prune_L1(np.copy(w), percentile)) #.cuda()

                # mlp = module.mlp
                # for layer in mlp.children():
                #     if isinstance(layer, nn.Linear):
                #         w = layer.weight.data.cpu().numpy()
                #         if len(w.shape) > 1:
                #             layer.weight.data = torch.tensor(prune_L1(np.copy(w), percentile)) #.cuda()

        return model



    def plot(weights):
        weights = np.abs(weights.flatten())
        n, bins, patches = plt.hist(weights, bins=1000)
        plt.show()


    model = Net(args) #.cuda()
    #model.load_state_dict(torch.load('weights/vit_c10_aa_ls.pth'))
    model.load_state_dict(torch.load('weights/vit_c10_aa_ls_no_wd.pth'))

    #acc = validate(test_dl, model.model)

    if True:
        #print(len(train_ds))
        train_dl_temp = torch.utils.data.DataLoader(train_ds, batch_size=5000, shuffle=True, num_workers=4, pin_memory=True)
        with torch.no_grad():
            for i, (input, target) in enumerate(train_dl_temp):
                #input = input.cuda(non_blocking=True)
                #target = target.cuda(non_blocking=True)

                out = model.model._to_words(input)
                out = model.model.emb(out)
                if model.model.is_cls_token:
                    out = torch.cat([model.model.cls_token.repeat(out.size(0),1,1), out],dim=1)
                out = out + model.model.pos_emb
                break

        #print(out.shape)
        prune_model(model.model, out, prune_amount=0.85)

    if False:
        prune_L1_weight(model.model, 0.85)


    acc = validate(test_dl, model.model)
