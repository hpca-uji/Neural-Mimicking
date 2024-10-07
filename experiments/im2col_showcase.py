import torch
import torch.nn as nn

'''
https://github.com/jdg105/linearly-replaceable-filter-pruning/blob/master/resnet.py
https://github.com/lebedov/scikit-cuda


'''

# Im2Col -> Cov2D(Img) = Fold(FC(Unfold(Img)))

kernel_size = (3,3)

unfold = nn.Unfold(kernel_size=kernel_size)
input = torch.randn(2, 5, 3, 4)
output = unfold(input)
# each patch contains 30 values (2x3=6 vectors, each of 5 channels)
# 4 blocks (2x3 kernels) in total in the 3x4 input
#print(output.size())

# Convolution is equivalent with Unfold + Matrix Multiplication + Fold (or view to output shape)
def weights_unfold(w):
    return w.view(w.size(0), -1).t()
def weights_fold(w, kernel=(3,3)):
    return w.t().view(w.size(-1), *kernel)

inp = torch.randn(5, 3, 27, 27)
w = torch.randn(2, 3, kernel_size[0], kernel_size[1])

if True: # Test weight unfold-fold
    w_unf = weights_unfold(w)
    w_fold = weights_fold(w_unf, kernel=(3,kernel_size[0], kernel_size[1]))
    print(f"FC weights shape: {w_unf.shape}; Conv2D weights shape: {w_fold.shape};\nCorrect weight conversion? {((w - w_fold).sum() < 1e-9)}")

inp_unf = torch.nn.functional.unfold(inp, kernel_size)
out_unf = inp_unf.transpose(1, 2).matmul(weights_unfold(w)).transpose(1, 2)

padding = 0
stride = 1
out_height = (inp.shape[2] + 2 * padding - kernel_size[0]) // stride + 1
out_width = (inp.shape[3] + 2 * padding - kernel_size[1]) // stride + 1
out = torch.nn.functional.fold(out_unf, (out_height, out_width), (1, 1))
# or equivalently (and avoiding a copy),
# out = out_unf.view(1, 2, 7, 8)
print((torch.nn.functional.conv2d(inp, w) - out).abs().max())