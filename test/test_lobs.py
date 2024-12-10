import numpy as np
import tensorflow as tf
import torch

np.random.seed(0)

def hessian(a):
    a = tf.expand_dims(a, axis=-1)
    a = tf.matmul(a, a, transpose_b=True)
    # print 'outprod shape: %s' %outprod.get_shape()
    a = tf.reduce_mean(a, axis=0)
    return a

def hes(a):
    b = np.mean(a, axis=0, keepdims=True)
    hessian = np.matmul(b, a.T)[0]
    return hessian

def hes_torch(a):
    a = torch.tensor(a)
    a = a[:,:,None]
    a = torch.matmul(a, torch.transpose(a, 1, 2))
    a = torch.mean(a, axis=0, keepdim=True)
    return a

    


a = np.random.rand(3,4)

h1 = hessian(a)
h2 = hes_torch(a)
print(h1)
print(h2)

print(np.allclose(h1, h2))



