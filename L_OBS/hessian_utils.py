import torch
import torch.nn as nn
import torch.backends.cudnn as cudnn
from torch.autograd import Variable

from datetime import datetime

import tensorflow as tf
import os
import numpy as np
# os.environ["CUDA_VISIBLE_DEVICES"] = "1"

# Construct hessian computing graph for fc layer
def create_fc_hessian(input):
    """ 
    This function create the TensorFlow graph for computing hessian matrix for fully-connected layer.
    Compared with create_res_hessian_computing_tf_graph, it does not need to extract patches.
    """ 

    input_holder = input
    a = tf.expand_dims(input_holder, axis=-1)
    # Appending extra one for bias term
    vect_w_b = tf.concat([a, tf.ones([tf.shape(a)[0], 1, 1])], axis=1)
    outprod = tf.matmul(vect_w_b, vect_w_b, transpose_b=True)
    # print 'outprod shape: %s' %outprod.get_shape()
    get_hessian = tf.reduce_mean(outprod, axis=0)
    #print('Hessian shape: %s' % get_hessian.get_shape())
    return get_hessian


# Construct hessian computing graph
def compute_conv_hessian(input, layer_kernel, layer_stride):
    """ 
    This function create the TensorFlow graph for computing hessian matrix for fully-connected layer.
    Compared with create_res_hessian_computing_tf_graph, it append extract one for bias term.
    """ 
    input_holder = input #tf.zeros(shape=input_shape, dtype=tf.float32)
    patches = tf.image.extract_patches(images = input_holder,
                                       sizes = [1,layer_kernel, layer_kernel,1],
                                       strides = [1, layer_stride, layer_stride, 1],
                                       rates = [1, 1, 1, 1],
                                       padding = 'SAME')
    #print('Patches shape: %s' %patches.get_shape())
    vect_w_b = tf.concat([patches, tf.ones([tf.shape(patches)[0], \
                tf.shape(patches)[1], tf.shape(patches)[2], 1])], axis=3)
    a = tf.expand_dims(vect_w_b, axis=-1)
    b = tf.expand_dims(vect_w_b, axis=3)
    outprod = tf.multiply(a, b)
    # print 'outprod shape: %s' %outprod.get_shape()
    get_hessian = tf.reduce_mean(outprod, axis=[0, 1, 2])
    #print('Hessian shape: %s' % get_hessian.get_shape())
    return get_hessian

def generate_hessian(net, trainloader, layer_name, layer_type, \
    n_batch_used = 100, batch_size = 2, stride_factor = 3 ,use_cuda = True):
    """ 
    This function generate hessian matrix for a given layer. Basically, what it does is:
    Step 1: Extract layer input using PyTorch interface
    Step 2: For convolution, res layer, extract patches using TensorFlow function 
    Step 3: Calculate hessian
    Args:
        net: PyTorch model
        trainloader: PyTorch dataloader
        layer_name:
        layer_type: 'C' for Convolution (with bias), 'R' for res layer (without bias),
                    'F' for Fully-Connected (with bias). I am sure you will know why the bias term
                    is emphasized here as you are clever.
        n_batch_used: number of batches used to generate hessian.
        batch_size: Batch size. Because hessian calculation graph is quite huge. A small (like 2) number
                    of batch size if recommended here.
        stride_factor: Due to the same reason mentioned above, bigger stride results in fewer extracted
                    image patches (think about how convolution works).  stride_factor is multiplied by 
                    actual stride in latter use. Therefore when stride_factor == 1, it extract patches in
                    original way. However, it may results in some GPU/CPU memory troubles. If you meet such,
                    you can increase the stride factor here.
        use_cuda: whether you can use cuda or not.
    Output:
        Hessian matrix
    """ 

    freq_moniter = (n_batch_used * batch_size) / 50 # Total 50 times of printing information

    #config = tf.compat.v1.ConfigProto
    #config.gpu_options.allow_growth=True
    gpus = tf.config.experimental.list_physical_devices('GPU')
    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError as e:
            print(e)

    #sess = tf.Session(config=config)
    
    net.eval()
    for batch_idx, (inputs, _) in enumerate(trainloader):
        
        if use_cuda:
            inputs = inputs.cuda()
        
        net(Variable(inputs, volatile=True))

        layer_input = net.module.layer_input[layer_name]
        # Initialization finish, begin to calculate
        if layer_type == 'C':
            this_layer_input = layer_input.permute(0, 2, 3, 1).cpu().numpy()
        elif layer_type == 'F':
            this_layer_input = layer_input.cpu().numpy()

        # linear layer
        if layer_type == 'F':
            #layer_input_np = layer_input.cpu().numpy()
            generate_hessian = \
                create_fc_hessian(this_layer_input)
            # check whether dimension is right
            hessian_shape = int(generate_hessian.get_shape()[0])
            #print('Hessian shape: %d' % hessian_shape)
            weight_shape = net.state_dict()[layer_name].size()
            #print('Weights shape: %d' % weight_shape[1])
            assert(hessian_shape == weight_shape[1] + 1) # +1 because of bias
        elif layer_type == 'C':
            #layer_input_np = layer_input.permute(0, 2, 3, 1).cpu().numpy()
            generate_hessian = \
                compute_conv_hessian(this_layer_input,
                                    net.module.layer_kernel[layer_name],
                                    net.module.layer_stride[layer_name] * stride_factor)
            # check whether dimension is right
            hessian_shape = int(generate_hessian.get_shape()[0])
            #print('Hessian shape: %d' %hessian_shape)
            weight_shape = net.state_dict()[layer_name].size()
            # print ('Kernel shape: %s' %weight_shape)
            # print weight_shape
            kernel_unfold_shape = int(weight_shape[1]) * int(weight_shape[2]) * int(weight_shape[3])
            #print('Kernel unfold shape: %d' %kernel_unfold_shape)
            assert(hessian_shape == kernel_unfold_shape + 1)

    
        if batch_idx == 0:
            layer_hessian = generate_hessian
        else:
            layer_hessian += generate_hessian

        if batch_idx % freq_moniter == 0:
            print('[%s] Now finish image No. %d / %d' \
                %(datetime.now(), batch_idx * batch_size, n_batch_used * batch_size))
    
        if batch_idx == n_batch_used:
            break

    # net.train()

    return (1.0 / n_batch_used) * layer_hessian
