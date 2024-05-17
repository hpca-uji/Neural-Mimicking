import re

import numpy as np
import tensorflow as tf

'''
for every layer, except the last one:
    input_mean: the mean across the batch dimension
    w: the weights matrix for that layer
    b: bias array for that layer
    w_next: weights matrix for next layer
    b_next: bias array for next layer

    i-index: number of outputs for the next layer
    j-index: number of neurons for this layer
    k-index: number of inputs for this layer
    m-index: number of samples used as input

    first you compute the average for each k input across all m samples:
    x_k = sum_m( x_mk ) / m

    then, you compute this formula for each j-neuron:
    s_j = sum_i(b_i + w_next_ji @ (b_j + sum_k(w_kj @ x_k)))

    then you remove the neurons with lowest s_j, until you remove enough parameters
    each j-neuron removed, you remove:
        1 column from w
        1 value from b
        1 row from w_next

'''

def get_dataset():
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()
    x_train = np.reshape(x_train,(-1,3072))
    x_test = np.reshape(x_test,(-1,3072))
    x_train = x_train.astype('float32')
    x_test = x_test.astype('float32')
    x_train /= 255
    x_test /= 255
    return (x_train, y_train), (x_test, y_test)

def make_model(shape=[10, 10, 10]):
    inputs = tf.keras.Input(shape=(3072,))
    x = inputs
    for neurons in shape:
        x = tf.keras.layers.Dense(neurons, activation="relu")(x)
    outputs = tf.keras.layers.Dense(10, activation="softmax")(x)
    model = tf.keras.models.Model(inputs=inputs, outputs=outputs)
    model.compile(loss="sparse_categorical_crossentropy", optimizer="sgd", metrics=["accuracy"])
    return model

def reduce_model(model): # Not yet implemented
    new_layers_weights = []
    new_layers_shapes = []
    next_layer_remove = None
    for layer in model.layers:
        if hasattr(layer, "weights") and len(layer.weights) > 0:
            w = np.copy(layer.weights[0])
            b = np.copy(layer.weights[1])
            new_w = []
            if next_layer_remove is not None:
                for i in range(w.shape[0]):
                    if not next_layer_remove[i]:
                        new_w += [w[i,:]]
                w = np.array(new_w)
            w_sum = np.sum(w, axis=0) == 0
            new_w = []
            new_b = []
            for j in range(w.shape[1]):
                if not w_sum[j]:
                    new_w += [w[:,j]]
                    new_b += [b[j]]
            new_w = np.array(new_w).T
            new_b = np.array(new_b)
            new_shape = new_b.shape[0]
            new_layers_shapes += [new_shape]
            new_layers_weights += [[new_w, new_b]]
            next_layer_remove = w_sum

    
    new_model = make_model(new_layers_shapes[:-1])
    i = 0
    for layer in new_model.layers:
        if hasattr(layer, "weights") and len(layer.weights) > 0:
            layer.set_weights(new_layers_weights[i])
            i += 1
    return new_model


def prune_model(model, x_input, amount=0.2):
    def prune_3layers_fast(model, x_input, layer, next_layer, prune_amount=0.2):
        w = np.copy(layer.weights[0])
        b = np.copy(layer.weights[1])
        w_next = np.copy(next_layer.weights[0])
        b_next = np.copy(next_layer.weights[1])

        v = layer(x_input)
        o = np.abs(next_layer(v))
        v = np.mean(np.abs(v), axis=0, keepdims=True)
        o = np.mean(o, axis=0, keepdims=True)
        s = np.zeros(w.shape[1])
        for j in range(w.shape[1]):
            s_j = 0
            for i in range(w_next.shape[1]):
                s_j += np.abs(w_next[j, i] * v[0,j]) * o[0,i]
            s[j] = s_j

        limit = np.quantile(s, q=prune_amount)
        
        for i in range(len(s)):
            if s[i] < limit:
                for j in range(w.shape[0]):
                    w[j,i] = 0
                b[i] = 0
                for j in range(w_next.shape[1]):
                    w_next[i,j] = 0
        layer.set_weights([w, b])
        next_layer.set_weights([w_next, b_next])

    def prune_3layers(model, x_input, layer, next_layer, prune_amount=0.2):
        w = np.copy(layer.weights[0])
        b = np.copy(layer.weights[1])
        w_next = np.copy(next_layer.weights[0])
        b_next = np.copy(next_layer.weights[1])

        v = layer(x_input)
        o = next_layer(v)
        v = np.abs(v)
        o = np.abs(o)
        o = np.matmul(v.T, o)
        w_next_abs = np.abs(w_next)
        o = w_next_abs * o
        s = np.zeros(w.shape[1])
        for j in range(w.shape[1]):
            s[j] = np.sum(o[j,:])

        limit = np.quantile(s, q=prune_amount)
        
        for i in range(len(s)):
            if s[i] < limit:
                for j in range(w.shape[0]):
                    w[j,i] = 0
                b[i] = 0
                for j in range(w_next.shape[1]):
                    w_next[i,j] = 0
        layer.set_weights([w, b])
        next_layer.set_weights([w_next, b_next])

    n_layers = len(model.layers)
    x = x_input
    for i in range(1, n_layers-1):
        layer = model.layers[i]
        next_layer = model.layers[i+1]
        prune_3layers(model, x, layer, next_layer, prune_amount=amount)
        #print(f"Layer: {i} pruned", flush=True)
        x = layer(x)

def prune_model_byweights(model, amount=0.2):
    def prune_layer(layer, prune_amount):
        w = np.copy(layer.weights[0])
        b = np.copy(layer.weights[1])
        s = np.zeros(w.shape[1])
        for j in range(w.shape[1]):
            s[j] = np.sum(np.abs(w[:,j]))
        limit = np.quantile(s, q=prune_amount)
        for i in range(len(s)):
            if s[i] < limit:
                for j in range(w.shape[0]):
                    w[j,i] = 0
                b[i] = 0
        layer.set_weights([w, b])

    n_layers = len(model.layers)
    for i in range(1, n_layers-1):
        layer = model.layers[i]
        prune_layer(layer, prune_amount=amount)



def loss(y, gt):
    return np.mean(np.square(y - gt))

def train(model, train_data, test_data):
    x_train, y_train = train_data
    model.fit(x_train, y_train, validation_data=test_data, epochs=10, batch_size=64, verbose=1)

def main():
    model_file = 'mlp_model.h5'
    train_data, test_data = get_dataset()
    prune_amount = 0.25
    samples = 5000

    if False: # Initialize and train
        model = make_model(shape=[1000, 1000, 1000, 1000, 1000])
        model.summary()
        train(model, train_data, test_data)
        model.evaluate(x=test_data[0], y=test_data[1], verbose=1)
        model.save(model_file)

    if True: # Compare pruning
        model = tf.keras.models.load_model(model_file)
        model.summary()
        print("Without pruning")
        model.evaluate(x=test_data[0], y=test_data[1], verbose=1)
        some_data_x = train_data[0][0:samples]
        prune_model(model, some_data_x, amount=prune_amount)
        model = reduce_model(model)
        model.summary()
        print("3 Layer structural pruning")
        model.evaluate(x=test_data[0], y=test_data[1], verbose=1)
        model = tf.keras.models.load_model(model_file)
        prune_model_byweights(model, amount=prune_amount)
        model = reduce_model(model)
        model.summary()
        print("Normal structural pruning")
        model.evaluate(x=test_data[0], y=test_data[1], verbose=1)

    else: # New pruning testing only
        model = tf.keras.models.load_model(model_file)
        some_data_x = train_data[0][0:samples]
        prune_model(model, some_data_x, amount=prune_amount)
        model = reduce_model(model)
        print("3 Layer structural pruning")
        model.evaluate(x=test_data[0], y=test_data[1], verbose=1)



if __name__ == "__main__":
    main()