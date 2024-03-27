import os, re, time, json, sys
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.resnet50 import ResNet50
import tensorflow_datasets as tfds


def get_dataset():
    def preprocess_image_input(input_images):
        input_images = input_images.astype('float32')
        output_ims = tf.keras.applications.resnet50.preprocess_input(input_images)
        return output_ims
    (training_images, training_labels), (validation_images, validation_labels) = tf.keras.datasets.cifar10.load_data()
    training_images = preprocess_image_input(training_images)
    validation_images = preprocess_image_input(validation_images)
    return (training_images, training_labels), (validation_images, validation_labels)

def create_model():
    def feature_extractor(inputs):
        feature_extractor = tf.keras.applications.resnet.ResNet50(input_shape=(224, 224, 3),
                                                    include_top=False,
                                                    weights='imagenet')(inputs)
        return feature_extractor
    def classifier(inputs):
        x = tf.keras.layers.GlobalAveragePooling2D()(inputs)
        x = tf.keras.layers.Flatten()(x)
        x = tf.keras.layers.Dense(1024, activation="relu")(x)
        x = tf.keras.layers.Dense(512, activation="relu")(x)
        x = tf.keras.layers.Dense(10, activation="softmax", name="classification")(x)
        return x
    inputs = tf.keras.layers.Input(shape=(32,32,3))
    resize = tf.keras.layers.UpSampling2D(size=(7,7))(inputs)
    resnet_feature_extractor = feature_extractor(resize)
    classification_output = classifier(resnet_feature_extractor)

    model = tf.keras.Model(inputs=inputs, outputs = classification_output)
    model.compile(optimizer='SGD', 
                    loss='sparse_categorical_crossentropy',
                    metrics = ['accuracy'])
    
    return model

def plot_train(history):
    from matplotlib import pyplot as plt
    plt.plot(history.history['loss'])
    plt.plot(history.history['val_loss'])
    plt.title('Loss')
    plt.ylabel('loss')
    plt.xlabel('epoch')
    plt.legend(['train', 'validation'], loc='upper right')
    plt.savefig('./weights/resnet_loss.png')
    plt.close()

def prune_model(model, samples, prune_amount=0.1):
    def prune_weights(w, x_input, prune_amount):
        def prune(w, prune_amount):
            q = np.quantile(w, prune_amount, overwrite_input=True)
            mask = w > q
            return mask
        def solve(a, b):
            sol = np.linalg.lstsq(a, b, rcond=0.001)
            return sol[0]
        def colab(w, mask, samples):
            nrows, ncols = w.shape
            nsamples, nrows = samples.shape
            zeros = np.zeros((nsamples,))
            for i in range(ncols):
                mask_col = mask[:,i]
                a = np.copy(samples)
                b = []
                for j in range(nrows):
                    if not mask_col[j]:
                        b += [np.copy(a[:,j])]
                        a[:,j] = zeros
                b = np.array(b).transpose()
                if b.size < 1:
                    continue
                alpha = solve(a, b)
                index_j = 0
                for j in range(nrows):
                    if not mask_col[j]:
                        for k in range(nrows):
                            if mask_col[k]:
                                w[k,i] += alpha[k,index_j] * w[j,i]
                        index_j += 1
            return w

        x = x_input
        x_avg = np.expand_dims(np.average(np.abs(x), axis=0), axis=1)
        w_contribution = x_avg * w
        #w_contribution = np.concatenate((w_contribution, np.expand_dims(b, axis=0)), axis=0)
        mask = prune(w_contribution, prune_amount)
        w = colab(w, mask, x)
        w = w * mask
        return w

    x = samples
    for layer in model.layers:
        if "dense" in layer._name:
            weights = layer._trainable_weights
            weights = layer.get_weights()
            new_weights = []
            for w in weights:
                if len(w.shape) > 1:
                    new_weights += [prune_weights(np.copy(w), x, prune_amount=prune_amount)]
                else:
                    new_weights += [w]
            layer.set_weights(new_weights)
        x = layer(x)
    
    model.compile(optimizer='SGD', 
                loss='sparse_categorical_crossentropy',
                metrics = ['accuracy'])
    return model


def main():
    (training_images, training_labels), (validation_images, validation_labels) = get_dataset()

    if False: # TRAIN    
        model = create_model()
        model.summary()
        checkpoint = tf.keras.callbacks.ModelCheckpoint('./weights/resnet.h5', monitor='val_loss', verbose=0, save_best_only=True, mode='min')
        history = model.fit(training_images, training_labels, 
                            validation_data = (validation_images, validation_labels), 
                            epochs=5, 
                            callbacks = [checkpoint],
                            batch_size=64)
        #plot_train(history)
    output = "./output.txt"
    sys.stdout = open(output, "a")

    if True: # Original model test
        model = tf.keras.models.load_model('./weights/resnet.h5')
        test_images = validation_images #[0:256]
        test_labels = validation_labels #[0:256]
        loss, accuracy = model.evaluate(test_images, test_labels, batch_size=64, verbose=0)
        print(f"Validation - Loss: {loss} || Accuracy: {accuracy}", flush=True)

    for prune_i in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
        test_images = training_images[0:2000]
        model = tf.keras.models.load_model('./weights/resnet.h5')
        model = prune_model(model, test_images, prune_amount=prune_i)

        test_images = validation_images #[0:256]
        test_labels = validation_labels #[0:256]
        loss, accuracy = model.evaluate(test_images, test_labels, batch_size=64, verbose=0)
        #print(f"Prune NO Colab %: {prune_i}; Val-Loss; {loss}; Accuracy; {accuracy}", flush=True)
        print(f"Prune %: {prune_i}; Val-Loss; {loss}; Accuracy; {accuracy}", flush=True)

def test():    
    model = tf.keras.models.load_model('./weights/resnet.h5')
    prune_model(model)
    exit()
    if False:
        for layer in model.layers:
            print(layer)
            print(layer._name)
            if layer._name == "resnet50":
                print(layer._trainable_weights)
                print(layer.__dict__.keys())
                exit()
        exit()
    
    if True:
        for layer in model.layers:
            print(layer._name)
            if "dense" in layer._name:
                weights = layer._trainable_weights
                for w in weights:
                    print(w.shape)
                #print(layer._trainable_weights)
                #print(layer.__dict__.keys())


if __name__ == "__main__":
    #output = "./output.txt"
    #sys.stdout = open(output, "w")
    main()


