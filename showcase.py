import numpy as np
import time

class FakeProblem():
    def __init__(self, model_shape=[10,10,10,10], batch=16):
        self.batch = batch
        self.model_shape = model_shape

    def gen_input(self, seed=0):
        np.random.seed(seed)
        x_shape = self.model_shape[0]
        x = np.random.rand(self.batch, x_shape) - 0.4
        return x

    def gen_weights(self, seed=0):
        np.random.seed(seed)
        weights = []
        biases = []
        x_shape = self.model_shape[0]
        for y_shape in self.model_shape[1:]:
            w = np.random.rand(x_shape, y_shape) - 0.4
            b = np.random.rand(y_shape) - 0.4
            weights += [w]
            biases += [b]
            x_shape = y_shape
        return weights, biases

class FakeNetwork():
    def __init__(self, weights, biases) -> None:
        self.weights = []
        self.biases = []
        for l in range(len(weights)):
            self.weights += [np.copy(weights[l])]
            self.biases += [np.copy(biases[l])]

    def __call__(self, x_input):
        x = x_input
        for l in range(len(self.weights[:-1])):
            x = self.fc(x, self.weights[l], self.biases[l], relu=True)
        
        # Last layer (no ReLU)
        x = self.fc(x, self.weights[-1], self.biases[-1], relu=False)
        return x
    
    def fc(self, x_input, weights, biases, relu=False):
        def relu(x):
            act = x > 0
            x = x * act
            return x
        
        x = np.matmul(x_input, weights)
        x = x + biases
        if relu:
            x = relu(x)
        return x

    def prune_model_avg(self, x_input, prune_amount=0.1):
        def prune(w, prune_amount):
            q = np.quantile(w, prune_amount, overwrite_input=True)
            mask = w > q
            return mask
        x = x_input
        for l in range(len(self.weights[:-1])):
            w = self.weights[l]
            b = self.biases[l]
            x_avg = np.expand_dims(np.average(np.abs(x), axis=0), axis=1)
            w_contribution = x_avg * w
            w_contribution = np.concatenate((w_contribution, np.expand_dims(b, axis=0)), axis=0)
            mask = prune(w_contribution, prune_amount)
            w = w * mask[:-1]
            b = b * mask[-1]
            self.weights[l] = w
            self.biases[l] = b

            x = self.fc(x, w, b, relu=True)
        
        # Last layer (no ReLU)
        w = self.weights[-1]
        b = self.biases[-1]
        x_avg = np.expand_dims(np.average(np.abs(x), axis=0), axis=1)
        w_contribution = x_avg * w
        w_contribution = np.concatenate((w_contribution, np.expand_dims(b, axis=0)), axis=0)
        mask = prune(w_contribution, prune_amount)
        w = w * mask[:-1]
        b = b * mask[-1]
        self.weights[-1] = w
        self.biases[-1] = b

        x = self.fc(x, w, b, relu=False)
        return x

    def prune_model_colab(self, x_input, prune_amount=0.1):
        '''
        https://ojs.aaai.org/index.php/AAAI/article/view/16978
        '''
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
        for l in range(len(self.weights[:-1])):
            w = self.weights[l]
            b = self.biases[l]
            x_avg = np.expand_dims(np.average(np.abs(x), axis=0), axis=1)
            w_contribution = x_avg * w
            w_contribution = np.concatenate((w_contribution, np.expand_dims(b, axis=0)), axis=0)
            mask = prune(w_contribution, prune_amount)
            w = colab(w, mask[:-1], x)
            w = w * mask[:-1]
            b = b * mask[-1]
            self.weights[l] = w
            self.biases[l] = b

            x = self.fc(x, w, b, relu=True)
        
        # Last layer (no ReLU)
        w = self.weights[-1]
        b = self.biases[-1]
        x_avg = np.expand_dims(np.average(np.abs(x), axis=0), axis=1)
        w_contribution = x_avg * w
        w_contribution = np.concatenate((w_contribution, np.expand_dims(b, axis=0)), axis=0)
        mask = prune(w_contribution, prune_amount)
        w = colab(w, mask[:-1], x)
        w = w * mask[:-1]
        b = b * mask[-1]
        self.weights[-1] = w
        self.biases[-1] = b

        x = self.fc(x, w, b, relu=False)
        return x

    def prune_model(self, prune_amount=0.1):
        def prune(w, prune_amount):
            q = np.quantile(w, prune_amount, overwrite_input=True)
            mask = w > q
            return mask
        
        for l in range(len(self.weights[:-1])):
            w = self.weights[l]
            mask = prune(w, prune_amount)
            w = w * mask
            self.weights[l] = w

    def prune_model_random(self, prune_amount=0.1):
        def prune(w, prune_amount):
            mask = np.random.rand(*w.shape)
            mask = mask > prune_amount
            return mask
        
        for l in range(len(self.weights[:-1])):
            w = self.weights[l]
            mask = prune(w, prune_amount)
            w = w * mask
            self.weights[l] = w


def main():

    seed0 = 0
    seed1 = 1
    batch = 128
    model = [16,32,64,64,32,10]
    prune_amount = 0.5

    # Generate fake data
    problem = FakeProblem(model, batch)
    x = problem.gen_input(seed0)
    weights, biases = problem.gen_weights(seed1)

    # Colab Average Pruning
    nn = FakeNetwork(weights, biases)
    output_1 = nn(x)
    x_small = x[:64]
    nn.prune_model_colab(x_small, prune_amount=prune_amount)
    output_colab = nn(x)

    # Average Pruning
    nn = FakeNetwork(weights, biases)
    output_1 = nn(x)
    x_small = x[:4]
    nn.prune_model_avg(x_small, prune_amount=prune_amount)
    output_avg = nn(x)

    # Normal Pruning
    nn = FakeNetwork(weights, biases)
    nn.prune_model(prune_amount=prune_amount)
    output_normal = nn(x)

    diff_1 = np.mean(np.abs(output_avg - output_1))
    diff_2 = np.mean(np.abs(output_normal - output_1))

    # Random Pruning
    nn = FakeNetwork(weights, biases)
    nn.prune_model_random(prune_amount=prune_amount)
    output_random = nn(x)

    diff_4 = np.mean(np.abs(output_colab - output_1))
    diff_1 = np.mean(np.abs(output_avg - output_1))
    diff_2 = np.mean(np.abs(output_normal - output_1))
    diff_3 = np.mean(np.abs(output_random - output_1))

    print((f"Error with colab pruning: {diff_4:.5f} \n"
          f"Error with average pruning: {diff_1:.5f} \n"
          f"Error with normal pruning: {diff_2:.5f} \n"
          f"Error with random pruning: {diff_3:.5f}"))

if __name__ == "__main__":
    main()