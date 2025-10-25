import numpy as np
def step_function(x):
    return 1 if x <= 0 else 0

class Perceptron:
    def __init__(self, input_size, learning_rate=0.1, epochs=10):
        self.lr = learning_rate
        self.epochs = epochs
        self.weights = None
        self.bias = None
        
        def train(self, X, Y):
            num_samples, num_features = X.shape
            self.weights = np.zeros(num_features)
            self.bias = 0

            for _in range(self.epochs):
                for idx, x_i in enumerate(X):
                    linear_output = np.dot(x_i, self.weights) + self.bias
                    y_predicted = step_function(linear_output)

                    update = self.lr * (Y[idx] - y_predicted)
                    self.weights += update * x_i
                    self.bias += update