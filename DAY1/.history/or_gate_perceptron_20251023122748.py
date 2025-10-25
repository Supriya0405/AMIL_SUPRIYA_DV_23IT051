import numpy as np

# Step function (activation)
def step_function(x):
    return 1 if x > 0 else 0

class Perceptron:
    def __init__(self, learning_rate=0.01, epochs=1000):
        self.lr = learning_rate
        self.epochs = epochs
        self.weights = None
        self.bias = None

    def train(self, X, Y):
        num_samples, num_features = X.shape
        self.weights = np.zeros(num_features)
        self.bias = 0

        for _ in range(self.epochs):
            for idx, x_i in enumerate(X):
                linear_output = np.dot(x_i, self.weights) + self.bias
                y_predicted = step_function(linear_output)
                error = Y[idx] - y_predicted

                # Update rule
                self.weights += self.lr * error * x_i
                self.bias += self.lr * error

    def predict(self, X):
        linear_output = np.dot(X, self.weights) + self.bias
        return np.array([step_function(x) for x in linear_output])


# Input and output (OR gate)
x = np.array([[0, 0],
              [0, 1],
              [1, 0],
              [1, 1]])

y = np.array([0, 1, 1, 1])  # OR gate output

# Create and train model
model = Perceptron(learning_rate=0.1, epochs=10)
model.train(x, y)

# Make predictions
predictions = model.predict(x)
print("Predicted output:", predictions)
print("Expected output:", y)
