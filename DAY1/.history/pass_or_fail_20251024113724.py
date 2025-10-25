    import numpy as np

    # Input: [Study Hours, Attendance] (0-1 scale)
    X = np.array([
        [0, 0],  # fail
        [0, 1],  # fail
        [1, 0],  # fail
        [1, 1]   # pass
    ])

    # Output: 0 = fail, 1 = pass
    y = np.array([[0], [0], [0], [1]])


    input_neurons = 2
    hidden_neurons = 2
    output_neurons = 1

    # Random weights and biases
    np.random.seed(1)
    W1 = np.random.rand(input_neurons, hidden_neurons)
    b1 = np.random.rand(1, hidden_neurons)
    W2 = np.random.rand(hidden_neurons, output_neurons)
    b2 = np.random.rand(1, output_neurons)

    # Hyperparameters
    learning_rate = 0.1
    epochs = 5000

    # Sigmoid functions
    def sigmoid(x):
        return 1 / (1 + np.exp(-x))

    def sigmoid_derivative(x):
        return x * (1 - x)

    # Training
    for _ in range(epochs):
        hidden_output = sigmoid(np.dot(X, W1) + b1)
        final_output = sigmoid(np.dot(hidden_output, W2) + b2)

        error = y - final_output
        d_output = error * sigmoid_derivative(final_output)
        d_hidden = d_output.dot(W2.T) * sigmoid_derivative(hidden_output)

        W2 += hidden_output.T.dot(d_output) * learning_rate
        b2 += np.sum(d_output, axis=0) * learning_rate
        W1 += X.T.dot(d_hidden) * learning_rate
        b1 += np.sum(d_hidden, axis=0) * learning_rate

    # Testing
    print("\n--- Student Pass/Fail Prediction ---")
    for i in range(len(X)):
        hidden = sigmoid(np.dot(X[i], W1) + b1)
        output = sigmoid(np.dot(hidden, W2) + b2)
        print(f"Input: {X[i]} --> Predicted: {round(float(output))} (Probability: {float(output):.2f})")
