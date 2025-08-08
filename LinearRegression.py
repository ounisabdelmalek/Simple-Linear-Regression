# Linear Regression from scratch using Gradient Descent
# In linear regression: y_estimated = sum(w * x) + bias
# We update parameters:
#   w = w - learning_rate * (dE/dw)
#   bias = bias - learning_rate * (dE/dbias)
# Where:
#   dE/dw = (1/n) * x * (y_pred - real_y)
#   dE/dbias = (1/n) * sum(y_pred - real_y)
# Loss function (Mean Squared Error): E = (1/(2n)) * sum((y_pred - real_y)^2)

import numpy as np

class LinearRegresion:
    def __init__(self, learning_rate, epoch, x, y):
        # Learning rate for gradient descent
        self.learningRate = learning_rate  
        # Number of iterations
        self.epoch = epoch  
        # Input features reshaped to 2D array
        self.x = np.array(x).reshape(len(x), -1)  
        # Real target values
        self.real_y = np.array(y)  
        # Initialize weights (start with zeros)
        self.w = np.zeros(1)  
        # Initialize bias (intercept term)
        self.bias = 0.0  
        # Number of training samples
        self.n = len(x)  

    def prediction(self):
        """Train the model using gradient descent."""
        for i in range(self.epoch):
            # Forward pass: calculate predicted values
            self.y_pred = np.dot(self.x, self.w) + self.bias

            # Compute Mean Squared Error loss
            loss = np.sum((self.y_pred - self.real_y) ** 2) / (2 * self.n)

            # If loss is still large, update parameters
            if loss > 0.1:
                self.update_weights()
            else:
                # Stop early if error is small enough
                break

    def update_weights(self):
        """Update weights and bias using gradient descent."""
        # Gradient for weights: dE/dw
        grad_w = np.sum(np.dot(self.x.T, (self.y_pred - self.real_y))) / self.n
        # Gradient for bias: dE/dbias
        grad_b = np.sum(self.y_pred - self.real_y) / self.n

        # Update weights and bias
        self.w = self.w - self.learningRate * grad_w
        self.bias = self.bias - self.learningRate * grad_b

    def print_prediction(self, x):
        """Make and print prediction for a given input x."""
        print(np.sum(x * self.w) + self.bias)


# Load training data from file
X = []
Y = []
with open("trainingdata.txt", "r") as file:
    for line in file:
        x, y = line.strip().split(",")
        X.append(float(x))
        Y.append(float(y))

# Create Linear Regression model
lr = LinearRegresion(0.001, 10000, X, Y)

# Train model
lr.prediction()

# Predict for new value
lr.print_prediction(1.5)
