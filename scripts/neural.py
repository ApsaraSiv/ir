import numpy as np
import os
from pathlib import Path

# Defining functions needed for our neural network

# Activations
def relu(x):
    return np.maximum(0,x)

def tanh(x):
    return np.tanh(x)

# To calculate the weights, d's
def relu_d(x):
    return (x > 0).astype(float)

def tanh_d(x):
    return 1 - np.tanh(x) ** 2

def one_hot(robot):
    if robot.lower() == "scara":
        return np.array([1.0, 0.0])
    elif robot.lower() == "ned":
        return np.array([0.0, 1.0])
    else:
        raise ValueError("Robot must be 'scara' or 'ned' [CASE SENSITIVE]")

class NN:
    def __init__(self, input = 5, hidden = 8, output = 3):
        # Making weights and biases -- W1, W2, W3, b1, b2, b3
        rng = np.random.default_rng(42)

        ''' Defining the weights using the uniform kaiming initialization 
            since this nn uses relu in its hidden layers. Since ReLU zeroes 
            all negites, for zero-mena input distribution, half of the outputs
            become zero. Kaiming initialization ensures the spread of the numbers
            remains similar. Takes the weights from a wide spread
            of numbers.
        '''
        limit = np.sqrt( 6 / input)
        sussy_limit = np.sqrt( 6 / hidden)
        self.W1 = rng.uniform (-limit, limit, (input, hidden))
        self.W2 = rng.uniform (-sussy_limit, sussy_limit, (hidden, hidden))
        self.W3 = rng.uniform (-sussy_limit, sussy_limit, (hidden, output))

        self.b1 = np.zeros((1, hidden))
        self.b2 = np.zeros((1, hidden))
        self.b3 = np.zeros((1, output))

    def forward(self, X):

        # Storing intermediate values for back prop
        self.X = X

        # Sussy 1 from input --> hidden
        self.z1 = self.X @ self.W1 + self.b1
        self.a1 = relu(self.z1)

        # Sussy 2 from hidden --> hidden 2
        self.z2 = self.a1 @ self.W2 + self.b2
        self.a2 = relu(self.z2)

        # Sussy 3 from hidden 2 --> output
        self.z3 = self.a2 @ self.W3 + self.b3
        self.output = tanh(self.z3)

        return self.output

    def backward(self, output_og, alpha = 0.01):
        # Using MSE as the loss function since we are using tanh as the final activation
        # Formula : (output - output_og) ** 2 / n ; where n is the nummebr of total datapoints

        m = output_og.shape[0] # To find the shape of Y (you)

        derror_o = 2 * (self.output - output_og)  / m # Defining the MSE using the formula

        # Moving backwards
        d3 = derror_o * tanh_d(self.z3)
        dW3 = self.a2.T @ d3
        db3 = np.sum(d3, axis = 0, keepdims = True)

        d2 = (d3 @ self.W3.T) * relu_d(self.z2)
        dW2 = self.a1.T @ d2
        db2 = np.sum(d2, axis = 0, keepdims = True)

        d1 = (d2 @ self.W2.T) * relu_d(self.z1)
        dW1 = self.X.T @ d1
        db1 = np.sum(d1, axis = 0, keepdims = True)

        # Updating the weights and the biases from the error/d found
        self.W3 -= alpha * dW3
        self.W2 -= alpha * dW2
        self.W1 -= alpha * dW1

        self.b3 -= alpha * db3
        self.b2 -= alpha * db2
        self.b1 -= alpha * db1







