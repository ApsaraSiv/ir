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
        # Sussy 1 from input --> hidden
        z1 = X @ self.W1 + self.b1
        a1 = relu(z1)

        # Sussy 2 from hidden --> hidden 2
        z2 = a1 @ self.W2 + self.b2
        a2 = relu(z2)

        # Sussy 3 from hidden 2 --> output
        z3 = a2 @ self.W3 + self.b3
        output = tanh(z3)

        return output

    def forward(self, )





