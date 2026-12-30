# Neural Network From Scratch

This is a small neural network library I'm building with Python and NumPy. It implements dense layers, activation functions, mean squared error, and SGD by hand. The current goal is to learn regression, including the forward pass and backpropagation.

To run the example from the project root in PowerShell, use:

```
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m examples.regression_example
```

The example trains on a few points from y = 2x + 1 and prints the predictions. If .venv already exists, skip the first command. Run the example from the project root so Python can find both examples and lib.

The library is used from Python code, not through a prompt. Create NumPy arrays for your inputs and targets, pass them to fit, then pass inputs to predict to get outputs. Each row is one example; each column is one feature. For three examples with two features, the input shape is (3, 2). With one output, the matching target shape is (3, 1).

Create a network with NeuralNetwork(arc, activators, seed, lr). arc gives the size of each layer, including input and output. For two input features, a three-neuron hidden layer, and one output, use [2, 3, 1]. activators has one name per dense layer: relu, sigmoid, tanh, or linear. seed controls the initial weights, and lr is the SGD learning rate.

fit(inputs, targets, batch_size, epochs) trains the network and prints the average error after each epoch. It processes examples in their given order, including a smaller final batch. predict(inputs) returns predictions and does not update weights. The library currently uses MSE and SGD, does not shuffle data, and does not include classification-specific losses.

The package code is in lib/: activation.py, layers.py, losses.py, optimizers.py, and network.py. The runnable example is in examples/regression_example.py.
