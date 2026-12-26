import numpy as np 
class ReLU:
    def forward(self,z):
        self.z=z
        return np.maximum(0,z)
    def backward(self,grad):
        return grad*(self.z>0)
class Sigmoid:
    def forward(self,z):
        self.a=1/(1+np.exp(-z))
        return self.a
    def backward(self,grad):
        return grad*(self.a*(1-self.a))
class Tanh:
    def forward(self,z):
        self.a=np.tanh(z)
        return self.a
    def backward(self,grad):
        return grad*(1-self.a**2)
class Linear:
    def forward(self,z):
        return z
    def backward(selff,grad):
        return grad

def get_activation(name):
    activations = {
        "relu": ReLU,
        "sigmoid": Sigmoid,
        "tanh": Tanh,
        "linear": Linear,
    }

    key = name.lower()
    if key not in activations:
        raise ValueError(f"Unknown activation: {name}")

    return activations[key]()
