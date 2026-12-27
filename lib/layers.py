import numpy as np
from .activation import get_activation
class Dense:
    def __init__(self,n_in,n_out,activation,seed):
        if n_in <=0 or n_out<=0:
            raise ValueError("Values must be positive")

        self.n_in=n_in
        self.n_out=n_out
        self.activation=get_activation(activation)
        self.activation_type=str(activation).lower()
        scale=0.5
        if self.activation_type=="relu":
            scale=(2/n_in)**0.5
        else:
            scale=(2/(n_in+n_out))**0.5
        generator=np.random.default_rng(seed)
        self.weights=generator.normal(0,scale,size=(n_in,n_out))
        self.bias=np.zeros(n_out)
    def forward(self,batch):
        self.batch=batch
        temp=batch@self.weights+self.bias
        return self.activation.forward(temp)
    
    def backward(self,grad):
        activ_grad=self.activation.backward(grad)
        self.weight_grad= self.batch.T@activ_grad
        self.bias_grad=np.sum(activ_grad,axis=0)
        return activ_grad@self.weights.T
    def params(self):
        return [[self.weights,self.weight_grad],[self.bias,self.bias_grad]]