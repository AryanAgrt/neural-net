import numpy as np
from .activation import get_activation
class Dense:
    def __init__(self,n_in,n_out,activation):
        if n_in <=0 or n_out<=0:
            raise ValueError("Values cant be negative")
        
        self.n_in=n_in
        self.n_out=n_out
        self.activation=get_activation(activation)
