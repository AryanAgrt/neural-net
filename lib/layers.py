import numpy as np
from .activation import get_activation
class Dense:
    def __init__(self,n_in,n_out,activation,seed=np.random.default_rng().random()):
        if n_in <=0 or n_out<=0:
            raise ValueError("Values must be positive")
        
        self.n_in=n_in
        self.n_out=n_out
        self.activation=get_activation(activation)
        self.activation_type=str(activation).lower()
        generator=np.random.default_rng(seed)
        self.weights=generator.normal(0,1,size=(n_in,n_out))
        self.bias=np.array(n_out)
