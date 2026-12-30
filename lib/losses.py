import numpy as np
class MSE:
    def value(self,values,target):
        values=values-target
        values=values**2
        return np.mean(values)
    def gradient(self,values,target):
        values=2*(values-target)/np.size(values)
        return values
