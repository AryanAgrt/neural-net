class SGD:
    def __init__(self,lr):
        if lr>0:
            self.lr=lr
        else:
             raise TypeError("Learning rate must be positive")
    def act(self,obj):
        params=obj.params()
        params[0][0]-=params[0][1]*self.lr
        params[1][0]-=params[1][1]*self.lr