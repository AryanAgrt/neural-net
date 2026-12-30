from .layers import *
class NeuralNetwork:
    def __init__(self,arc,activators,seed):
        l_num=len(arc)
        for i in range(1,l_num):
            self.str(layer+str(i))=Dense(arc[i-1],arc[i],activators[i-1])