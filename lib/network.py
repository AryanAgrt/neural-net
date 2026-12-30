from .layers import Dense
from .losses import MSE
from .optimizers import *
import numpy as np
class NeuralNetwork:

    def __init__(self,arc,activators,seed,lr):
        self.error=MSE()
        self.optimiser=SGD(lr)
        l_num=len(arc)
        self.rng = np.random.default_rng(seed)
        self.layers=[]
        for i in range(1,l_num):
            self.layers.append(Dense(arc[i-1],arc[i],activators[i-1],self.rng))
    def predict(self,input_node):
        #add test for the shape for input
        output=input_node
        for i in self.layers:
            output=i.forward(output)
        return output
    def fit(self,inputs,targets,batch_size,epochs):
        indices=[i for i in range(len(targets))]
        # self.rng.shuffle(indices)
        for i in range(epochs):
            loss_Value=0


            for start in range(0, len(indices), batch_size):
                
                stop = min(start + batch_size, len(indices))
                # batch_indices = indices[start:stop]
                batch=inputs[start:stop]
                prediction = self.predict(batch)
                gradient=self.error.gradient(prediction,targets[start:stop])
                loss_Value+=self.error.value(prediction,targets[start:stop])*(stop-start)

                for j in self.layers[::-1]:
                    gradient = j.backward(gradient)
                    self.optimiser.act(j)

                
            print("Epoch",i,"error",loss_Value/((len(indices))))