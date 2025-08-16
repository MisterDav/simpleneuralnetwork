import numpy as np
import random
import pickle

def relu(x, derivative=False):
    if not derivative: return np.where(x > 0, 1 * x, 0.01 * x)
    else: return np.where(x > 0, 1, 0.01)

def sigmoid(x, derivative=False):
    val = 1/(1+np.exp(-np.clip(x, -500, 500))) 
    if not derivative: return val
    else: return val*(1-val)

activation_functions = {
    "relu": relu,
    "sigmoid": sigmoid
}

def load(file):
    return pickle.load(file)

class Layer():
    def __init__(self, size, activation, batch_size):
        self.nodes = np.ndarray((batch_size,size))
        self.bias = np.ones((1,size))
        self.size = size
        self.method = activation
        self.batch_size = batch_size
        
        # Save the change of loss w/ respect to change of activation for backprop
        self.dL_da = 0 
    
    def print(self):
        print(self.nodes, self.bias)

    def activate(self, value, derivative=False):
        return activation_functions[self.method](value, derivative=derivative)

    def add_next_layer(self, layer):
        self.next_layer = layer
        self.weights = np.random.randn(self.size, self.next_layer.size) * 0.01

    def add_prev_layer(self, layer):
        self.prev_layer = layer
        self.prev_weights = layer.weights

    def forward(self):
        if hasattr(self, "next_layer"):
            self.next_layer.z = np.dot(self.nodes, self.weights) + self.next_layer.bias
            self.next_layer.nodes = self.activate(self.next_layer.z)

    def backward(self, intended_result = None, learning_rate=0.0001):
        if not hasattr(self, "prev_weights"):
            exit(f"{self} has no attribute 'prev_weights'.")

        # We need to calculate: dL/dw = dL/da_j * ACT_DER(z_j) * x_i
        #                       dL/da_j = 2(a_j - y_j) -> Output layer
        #                       dL/da_j = sum(dL/da_k * ACT_DER(z_k))
        # i -> Previous layer
        # j -> Current layer
        # k -> Next Layer

        # If there is not a next layer, then it's the output layer.
        if not hasattr(self, "next_layer"):
            y_true = np.array(intended_result).reshape(self.batch_size, -1)
            dL_da = 2*(self.activate(self.z) - y_true) / self.batch_size
        else:
            dL_da = np.dot(self.next_layer.delta, self.weights.T)
        
        da_dz = self.activate(self.z, derivative = True)
#        print(self.z, da_dz)
#        exit()
        dz_dw = self.prev_layer.nodes.T
        self.delta = dL_da * da_dz
        dL_dw = np.clip(np.dot(dz_dw, self.delta), -5, 5)
        dL_db = np.clip(np.sum(self.delta, axis = 0, keepdims = True), -5, 5)

        self.prev_layer.weights -= dL_dw * learning_rate
        self.bias -= dL_db * learning_rate

class Network():
    def __init__(self, sizes:list, activations:list, batch_size=1):
        
        self.layers = []
        for x in range(len(sizes)):
            self.layers.append( Layer(sizes[x], activations[x], batch_size) )
            if x != 0:
                self.layers[x-1].add_next_layer(self.layers[x])
                self.layers[x].add_prev_layer(self.layers[x-1])
        self.batch_size = batch_size

    def input(self, array:list):
        self.layers[0].nodes = np.array(array).reshape(self.batch_size, -1)
    
    def forward(self):
        for node in self.layers[:-1]:
            node.forward()
        obj = self.layers[-1]
        self.output = obj.activate(obj.z)

    def loss(self, intended_result):
        y_true = np.array(intended_result).reshape(self.batch_size, -1)
        #(y_true, self.output)
        loss = np.sum( self.output - y_true )**2
        return loss

    def backward(self, intended_result, learning_rate=0.0001):
        for node in self.layers[:0:-1]:
            node.backward(np.array(intended_result), learning_rate=learning_rate)
    
    def save(self, file):
        with open(file, "wb") as f:
            pickle.dump(self, f)

if __name__ == "__main__":
    #net = Network([2,10,2], ["relu", "relu", "sigmoid"], batch_size=1)

    #key = [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]
    #val = [[0.0, 0.0], [1.0, 1.0], [0.0, 1.0], [1.0, 0.5]]

    #for x in range(100000):
    #    ra = random.randint(0,len(key)-1)

    #    net.input( key[ra] )
    #    net.forward()
        #print(net.loss(val[ra]))
    #    net.backward( val[ra] )
    
    #with open('neural_network.pkl', 'wb') as f:
    #    pickle.dump(net, f)


    net = None
    with open('stock_predict.pkl', "rb") as f:
        net = pickle.load(f)

    net.input([0.01, 0.01, 0.00, 0.00, 0.01, 0.04, 0.04, 0.06, 0.00, 0.75])
    net.forward()
    #print(net.output)
    