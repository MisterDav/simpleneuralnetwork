import network
import random
import os
import matplotlib
import sys
import numpy as np
import matplotlib.pyplot as plt

SAMPLE_COUNT = 41879
net = network.Network([10,55,55,1], ["relu", "relu", "relu", "sigmoid"], batch_size = 1)

def generate_data():
    batch = None
    y_true = None
    while True:
        filename = f"{random.randint(0,SAMPLE_COUNT)}.npy"
        #filename = f"{0}.npy"
        input_data = np.load(f"samples/output/{filename}")[39:]
        max_val = np.max(input_data)
        min_val = np.min(input_data)
        if max_val != min_val: 
            input_data = ( input_data - min_val )/( max_val - min_val )
        else:
            continue
        
        if np.isnan(input_data).any():
            continue

        y_true = input_data[9]
        batch = np.delete(input_data, 9)
        break
    return batch, y_true

batch = np.array([])
correct_values = np.array([])
learning_rate = 0.1
total_loss = 0
os.system("cls")

fig, ax = plt.subplots()
x_axis = []
y_axis = []
line, = ax.plot(x_axis, y_axis)

for _ in range(50000000):
    #print(_)
    batch, y_true = generate_data()

    net.input(batch)
    net.forward()
    loss = net.loss(y_true)
    net.backward(y_true, learning_rate=learning_rate)

    if _ % 10000 == 0:
        learning_rate *= 1
        total_loss = 0
        for x in range(100):
            batch, y_true = generate_data()
            net.input(batch)
            net.forward()
            total_loss += net.loss(y_true)

            #sys.stdout.write("\033[0;0H")
            #sys.stdout.flush()
        print(f"[Validation]")
        print(f"Loss: {total_loss}")
        print(f"Output: {net.output}")
        print(f"Input: {batch}")
        print(f"Y_true: {y_true}\n")

        if len(x_axis) > 0:
            x_axis.append(x_axis[-1]+1)
        else:
            x_axis.append(0)
        y_axis.append(total_loss/100)

        ax.plot(x_axis, y_axis)
        fig.canvas.draw()
        fig.canvas.flush_events()
        plt.pause(0.000000001)

net.save("stock_predict.pkl")