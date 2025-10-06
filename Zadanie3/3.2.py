
import numpy as np
import matplotlib.pyplot as plt


#XOR
train_X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
train_Y = np.array([[0], [1], [1], [0]])


#or
#train_X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
#train_Y = np.array([[0], [1], [1], [1]])

#and
#train_X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
#train_Y = np.array([[0], [0], [0], [1]])


#XOR
test_X = np.array([[0, 1], [1, 1], [1, 0], [0, 0]])
test_Y = np.array([[1], [0], [1], [0]])

#or
#test_X = np.array([[0, 1], [1, 1], [1, 0], [0, 0]])
#test_Y = np.array([[1], [1], [1], [0]])

#and
#test_X = np.array([[0, 1], [1, 1], [1, 0], [0, 0]])
#test_Y = np.array([[0], [1], [0], [0]])


def mse_loss(y_prediction, y_correct):
    return np.mean((y_prediction - y_correct) ** 2)

class Model:
    def __init__(self):
        self.layers = [
            Linear_layer(2, 4),
            Tanh(),
            #Linear_layer(4, 4),
            #Tanh(),
            Linear_layer(4, 1),
            Sigmoid()
        ]

    def forward(self, input):
        for layer in self.layers:
            input = layer.forward(input)
        return input

    def backward(self, grad_output):
        for layer in reversed(self.layers):
            grad_output = layer.backward(grad_output)

    def update(self, learning_rate):
        for layer in self.layers:
            if isinstance(layer, Linear_layer):
                layer.update(learning_rate)


class Linear_layer:
    def __init__(self, input_size, output_size):
        self.w = np.random.randn(input_size, output_size)
        self.b = np.random.randn(1, output_size)
        self.grad_w = None
        self.grad_b = None
        self.input = None
        self.output = None

        if moment:
            self.moment_w = np.zeros_like(self.w)
            self.moment_b = np.zeros_like(self.b)
            self.momnt = momnt

    def forward(self, input):
        self.input = input
        return np.dot(input, self.w) + self.b

    def backward(self, grad_output):
        self.grad_w = np.dot(self.input.T, grad_output)
        self.grad_b = np.sum(grad_output, axis=0, keepdims=True)
        grad_input = np.dot(grad_output, self.w.T)
        return grad_input

    def update(self, learning_rate):

        if moment:
            self.moment_w = self.momnt * self.moment_w + (1 - self.momnt) * self.grad_w
            self.moment_b = self.momnt * self.moment_b + (1 - self.momnt) * self.grad_b

            self.w -= learning_rate * self.moment_w
            self.b -= learning_rate * self.moment_b
        else:
            self.w -= learning_rate * self.grad_w
            self.b -= learning_rate * self.grad_b


class Sigmoid:
    def __init__(self):
        self.output = None

    def forward(self, input):
        self.output = 1 / (1 + np.exp(-input))
        return self.output

    def backward(self, grad_output):
        grad_input = grad_output * self.output * (1 - self.output)
        return grad_input


class Tanh:
    def __init__(self):
        self.output = None

    def forward(self, input):
        self.output = np.tanh(input)
        return self.output

    def backward(self, grad_output):
        grad_input = grad_output * (1 - self.output ** 2)
        return grad_input

class ReLU:
    def __init__(self):
        self.input = None
        self.output = None

    def forward(self, input):
        self.input = input
        self.output = np.maximum(0, input)
        return self.output

    def backward(self, grad_output):
        grad_input = grad_output * (self.input > 0)
        return grad_input



def train():
    losses = []
    for epoch in range(epochs):
        for i in range(len(train_X)):
            x_sample = train_X[i:i + 1]
            y_sample_correct = train_Y[i:i + 1]

            y_prediction = model.forward(x_sample)

            loss = mse_loss(y_prediction, y_sample_correct)
            grad_loss = 2 * (y_prediction - y_sample_correct)

            model.backward(grad_loss)
            model.update(learning_rate)

        losses.append(loss)

        if epoch % 50 == 0:
                print("Epoch:",epoch,"  Loss:",round(loss,6))

    return losses


def test():
    output = model.forward(test_X)

    predictions = np.round(output).astype(int)

    print("Predictions after training:")
    print(predictions)

    correct_predictions = 0

    for i in range(len(predictions)):
        if predictions[i] == test_Y[i]:
            correct_predictions += 1

    print("Test Accuracy:", round(((correct_predictions / len(train_Y)) * 100),2), "%")


def plot_losses(losses, title):
    plt.plot(losses)
    plt.title(title)
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.grid(True)
    plt.show()


for i in range(2):
    if i == 0:
        moment = True
        print("\nWith moment: ")
        momnt = 0.9

    else:
        moment = False
        print("\nWithout moment: ")
        momnt = None

    epochs = 500
    learning_rate = 0.1
    model = Model()

    losses = train()
    plot_losses(losses, f"Training Loss (Momentum: {momnt}, Learning Rate: {learning_rate})")
    test()


