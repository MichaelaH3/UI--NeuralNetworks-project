import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import torch.nn.functional as F
import numpy as np



transform = transforms.Compose([transforms.ToTensor()])

training_data = datasets.MNIST('./data', train=True, transform=transform, download=True)
testing_data = datasets.MNIST('./data', train=False, transform=transform, download=True)

train_loader = DataLoader(training_data, batch_size=64, shuffle=True)
test_loader = DataLoader(testing_data, batch_size=256, shuffle=False)



class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()
        self.layer1 = nn.Linear(28 * 28, 256)
        self.layer2 = nn.Linear(256, 128)
        self.layer3 = nn.Linear(128, 10)

    def forward(self, x):
        x = x.view(-1, 28 * 28)
        x = F.relu(self.layer1(x))
        x = F.tanh(self.layer2(x))
        x = self.layer3(x)
        return F.log_softmax(x, dim=1)



def train_and_test_model(opt_alg_name, n_epochs, lr=0.1):
    device = torch.device("cpu")
    model = Model().to(device)
    loss_function = nn.CrossEntropyLoss()

    if opt_alg_name == 'SGD':
        opt_alg = torch.optim.SGD(model.parameters(), lr=lr)
    elif opt_alg_name == 'SGD_M':
        opt_alg = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    elif opt_alg_name == 'Adam':
        lr = lr * 0.01
        opt_alg = torch.optim.Adam(model.parameters(), lr=lr)

    print("\nTraining with optimalization algorithm:",opt_alg_name)

    #Trenovanie
    for epoch in range(n_epochs):
        model.train()
        train_loss = []
        for images, labels in train_loader:
            opt_alg.zero_grad()
            prediction = model(images)
            loss = loss_function(prediction, labels)
            loss.backward()
            opt_alg.step()
            train_loss.append(loss.item())
        print("Epoch ", epoch + 1,"/",n_epochs, "Training Loss: ",round(np.mean(train_loss),4))

    # Testovanie
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in test_loader:
            prediction = model(images)
            _, predicted = torch.max(prediction, 1)
            for i in range(len(labels)):
                if predicted[i] == labels[i]:
                    correct += 1
            total += len(labels)

    accuracy = correct / total
    print("Test Accuracy:" ,round(accuracy,4))
    return accuracy


for opt_algorithm in ['SGD', 'SGD_M', 'Adam']:
    train_and_test_model(opt_alg_name=opt_algorithm, n_epochs=15)
