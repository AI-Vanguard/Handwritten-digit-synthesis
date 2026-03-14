import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

transform = transforms.Compose([
     transforms.ToTensor(),
     transforms.Normalize((0.5,), (0.5,))  # scale to [-1, 1]
])
train_data = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
train_loader = DataLoader(train_data, batch_size=128, shuffle=True)

class Generator(nn.Module):
     def __init__(self):
          super().__init__()
          self.net = nn.Sequential(
               nn.Linear(100, 256), 
               nn.LeakyReLU(0.2),
               nn.Linear(256, 512), 
               nn.LeakyReLU(0.2),
               nn.Linear(512, 784), 
               nn.Tanh()  
          )

     def forward(self, z):
          return self.net(z)

class Discriminator(nn.Module):
     def __init__(self):
          super().__init__()
          self.net = nn.Sequential(
               nn.Linear(784, 512), 
               nn.LeakyReLU(0.2),
               nn.Linear(512, 256), 
               nn.LeakyReLU(0.2),
               nn.Linear(256, 1),
               nn.Sigmoid()  
          )

     def forward(self, x):
          return self.net(x.view(-1, 784))

G = Generator()
D = Discriminator()
optimizer_G = torch.optim.Adam(G.parameters(), lr=2e-4, betas=(0.5, 0.999))
optimizer_D = torch.optim.Adam(D.parameters(), lr=2e-4, betas=(0.5, 0.999))
loss_fn = nn.BCELoss()

fixed_noise = torch.randn(16, 100)

for epoch in range(30):
     for real_images, _ in train_loader:
          batch_size = real_images.size(0)
          real_labels = torch.ones(batch_size, 1)   # real = 1
          fake_labels = torch.zeros(batch_size, 1)  # fake = 0

          D_real = D(real_images)
          loss_D_real = loss_fn(D_real, real_labels)

          z = torch.randn(batch_size, 100)
          fake_images = G(z)
          D_fake = D(fake_images.detach())  # detach so gradients don't flow to G
          loss_D_fake = loss_fn(D_fake, fake_labels)

          loss_D = loss_D_real + loss_D_fake
          optimizer_D.zero_grad()
          loss_D.backward()
          optimizer_D.step()

          z = torch.randn(batch_size, 100)
          fake_images = G(z)
          D_output = D(fake_images)
          loss_G = loss_fn(D_output, real_labels)  

          optimizer_G.zero_grad()
          loss_G.backward()
          optimizer_G.step()

     print(f"Epoch {epoch+1}/30  loss_D: {loss_D.item():.4f}  loss_G: {loss_G.item():.4f}")

torch.save(G.state_dict(), "generator.pth")
print("Model saved.")