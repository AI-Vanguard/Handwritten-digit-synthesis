import torch
import torch.nn as nn
import matplotlib.pyplot as plt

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

G = Generator()
G.load_state_dict(torch.load("generator.pth"))
G.eval()

with torch.no_grad():
     z = torch.randn(20, 100)
     generated = G(z).view(-1, 28, 28)
     generated = (generated + 1) / 2  

fig, axes = plt.subplots(2, 10, figsize=(15, 3))
for i in range(20):
     axes[i//10, i%10].imshow(generated[i].numpy(), cmap="gray")
     axes[i//10, i%10].axis("off")

plt.suptitle("GAN generated digits")
plt.tight_layout()
plt.savefig("gan_generated.png")
print("Saved gan_generated.png")