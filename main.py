import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt

print("Loading dataset...")

# Load dataset
transform = transforms.ToTensor()
dataset = torchvision.datasets.MNIST(root="./data", download=True, transform=transform)
loader = torch.utils.data.DataLoader(dataset, batch_size=32, shuffle=True)

print("Dataset loaded!")

# ==============================
# GENERATOR (AI artist)
# ==============================

class Generator(nn.Module):
    def __init__(self):
        super().__init__()

        self.model = nn.Sequential(
            nn.Linear(100, 128),   # input noise → 128 neurons
            nn.ReLU(),

            nn.Linear(128, 256),
            nn.ReLU(),

            nn.Linear(256, 784),   # output = 28x28 image (784 pixels)
            nn.Tanh()
        )

    def forward(self, x):
        return self.model(x)

# Create generator object
G = Generator()

print("Generator created successfully!")

# Test generator
noise = torch.randn(1, 100)   # 1 random input
fake_image = G(noise)

print("Generated image shape:", fake_image.shape)

# ==============================
# DISCRIMINATOR (AI police)
# ==============================

class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()

        self.model = nn.Sequential(
            nn.Linear(784, 256),   # image input
            nn.LeakyReLU(0.2),

            nn.Linear(256, 128),
            nn.LeakyReLU(0.2),

            nn.Linear(128, 1),
            nn.Sigmoid()   # output between 0 and 1
        )

    def forward(self, x):
        return self.model(x)

# Create discriminator object
D = Discriminator()

print("Discriminator created successfully!")

# Test discriminator
test_img = torch.randn(1, 784)
result = D(test_img)
print("Discriminator output:", result)

# ==============================
# LOSS FUNCTION & OPTIMIZERS
# ==============================

loss_function = nn.BCELoss()

optimizer_G = torch.optim.Adam(G.parameters(), lr=0.0003)
optimizer_D = torch.optim.Adam(D.parameters(), lr=0.0003)

print("Loss and optimizers ready!")

# ==============================
# TRAINING STARTS HERE
# ==============================

epochs = 10   # keep small for laptop

print("Training started...")

for epoch in range(epochs):
    for real_images, _ in loader:

        batch_size = real_images.size(0)

        # Convert real images to 784 format
        real_images = real_images.view(batch_size, 784)

        # =========================
        # TRAIN DISCRIMINATOR
        # =========================

        # Real images label = 1
        real_labels = torch.ones(batch_size, 1)

        # Fake images label = 0
        fake_labels = torch.zeros(batch_size, 1)

        # Generate fake images
        noise = torch.randn(batch_size, 100)
        fake_images = G(noise)

        # Discriminator predictions
        output_real = D(real_images)
        output_fake = D(fake_images.detach())

        # Loss for discriminator
        loss_real = loss_function(output_real, real_labels)
        loss_fake = loss_function(output_fake, fake_labels)
        loss_D = loss_real + loss_fake

        optimizer_D.zero_grad()
        loss_D.backward()
        optimizer_D.step()

        # =========================
        # TRAIN GENERATOR
        # =========================

        output = D(fake_images)
        loss_G = loss_function(output, real_labels)

        optimizer_G.zero_grad()
        loss_G.backward()
        optimizer_G.step()

    print(f"Epoch {epoch+1}/{epochs} completed")

print("Training finished!")

# ==============================
# GENERATE FINAL IMAGE
# ==============================

print("Generating image from trained AI...")

noise = torch.randn(1, 100)
generated = G(noise).detach().view(28, 28)

plt.imshow(generated, cmap="gray")
plt.title("AI Generated Image")
plt.show()




