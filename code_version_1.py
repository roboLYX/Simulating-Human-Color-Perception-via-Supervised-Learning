import random
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import matplotlib.pyplot as plt
# ========= 0) For reproducibility (optional) =========
random.seed(42)
torch.manual_seed(42)
# ========= 1) Data Generation =========
def generate_data(n=1000):  # Default: generate 1000 samples if no argument passed
    data = []
    for _ in range(n):
        # Generate random RGB values (0~255)
        r, g, b = random.randint(0, 255), random.randint(0, 255), random.randint(0, 255)
        # Assign labels based on simple color rules
        if r > 200 and g < 100 and b < 100:
            label = 0  # red
        elif g > 200 and r < 100 and b < 100:
            label = 1  # green
        elif b > 200 and r < 100 and g < 100:
            label = 2  # blue
        elif r > 200 and g > 200 and b < 100:
            label = 3  # yellow
        else:
            label = 4  # other/gray
        # Normalize RGB values to range [0,1] and append to list
        data.append((r / 255.0, g / 255.0, b / 255.0, label))
    # Convert to Pandas DataFrame
    return pd.DataFrame(data, columns=['R', 'G', 'B', 'Label'])
df = generate_data(1000)
# ========= 2) Data Preprocessing =========
# Extract RGB features as [N, 3] tensor
X = torch.tensor(df[['R', 'G', 'B']].values, dtype=torch.float32)
# Extract labels as [N] tensor (long type for classification)
y = torch.tensor(df['Label'].values, dtype=torch.long)
# ========= 3) Model Definition: 1 hidden layer =========
class ColorClassifier(nn.Module):
    def __init__(self):
        super(ColorClassifier, self).__init__()
        # Sequential model: Input -> Hidden -> Output
        self.model = nn.Sequential(
            nn.Linear(3, 16),  # Input layer: 3 nodes (RGB) → Hidden layer: 16 nodes
            nn.ReLU(),         # Non-linear activation function
            nn.Linear(16, 5)   # Hidden layer: 16 nodes → Output layer: 5 classes
        )
    def forward(self, x):
        # Forward pass through the layers
        return self.model(x)
model = ColorClassifier()
# ========= 4) Training Setup =========
# --- Class weights: to address class imbalance (gray may dominate) ---
from collections import Counter
cnt = Counter(df['Label'].values)                       # Count samples per class
order = [0, 1, 2, 3, 4]                                 # Class order
counts = torch.tensor([cnt.get(i, 0) for i in order], dtype=torch.float32)
weights = 1.0 / (counts + 1e-6)                         # Higher weight for less frequent classes
weights = weights / weights.mean()                      # Normalize weights to mean=1 for stability
criterion = nn.CrossEntropyLoss(weight=weights)         # Weighted cross-entropy loss
optimizer = optim.Adam(model.parameters(), lr=1e-3)     # Adam optimizer with stable learning rate
epochs = 300                                            # Number of training epochs
# ========= 5) Training Loop =========
loss_history = []      # <- New: record loss for each epoch
acc_history = []       # <- New: record accuracy for each epoch
model.train()
for epoch in range(epochs):
    optimizer.zero_grad()             # Clear previous gradients
    outputs = model(X)                # Forward pass
    loss = criterion(outputs, y)      # Compute loss
    loss.backward()                   # Backpropagation
    optimizer.step()                  # Update parameters
    # compute accuracy per epoch
    with torch.no_grad():
        preds = outputs.argmax(1)                 # Get predicted class
        acc = (preds == y).float().mean().item()  # Compute accuracy
    loss_history.append(loss.item())
    acc_history.append(acc)

    if epoch % 20 == 0:
        print(f"Epoch {epoch:3d} | Loss {loss.item():.4f} | Acc {acc*100:.1f}%")
# ========= 5.1) Plot Accuracy Curve =========
plt.figure(figsize=(6,4))
plt.plot(range(epochs), acc_history, label="Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Training Accuracy over Epochs")
plt.ylim(0, 1)     # accuracy in [0,1]
plt.grid(True)
plt.legend()
plt.show()
# ========= 6) Prediction Function =========
def predict(r, g, b):
    model.eval()
    with torch.no_grad():
        # Normalize RGB and create batch of size 1
        rgb = torch.tensor([[r/255.0, g/255.0, b/255.0]], dtype=torch.float32)
        out = model(rgb)                           # Forward pass → logits
        return torch.argmax(out).item()            # Return predicted class index
# Class names
colors = ['red', 'green', 'blue', 'yellow', 'gray']
# Test samples
samples = [[255, 0, 0], [0, 255, 0], [0, 0, 255], [255, 255, 0], [123, 123, 123]]
print("\n📌 Model Predictions:")
for rgb in samples:
    print(f"RGB {rgb} => {colors[predict(*rgb)]}")
# ========= 7) Decision Boundary Visualization (R-G plane, fixed B=40) =========
def plot_decision_boundary():
    model.eval()
    img = []
    for r in range(0, 256, 8):
        row = []
        for g in range(0, 256, 8):
            b = 40  # Fix B value, visualize R-G plane (B<100 helps see red/green/yellow)
            row.append(predict(r, g, b))
        img.append(row)
    plt.imshow(img, extent=[0, 255, 0, 255], origin='lower')
    plt.title("RGB(R-G plane) → Predicted Color Classes")
    plt.xlabel("G")     
    plt.ylabel("R")
    plt.colorbar()
    plt.show()
plot_decision_boundary()
# ========= End of Code =========