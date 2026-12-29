
import torch
import torch.nn as nn

# STEP 1: Training data
X = torch.tensor([[1.0], [2.0], [3.0], [4.0], [5.0]])
Y = torch.tensor([[3.0], [5.0], [7.0], [9.0], [11.0]])

# STEP 2: Create neural network
model = nn.Linear(1, 1)

# STEP 3: Define the loss function
loss_function = nn.MSELoss()

# STEP 4: Define the optimizer
optimizer = torch.optim.SGD(
    model.parameters(),
    lr=0.01
)

# STEP 5: Training loop
for epoch in range(10000):

    # Make predictions
    predictions = model(X)

    # Calculate how wrong the predictions are
    loss = loss_function(predictions, Y)

    # Clear old gradients
    optimizer.zero_grad()

    # Calculate new gradients
    loss.backward()

    # Update weight and bias
    optimizer.step()

    # Display progress
    if (epoch + 1) % 100 == 0:
        print(f"Epoch: {epoch + 1}, Loss: {loss.item():.6f}")

# STEP 6: Test the trained network
test_input = torch.tensor([[10.0]])

with torch.no_grad():
    result = model(test_input)

print("\nTraining completed!")
print("Input:", test_input.item())
print("Prediction:", result.item())

print("\nWhat the network learned:")
print("Weight:", model.weight.item())
print("Bias:", model.bias.item())
