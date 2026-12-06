import torch
import torch.nn as nn

# 1. Skapa lite fejkdata bara
oxygen = torch.rand(500, 1) * 20       # typ syre
exhaust_gas = torch.rand(500, 1) * 100 # typ avgaser
fuel = torch.rand(500, 1) * 10         # typ bränsle

# Sätt ihop dom till en lista med inputs (X)
X = torch.cat([oxygen, exhaust_gas, fuel], dim=1)

# Hitta på vad "rätt" temperatur borde vara (y)
# Mer avgaser och bränsle = varmare, mer syre = lite kallare typ
y = 20 + (exhaust_gas * 0.5) + (fuel * 2.0) - (oxygen * 0.3)

# 2. Enkel modell
model = nn.Sequential(
    nn.Linear(3, 16), # 3 inputs (oxygen, exhaust_gas, fuel)
    nn.ReLU(),
    nn.Linear(16, 1)  # 1 output (temperaturen)
)

optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
loss_fn = nn.MSELoss()

# 3. Träna modellen
for epoch in range(500):
    pred = model(X)
    loss = loss_fn(pred, y)
    
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    
    if epoch % 100 == 0:
        print(f"Epoch {epoch} - Fel (loss): {loss.item():.2f}")

# 4. Testa med egna siffror
# oxygen=10, exhaust_gas=50, fuel=5 (rätt svar enligt formeln ovan är 52.0)
test_data = torch.tensor([[10.0, 50.0, 5.0]])
gissning = model(test_data)

print(f"Modellen gissar att tempen är: {gissning.item():.2f} grader")
