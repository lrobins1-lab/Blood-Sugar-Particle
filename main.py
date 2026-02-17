import requests
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime, timezone

torch.manual_seed(42)
np.random.seed(42)

SEQ_LEN = 100
HORIZON = 20  # predict next 20 glucose steps

# --- Load data ---
url = lambda x: f"https://erob.hopto.org/api/v1/{x}.json?count=500"
glucose_data = requests.get(url('entries')).json()
insulin_data = requests.get(url('treatments')).json()

glucose = []
timestamps = []

for entry in glucose_data:
    glucose.append(entry.get('sgv', 0))
    timestamps.append(entry['dateString'])

glucose_times = [
    datetime.strptime(ts, "%Y-%m-%dT%H:%M:%S.%fZ").replace(tzinfo=timezone.utc)
    for ts in timestamps
]

# Initialize insulin and carbs lists to match glucose length
insulin = [0] * len(glucose)
carbs = [0] * len(glucose)

for entry in insulin_data:
    entry_time = datetime.strptime(entry['created_at'], "%Y-%m-%dT%H:%M:%S.%fZ").replace(tzinfo=timezone.utc)
    t = min(range(len(glucose_times)), key=lambda i: abs(glucose_times[i] - entry_time))
    insulin[t] = entry.get('insulin') or 0
    carbs[t] = entry.get('carbs') or 0

# --- Normalize glucose ---
glucose_mean = np.mean(glucose)
glucose_std = np.std(glucose)
glucose_norm = [(g - glucose_mean)/glucose_std for g in glucose]

def create_sequences(glucose, insulin, carbs, seq_len=SEQ_LEN, horizon=HORIZON):
    X, Y = [], []
    for i in range(len(glucose) - seq_len - horizon + 1):
        seq = np.stack([
            glucose[i:i+seq_len],
            insulin[i:i+seq_len],
            carbs[i:i+seq_len]
        ], axis=1)
        target = glucose[i+seq_len:i+seq_len+horizon]
        X.append(seq)
        Y.append(target)
    return np.array(X, dtype=np.float32), np.array(Y, dtype=np.float32)

X_seq, Y_seq = create_sequences(glucose_norm, insulin, carbs)
X_seq = torch.tensor(X_seq, dtype=torch.float32)
Y_seq = torch.tensor(Y_seq, dtype=torch.float32)

print("Glucose points:", len(carbs))
print("X_seq shape:", X_seq.shape)

# --- Transformer model with sigma clamping ---
class GlucoseTransformer(nn.Module):
    def __init__(self, input_size=3, d_model=32, nhead=2, num_layers=1, seq_len=SEQ_LEN, horizon=HORIZON, min_sigma=0.05):
        super().__init__()
        self.seq_len = seq_len
        self.horizon = horizon
        self.min_sigma = min_sigma
        
        self.input_fc = nn.Linear(input_size, d_model)
        self.pos_emb = nn.Parameter(torch.zeros(1, seq_len, d_model))
        
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        self.mu_head = nn.Linear(d_model, horizon)
        self.logstd_head = nn.Linear(d_model, horizon)
        
    def forward(self, x):
        x_emb = self.input_fc(x) + self.pos_emb
        encoded = self.transformer(x_emb)
        seq_feat = encoded.mean(dim=1)  # aggregate sequence
        mu = self.mu_head(seq_feat)
        sigma = torch.exp(self.logstd_head(seq_feat))
        # Clamp sigma to avoid overconfident negative NLL
        sigma = sigma.clamp(min=self.min_sigma)
        return mu, sigma

model = GlucoseTransformer()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
criterion = nn.GaussianNLLLoss()

# --- Training with sigma regularization ---
EPOCHS = 50
reg_lambda = 1e-3  # small regularization weight

for epoch in range(EPOCHS):
    model.train()
    optimizer.zero_grad()
    mu, sigma = model(X_seq)
    # NLL loss
    loss = criterion(mu, Y_seq, sigma**2)
    # Small regularization to prevent sigma collapse
    loss += reg_lambda * sigma.mean()
    
    loss.backward()
    optimizer.step()
    
    if (epoch+1) % 50 == 0:
        print(f"Epoch {epoch+1}/{EPOCHS}, NLL Loss: {loss.item():.4f}, sigma mean: {sigma.mean().item():.4f}")


# --- Particle filter prediction ---
num_particles = 300
predictions = []

# Initialize with first SEQ_LEN sequence
current_seq = torch.tensor(np.stack([
    glucose_norm[:SEQ_LEN],
    insulin[:SEQ_LEN],
    carbs[:SEQ_LEN]
], axis=1), dtype=torch.float32).unsqueeze(0)

# Initialize particles at last known glucose
particles = torch.ones(num_particles, 1) * glucose_norm[SEQ_LEN-1]

for step in range(len(glucose_norm) - SEQ_LEN):
    with torch.no_grad():
        mu, sigma = model(current_seq)
    mu_step = mu[:, 0]
    sigma_step = sigma[:, 0].clamp(min=0.05)  # prevent tiny sigma
    
    # Sample particles with process noise
    process_noise = 0.05
    particles = torch.normal(mu_step.expand(num_particles, 1), sigma_step.expand(num_particles, 1))
    particles += torch.randn_like(particles) * process_noise
    
    # Weight by observation likelihood
    obs = torch.tensor([glucose_norm[SEQ_LEN + step]], dtype=torch.float32)
    likelihood = torch.exp(-0.5 * ((obs - particles)/sigma_step)**2) / (sigma_step * (2*np.pi)**0.5)
    weights = likelihood / likelihood.sum()
    indices = torch.multinomial(weights.squeeze(), num_particles, replacement=True)
    particles = particles[indices]
    
    predictions.append(particles.mean().item())
    
    # Slide window
    next_input = torch.tensor([[predictions[-1],
                                insulin[SEQ_LEN + step] if SEQ_LEN + step < len(insulin) else 0,
                                carbs[SEQ_LEN + step] if SEQ_LEN + step < len(carbs) else 0]], dtype=torch.float32)
    current_seq = torch.cat([current_seq[:,1:,:], next_input.unsqueeze(0)], dim=1)

# --- Rescale predictions back ---
predictions_rescaled = np.array(predictions) * glucose_std + glucose_mean

# --- Plot ---
plt.figure(figsize=(10,4))
plt.plot(glucose[SEQ_LEN:], label="True Glucose")
plt.plot(predictions_rescaled, label="Particle Filter Prediction")
plt.xlabel("Time Step")
plt.ylabel("Glucose (mg/dL)")
plt.legend()
plt.show()
