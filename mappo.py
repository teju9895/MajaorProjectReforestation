import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from torch.distributions import Categorical
from envi import DroneEnv

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ======================
# CONFIG
# ======================
MAX_STEPS = 100
GAMMA = 0.99
LR = 3e-4
ACTION_SIZE = 9


# ======================
# ACTOR
# ======================
class Actor(nn.Module):
    def __init__(self, obs_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 128),
            nn.ReLU(),
            nn.Linear(128, ACTION_SIZE)
        )

    def forward(self, x):
        return torch.softmax(self.net(x), dim=-1)


# ======================
# CENTRALIZED CRITIC
# ======================
class CentralCritic(nn.Module):
    def __init__(self, state_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 1)
        )

    def forward(self, s):
        return self.net(s)


# ======================
# 🔥 LIVE MAPPO (SOCKETIO)
# ======================
def train_mappo_live(grid_size, num_drones, episodes, socketio, is_active):

    print("🔥 Live MAPPO training started")

    env = DroneEnv(grid_size, num_drones)
    state = env.reset()

    n_agents = len(env.drones)
    state_dim = len(state)

    actors = [Actor(state_dim).to(device) for _ in range(n_agents)]

    for ep in range(episodes):

        # 🔥 Stop if new training started
        if not is_active():
            print("Training stopped")
            return

        state = env.reset()
        total_reward = 0

        for step in range(MAX_STEPS):

            if not is_active():
                print("Training stopped mid-episode")
                return

            state_t = torch.tensor(state, dtype=torch.float32).to(device)

            actions = []
            for i in range(n_agents):
                dist = Categorical(actors[i](state_t))
                a = dist.sample()
                actions.append(a.item())

            next_state, reward = env.step(actions)
            state = next_state
            total_reward += reward

            socketio.emit("grid_update", {
                "drones": env.drones,
                "trees": list(env.planted),
                "grid_size": grid_size,
                "episode": ep + 1,
                "step": step + 1
            })

            socketio.sleep(0.1)

        plants = len(env.planted)
        coverage = (plants / (grid_size * grid_size)) * 100

        socketio.emit("episode_stats", {
            "episode": ep + 1,
            "reward": total_reward,
            "plants": plants,
            "coverage": round(coverage, 2)
        })

    socketio.emit("training_done", {
        "message": "Training Completed"
    })


# ======================
# FLASK CALL FUNCTION
# ======================



# ======================
# RUN DIRECTLY
# ======================
if __name__ == "__main__":
    print("Running standalone (not live mode)")
