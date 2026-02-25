import gym
import numpy as np
import torch
import random


class DroneEnv(gym.Env):

    def __init__(self, grid_size, num_drones):
        super().__init__()

        self.GRID_SIZE = grid_size
        self.NUM_DRONES = num_drones
        self.CHANNELS = 2
        self.ACTION_SIZE = 9

        self.reset()

    # ======================
    # RESET ENVIRONMENT
    # ======================
    def reset(self):

        # Initialize drone positions
        self.drones = [
            (random.randint(0, self.GRID_SIZE - 1),
             random.randint(0, self.GRID_SIZE - 1))
            for _ in range(self.NUM_DRONES)
        ]

        # Initialize planted trees
        self.planted = set()
        init_trees = int(self.GRID_SIZE * self.GRID_SIZE * random.uniform(0.1, 0.15))

        while len(self.planted) < init_trees:
            self.planted.add(
                (random.randint(0, self.GRID_SIZE - 1),
                 random.randint(0, self.GRID_SIZE - 1))
            )

        return self.state()

    # ======================
    # STEP FUNCTION
    # ======================
    def step(self, actions):

        reward = -1

        moves = [
            (0, 0), (-1, 0), (1, 0),
            (0, -1), (0, 1),
            (-1, -1), (-1, 1),
            (1, -1), (1, 1)
        ]

        new_positions = []

        for i, action in enumerate(actions):

            x, y = self.drones[i]
            dx, dy = moves[action]

            nx = x + dx
            ny = y + dy

            # Boundary check
            if 0 <= nx < self.GRID_SIZE and 0 <= ny < self.GRID_SIZE:
                new_positions.append((nx, ny))
            else:
                new_positions.append((x, y))
                reward -= 2

        self.drones = new_positions

        # Reward for planting new trees
        for pos in self.drones:
            if pos not in self.planted:
                self.planted.add(pos)
                reward += 5

        return self.state(), reward

    # ======================
    # STATE REPRESENTATION
    # ======================
    def state(self):

        grid = np.zeros((self.GRID_SIZE, self.GRID_SIZE, 2))

        # Channel 0 → Trees
        for x, y in self.planted:
            grid[x, y, 0] = 1

        # Channel 1 → Drones
        for x, y in self.drones:
            grid[x, y, 1] = 1

        return torch.tensor(grid.flatten(), dtype=torch.float32)
