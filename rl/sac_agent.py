import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import copy

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =====================
# Actor Network
# =====================
class Actor(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(state_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU()
        )

        self.mean = nn.Linear(256, action_dim)
        self.log_std = nn.Linear(256, action_dim)

    def forward(self, state):
        x = self.net(state)
        mean = self.mean(x)
        log_std = torch.clamp(self.log_std(x), -20, 2)
        return mean, log_std

    def sample(self, state):
        mean, log_std = self.forward(state)
        std = log_std.exp()
        normal = torch.distributions.Normal(mean, std)
        z = normal.rsample()
        action = torch.tanh(z)
        return action


# =====================
# Critic Network
# =====================
class Critic(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(state_dim + action_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 1)
        )

    def forward(self, state, action):
        x = torch.cat([state, action], dim=1)
        return self.net(x)


# =====================
# SAC Agent
# =====================
class SACAgent:
    def __init__(self, state_dim=1, action_dim=3, gamma=0.99, tau=0.005):

        self.gamma = gamma
        self.tau = tau

        self.actor = Actor(state_dim, action_dim).to(device)

        self.q1 = Critic(state_dim, action_dim).to(device)
        self.q2 = Critic(state_dim, action_dim).to(device)

        self.target_q1 = copy.deepcopy(self.q1)
        self.target_q2 = copy.deepcopy(self.q2)

        self.actor_opt = optim.Adam(self.actor.parameters(), lr=3e-4)
        self.q1_opt = optim.Adam(self.q1.parameters(), lr=3e-4)
        self.q2_opt = optim.Adam(self.q2.parameters(), lr=3e-4)

    def select_action(self, state):
        state = torch.FloatTensor(state).to(device)
        return self.actor.sample(state)

    def update(self, replay_buffer, batch_size=32):

        if len(replay_buffer) < batch_size:
            return 0, 0

        state, action, reward = replay_buffer.sample(batch_size)

        state = state.to(device)
        action = action.to(device)
        reward = reward.to(device)

        # Compute target Q
        with torch.no_grad():
            next_action = self.actor.sample(state)
            target_q1 = self.target_q1(state, next_action)
            target_q2 = self.target_q2(state, next_action)
            target_q = torch.min(target_q1, target_q2)
            target = reward + self.gamma * target_q

        # Update Q1
        q1_loss = F.mse_loss(self.q1(state, action), target)
        self.q1_opt.zero_grad()
        q1_loss.backward()
        self.q1_opt.step()

        # Update Q2
        q2_loss = F.mse_loss(self.q2(state, action), target)
        self.q2_opt.zero_grad()
        q2_loss.backward()
        self.q2_opt.step()

        # Update Actor
        new_action = self.actor.sample(state)
        actor_loss = -self.q1(state, new_action).mean()

        self.actor_opt.zero_grad()
        actor_loss.backward()
        self.actor_opt.step()

        # Soft update target networks
        for target_param, param in zip(self.target_q1.parameters(), self.q1.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)

        for target_param, param in zip(self.target_q2.parameters(), self.q2.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)

        return actor_loss.item(), (q1_loss.item() + q2_loss.item()) / 2
