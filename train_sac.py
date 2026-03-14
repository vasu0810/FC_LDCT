import torch
from models.unet_model import SimpleUNet
from rl.environment import LDCTEnv
from rl.sac_agent import SACAgent
from rl.replay_buffer import ReplayBuffer

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = SimpleUNet().to(device)
env = LDCTEnv(model)
agent = SACAgent(state_dim=1, action_dim=3)
buffer = ReplayBuffer()

optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

for epoch in range(200):

    ldct = torch.rand(1,1,256,256).to(device)
    ndct = torch.rand(1,1,256,256).to(device)
    lesion_mask = (torch.rand(1,1,256,256) > 0.7).float().to(device)

    state = [[ldct.mean().item()]]

    action = agent.select_action(state)

    output, reward = env.step(ldct, ndct, lesion_mask, action)

    # Train UNet
    loss = torch.nn.functional.mse_loss(output, ndct)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    # Store in replay buffer
    buffer.push(state[0], action.detach().cpu(), reward.item())

    # Update SAC
    actor_loss, critic_loss = agent.update(buffer)

    if epoch % 10 == 0:
        print(f"Epoch {epoch}")
        print(f"Reward: {reward.item():.4f}")
        print(f"Actor Loss: {actor_loss:.4f}")
        print(f"Critic Loss: {critic_loss:.4f}")
        print("--------------")
