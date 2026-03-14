import torch
from models.unet_model import SimpleUNet
from rl.environment import LDCTEnv
from rl.sac_agent import SACAgent
from rl.replay_buffer import ReplayBuffer

from losses.frequency_loss import frequency_loss
from losses.ssim_loss import ssim_loss
from losses.perceptual_loss import PerceptualLoss

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = SimpleUNet().to(device)
env = LDCTEnv(model)
agent = SACAgent()
buffer = ReplayBuffer()

optimizer = torch.optim.Adam(model.parameters(), 1e-4)
perceptual = PerceptualLoss().to(device)

for epoch in range(300):

    ldct = torch.rand(1,1,256,256).to(device)
    ndct = torch.rand(1,1,256,256).to(device)
    mask = (torch.rand(1,1,256,256) > 0.7).float().to(device)

    state = [[ldct.mean().item()]]

    action = agent.select_action(state)

    output, reward = env.step(ldct, ndct, mask, action)

    mse = torch.nn.functional.mse_loss(output, ndct)
    ssim_l = ssim_loss(output, ndct)
    freq_l = frequency_loss(output, ndct)
    perc_l = perceptual(output, ndct)

    loss = 1.0*mse + 0.5*ssim_l + 0.3*freq_l + 0.1*perc_l

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    buffer.push(state[0], action.detach().cpu(), reward.item())

    actor_loss, critic_loss = agent.update(buffer)

    if epoch % 10 == 0:
        print(f"Epoch {epoch}")
        print(f"Loss: {loss.item():.4f}")
        print(f"Reward: {reward.item():.4f}")
        print(f"Actor Loss: {actor_loss:.4f}")
        print(f"Critic Loss: {critic_loss:.4f}")
        print("------------")
