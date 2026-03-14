import torch
from rl.lesion_reward import compute_reward

class LDCTEnv:

    def __init__(self, model):
        self.model = model

    def step(self, ldct, ndct, lesion_mask, action):

        alpha = (action[0,0] + 1) / 2   # scale to [0,1]

        unet_output = self.model(ldct)

        final_output = alpha * unet_output + (1 - alpha) * ldct

        reward = compute_reward(final_output, ndct, lesion_mask)

        return final_output, reward
