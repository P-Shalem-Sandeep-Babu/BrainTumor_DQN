import torch
import torch.nn as nn

class DQN(nn.Module):
    """
    Deep Q-Network for Brain Tumor Classification.
    Strictly uses fully connected layers as per requirements.
    """
    def __init__(self, input_dim=16384, output_dim=4):
        super(DQN, self).__init__()
        
        self.network = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, output_dim)
        )
        
    def forward(self, x):
        return self.network(x)
