import random
from collections import deque
import numpy as np

class ReplayBuffer:
    """Experience Replay Memory for DQN."""
    
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)
        
    def push(self, state, action, reward, next_state, done):
        """Saves a transition."""
        self.buffer.append((state, action, reward, next_state, done))
        
    def sample(self, batch_size):
        """Samples a mini-batch of transitions."""
        transitions = random.sample(self.buffer, batch_size)
        
        states = np.array([t[0] for t in transitions], dtype=np.float32)
        actions = np.array([t[1] for t in transitions], dtype=np.int64)
        rewards = np.array([t[2] for t in transitions], dtype=np.float32)
        next_states = np.array([t[3] for t in transitions], dtype=np.float32)
        dones = np.array([t[4] for t in transitions], dtype=np.float32)
        
        return states, actions, rewards, next_states, dones
        
    def __len__(self):
        return len(self.buffer)
