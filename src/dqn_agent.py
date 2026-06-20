import os
import torch
import torch.nn as nn
import torch.optim as optim
import random
import numpy as np
from .model import DQN
from .replay_buffer import ReplayBuffer

class DQNAgent:
    def __init__(self, state_dim=16384, action_dim=4, device="cpu",
                 learning_rate=0.001, gamma=0.99, batch_size=64,
                 memory_size=10000, epsilon=1.0, epsilon_decay=0.995,
                 epsilon_min=0.01, target_update_freq=100):
        
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.device = device
        
        # Hyperparameters
        self.lr = learning_rate
        self.gamma = gamma
        self.batch_size = batch_size
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        self.target_update_freq = target_update_freq
        
        # Networks
        self.policy_net = DQN(state_dim, action_dim).to(device)
        self.target_net = DQN(state_dim, action_dim).to(device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()
        
        # Optimizer & Loss
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=self.lr)
        self.criterion = nn.MSELoss()
        
        # Replay Buffer
        self.memory = ReplayBuffer(memory_size)
        
        self.steps_done = 0
        
    def select_action(self, state, is_training=True):
        """Epsilon-greedy action selection."""
        if is_training and random.random() < self.epsilon:
            return random.randrange(self.action_dim)
            
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            q_values = self.policy_net(state_tensor)
            return q_values.argmax(dim=1).item()
            
    def store_transition(self, state, action, reward, next_state, done):
        """Stores experience in replay memory."""
        self.memory.push(state, action, reward, next_state, done)
        
    def optimize_model(self):
        """Performs one step of optimization using a mini-batch from memory."""
        if len(self.memory) < self.batch_size:
            return 0.0 # Not enough samples to train
            
        states, actions, rewards, next_states, dones = self.memory.sample(self.batch_size)
        
        states = torch.FloatTensor(states).to(self.device)
        actions = torch.LongTensor(actions).unsqueeze(1).to(self.device)
        rewards = torch.FloatTensor(rewards).unsqueeze(1).to(self.device)
        next_states = torch.FloatTensor(next_states).to(self.device)
        dones = torch.FloatTensor(dones).unsqueeze(1).to(self.device)
        
        # Compute Q(s_t, a)
        q_values = self.policy_net(states).gather(1, actions)
        
        # Compute max Q(s_{t+1}, a) from target network
        with torch.no_grad():
            max_next_q_values = self.target_net(next_states).max(1)[0].unsqueeze(1)
            
        # Compute expected Q values (Bellman equation)
        # If done, expected Q = reward
        expected_q_values = rewards + (self.gamma * max_next_q_values * (1 - dones))
        
        # Compute loss
        loss = self.criterion(q_values, expected_q_values)
        
        # Optimize the model
        self.optimizer.zero_grad()
        loss.backward()
        # Optional: Gradient clipping can be added here
        # torch.nn.utils.clip_grad_value_(self.policy_net.parameters(), 100)
        self.optimizer.step()
        
        self.steps_done += 1
        
        # Update target network periodically
        if self.steps_done % self.target_update_freq == 0:
            self.update_target_network()
            
        return loss.item()
        
    def update_epsilon(self):
        """Decays epsilon."""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
        
    def update_target_network(self):
        """Copies weights from policy net to target net."""
        self.target_net.load_state_dict(self.policy_net.state_dict())
        
    def save_checkpoint(self, path):
        """Saves model weights."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({
            'policy_net_state_dict': self.policy_net.state_dict(),
            'target_net_state_dict': self.target_net.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'epsilon': self.epsilon,
            'steps_done': self.steps_done
        }, path)
        
    def load_checkpoint(self, path):
        """Loads model weights."""
        checkpoint = torch.load(path, map_location=self.device)
        self.policy_net.load_state_dict(checkpoint['policy_net_state_dict'])
        self.target_net.load_state_dict(checkpoint['target_net_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.epsilon = checkpoint.get('epsilon', self.epsilon_min)
        self.steps_done = checkpoint.get('steps_done', 0)
        self.policy_net.eval()
        self.target_net.eval()
