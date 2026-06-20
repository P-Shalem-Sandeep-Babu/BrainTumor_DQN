class MetricsTracker:
    """Tracks training metrics over time."""
    def __init__(self):
        self.rewards = []
        self.losses = []
        self.accuracies = []
        self.epsilons = []
        
        self.current_episode_rewards = []
        self.current_episode_losses = []
        self.current_correct = 0
        self.current_total = 0
        
    def add_reward(self, reward):
        self.current_episode_rewards.append(reward)
        
    def add_loss(self, loss):
        if loss > 0: # Only track non-zero losses
            self.current_episode_losses.append(loss)
            
    def add_prediction(self, correct):
        self.current_total += 1
        if correct:
            self.current_correct += 1
            
    def end_episode(self, epsilon):
        """Aggregates metrics for the episode."""
        ep_reward = sum(self.current_episode_rewards)
        ep_loss = sum(self.current_episode_losses) / max(1, len(self.current_episode_losses))
        ep_acc = self.current_correct / max(1, self.current_total)
        
        self.rewards.append(ep_reward)
        self.losses.append(ep_loss)
        self.accuracies.append(ep_acc)
        self.epsilons.append(epsilon)
        
        # Reset for next episode
        self.current_episode_rewards = []
        self.current_episode_losses = []
        self.current_correct = 0
        self.current_total = 0
        
        return ep_reward, ep_loss, ep_acc
