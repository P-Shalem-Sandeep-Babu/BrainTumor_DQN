import os
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from sklearn.metrics import confusion_matrix

def plot_training_curves(metrics_tracker, save_dir="graphs"):
    """Plots and saves training curves: Reward, Loss, Accuracy, Epsilon."""
    os.makedirs(save_dir, exist_ok=True)
    
    episodes = range(1, len(metrics_tracker.rewards) + 1)
    
    # 1. Reward Curve
    plt.figure(figsize=(10, 6))
    plt.plot(episodes, metrics_tracker.rewards, label='Episode Reward', color='blue')
    # Add a moving average
    if len(metrics_tracker.rewards) >= 10:
        ma = pd.Series(metrics_tracker.rewards).rolling(window=10).mean()
        plt.plot(episodes, ma, label='10-Episode Moving Avg', color='orange')
    plt.title('Training Rewards over Episodes')
    plt.xlabel('Episode')
    plt.ylabel('Total Reward')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(save_dir, 'reward_curve.png'))
    plt.close()
    
    # 2. Loss Curve
    plt.figure(figsize=(10, 6))
    plt.plot(episodes, metrics_tracker.losses, label='Average Loss', color='red')
    plt.title('Training Loss over Episodes')
    plt.xlabel('Episode')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(save_dir, 'loss_curve.png'))
    plt.close()
    
    # 3. Accuracy Curve
    plt.figure(figsize=(10, 6))
    plt.plot(episodes, metrics_tracker.accuracies, label='Accuracy', color='green')
    plt.title('Training Accuracy over Episodes')
    plt.xlabel('Episode')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(save_dir, 'accuracy_curve.png'))
    plt.close()
    
    # 4. Epsilon Decay Curve
    plt.figure(figsize=(10, 6))
    plt.plot(episodes, metrics_tracker.epsilons, label='Epsilon', color='purple')
    plt.title('Epsilon Decay over Episodes')
    plt.xlabel('Episode')
    plt.ylabel('Epsilon Value')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(save_dir, 'epsilon_decay_curve.png'))
    plt.close()

def plot_confusion_matrix(y_true, y_pred, classes, save_dir="confusion_matrix"):
    """Plots and saves a confusion matrix heatmap."""
    os.makedirs(save_dir, exist_ok=True)
    
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=classes, yticklabels=classes)
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'confusion_matrix.png'))
    plt.close()
