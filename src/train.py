import os
import argparse
from tqdm import tqdm
import torch

from src.utils import set_seed, get_device
from src.environment import BrainTumorEnv
from src.dqn_agent import DQNAgent
from src.metrics import MetricsTracker
from src.visualize import plot_training_curves

def train(args):
    # Setup
    set_seed(args.seed)
    device = get_device()
    print(f"Using device: {device}")
    
    # Environment
    env = BrainTumorEnv(dataset_path=args.dataset_dir)
    
    # Agent
    agent = DQNAgent(
        state_dim=env.obs_shape,
        action_dim=env.action_space.n,
        device=device,
        learning_rate=args.lr,
        gamma=args.gamma,
        batch_size=args.batch_size,
        memory_size=args.memory_size,
        epsilon=args.epsilon_start,
        epsilon_decay=args.epsilon_decay,
        epsilon_min=args.epsilon_min,
        target_update_freq=args.target_update_freq
    )
    
    tracker = MetricsTracker()
    
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    best_acc = 0.0
    
    print(f"Starting training for {args.epochs} epochs...")
    
    import random
    for epoch in range(1, args.epochs + 1):
        indices = list(range(len(env.image_paths)))
        random.shuffle(indices)
        
        print(f"\n--- Epoch {epoch}/{args.epochs} ---")
        for idx in tqdm(indices):
            state, _ = env.reset(options={"image_idx": idx})
            
            # Episode terminates after one step in this setup
            action = agent.select_action(state, is_training=True)
            
            next_state, reward, done, _, info = env.step(action)
            
            # Store transition
            agent.store_transition(state, action, reward, next_state, done)
            
            # Optimize
            loss = agent.optimize_model()
            
            # Track metrics
            tracker.add_reward(reward)
            tracker.add_loss(loss)
            tracker.add_prediction(info['correct'])
            
        # Update epsilon once per epoch
        agent.update_epsilon()
        
        ep_reward, ep_loss, ep_acc = tracker.end_episode(agent.epsilon)
        
        # Logging & Checkpointing
        if epoch % args.log_freq == 0 or epoch == args.epochs:
            print(f"Reward: {ep_reward:.1f} | Loss: {ep_loss:.4f} | Acc: {ep_acc:.2f} | Epsilon: {agent.epsilon:.3f}")
            
            # Save latest
            agent.save_checkpoint(os.path.join(args.checkpoint_dir, "latest_model.pth"))
            
            # Save best
            if ep_acc > best_acc:
                best_acc = ep_acc
                agent.save_checkpoint(os.path.join(args.checkpoint_dir, "best_model.pth"))
                print(f"  -> New best accuracy: {best_acc:.2f}. Saved best_model.pth")

    print("\nTraining completed!")
    
    # Generate Plots
    plot_training_curves(tracker, save_dir=args.graphs_dir)
    print(f"Training curves saved to {args.graphs_dir}/")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train DQN for Brain Tumor Classification")
    parser.add_argument("--dataset_dir", type=str, default="dataset/Training", help="Path to training dataset")
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate")
    parser.add_argument("--gamma", type=float, default=0.99, help="Discount factor")
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size for experience replay")
    parser.add_argument("--memory_size", type=int, default=10000, help="Experience replay memory size")
    parser.add_argument("--epsilon_start", type=float, default=1.0, help="Initial epsilon value")
    parser.add_argument("--epsilon_decay", type=float, default=0.995, help="Epsilon decay rate")
    parser.add_argument("--epsilon_min", type=float, default=0.01, help="Minimum epsilon value")
    parser.add_argument("--target_update_freq", type=int, default=100, help="Frequency of target network updates")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints", help="Directory to save checkpoints")
    parser.add_argument("--graphs_dir", type=str, default="graphs", help="Directory to save graphs")
    parser.add_argument("--log_freq", type=int, default=1, help="Frequency of logging output (in epochs)")
    
    args = parser.parse_args()
    train(args)
