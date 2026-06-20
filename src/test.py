import os
import argparse
import pandas as pd
from tqdm import tqdm

from src.utils import set_seed, get_device
from src.environment import BrainTumorEnv
from src.dqn_agent import DQNAgent
from src.evaluate import evaluate_model

def test(args):
    set_seed(args.seed)
    device = get_device()
    print(f"Using device: {device}")
    
    # Environment
    env = BrainTumorEnv(dataset_path=args.dataset_dir)
    if not env.image_paths:
        print("Error: No images found for testing.")
        return
        
    # Agent
    agent = DQNAgent(
        state_dim=env.obs_shape,
        action_dim=env.action_space.n,
        device=device
    )
    
    # Load checkpoint
    if not os.path.exists(args.checkpoint_path):
        print(f"Error: Checkpoint not found at {args.checkpoint_path}")
        return
        
    print(f"Loading model from {args.checkpoint_path}...")
    agent.load_checkpoint(args.checkpoint_path)
    # Ensure agent is in evaluation mode and epsilon is 0
    agent.epsilon = 0.0
    
    y_true = []
    y_pred = []
    results = []
    
    print("Starting evaluation...")
    # Evaluate sequentially on all images in the test set
    for i in tqdm(range(len(env.image_paths))):
        # Manually set the environment's state to ensure we hit every image exactly once
        env.current_image_path = env.image_paths[i]
        env.current_label = env.labels[i]
        
        from src.utils import preprocess_image
        state = preprocess_image(env.current_image_path, env.img_size)
        
        action = agent.select_action(state, is_training=False)
        
        # We don't actually need to call step(), but we can to get reward/info
        next_state, reward, done, _, info = env.step(action)
        
        y_true.append(env.current_label)
        y_pred.append(action)
        
        # We can simulate confidence using softmax on Q-values, though DQN natively gives Q-values
        import torch
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)
            q_values = agent.policy_net(state_tensor)
            # Softmax to get a pseudo-confidence score
            probs = torch.nn.functional.softmax(q_values, dim=1).cpu().numpy()[0]
            confidence = probs[action]
            
        results.append({
            "image_path": env.current_image_path,
            "actual_class": env.classes[env.current_label],
            "predicted_class": env.classes[action],
            "reward": reward,
            "confidence_score": confidence
        })
        
    # Evaluation metrics
    evaluate_model(y_true, y_pred, env.classes, save_dir=args.reports_dir)
    
    # Save detailed predictions
    os.makedirs(args.outputs_dir, exist_ok=True)
    df = pd.DataFrame(results)
    df.to_csv(os.path.join(args.outputs_dir, "predictions.csv"), index=False)
    print(f"Detailed predictions saved to {os.path.join(args.outputs_dir, 'predictions.csv')}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test trained DQN on unseen MRI images")
    parser.add_argument("--dataset_dir", type=str, default="dataset/Testing", help="Path to testing dataset")
    parser.add_argument("--checkpoint_path", type=str, default="checkpoints/best_model.pth", help="Path to saved model checkpoint")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--outputs_dir", type=str, default="outputs", help="Directory to save CSV predictions")
    parser.add_argument("--reports_dir", type=str, default="reports", help="Directory to save classification reports")
    
    args = parser.parse_args()
    test(args)
