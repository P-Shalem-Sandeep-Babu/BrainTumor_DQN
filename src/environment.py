import os
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import random
from .utils import preprocess_image

class BrainTumorEnv(gym.Env):
    """
    Custom Gymnasium environment for Brain Tumor Classification.
    Action Space: 0: Glioma, 1: Meningioma, 2: Pituitary, 3: No Tumor
    Observation Space: Flattened 128x128 grayscale image.
    Reward: +10 for correct, -10 for wrong.
    """
    metadata = {"render_modes": ["human"]}

    def __init__(self, dataset_path, img_size=(128, 128), render_mode=None):
        super(BrainTumorEnv, self).__init__()
        
        self.dataset_path = dataset_path
        self.img_size = img_size
        self.render_mode = render_mode
        
        # 0: Glioma, 1: Meningioma, 2: Pituitary, 3: No Tumor
        self.classes = ['glioma', 'meningioma', 'pituitary', 'notumor']
        self.class_to_idx = {cls_name: idx for idx, cls_name in enumerate(self.classes)}
        
        self.action_space = spaces.Discrete(4)
        
        # Observation space is a flattened 128x128 image
        self.obs_shape = img_size[0] * img_size[1]
        self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(self.obs_shape,), dtype=np.float32)
        
        self.image_paths = []
        self.labels = []
        
        self._load_dataset()
        
        self.current_step = 0
        self.current_image_path = None
        self.current_label = None

    def _load_dataset(self):
        """Loads image paths and labels from the dataset directory."""
        if not os.path.exists(self.dataset_path):
            print(f"Warning: Dataset path {self.dataset_path} does not exist. Environment will be empty.")
            return

        for cls_name in self.classes:
            cls_dir = os.path.join(self.dataset_path, cls_name)
            if os.path.isdir(cls_dir):
                for img_name in os.listdir(cls_dir):
                    if img_name.endswith(('.jpg', '.jpeg', '.png')):
                        self.image_paths.append(os.path.join(cls_dir, img_name))
                        self.labels.append(self.class_to_idx[cls_name])
                        
        if not self.image_paths:
            print(f"Warning: No images found in {self.dataset_path}.")
            
        print(f"Loaded {len(self.image_paths)} images from {self.dataset_path}.")

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        if not self.image_paths:
            # Return dummy data if no images
            return np.zeros(self.obs_shape, dtype=np.float32), {}
            
        if options is not None and "image_idx" in options:
            idx = options["image_idx"] % len(self.image_paths)
        else:
            # Randomly select an image for the episode
            idx = random.randint(0, len(self.image_paths) - 1)
            
        self.current_image_path = self.image_paths[idx]
        self.current_label = self.labels[idx]
        
        state = preprocess_image(self.current_image_path, self.img_size)
        
        self.current_step = 0
        return state, {"image_path": self.current_image_path, "label": self.current_label}

    def step(self, action):
        if self.current_label is None:
            return np.zeros(self.obs_shape, dtype=np.float32), 0, True, False, {}

        # Reward logic
        if action == self.current_label:
            reward = 10.0
        else:
            reward = -10.0
            
        # Episode terminates after one prediction
        done = True
        truncated = False
        
        info = {
            "image_path": self.current_image_path,
            "actual_label": self.current_label,
            "predicted_label": action,
            "correct": action == self.current_label
        }
        
        # Next state is mostly irrelevant since episode is done, returning zeros
        next_state = np.zeros(self.obs_shape, dtype=np.float32)
        
        return next_state, reward, done, truncated, info

    def render(self):
        if self.render_mode == "human" and self.current_image_path:
            print(f"Current Image: {self.current_image_path} | Label: {self.classes[self.current_label]}")
