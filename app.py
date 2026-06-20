import streamlit as st
import torch
import numpy as np
import cv2
from PIL import Image

from src.dqn_agent import DQNAgent
from src.utils import get_device

# Set Streamlit page config
st.set_page_config(page_title="Brain Tumor Classification DQN", page_icon="🧠", layout="centered")

# Constants
CHECKPOINT_PATH = "checkpoints/best_model.pth"
CLASSES = ['Glioma', 'Meningioma', 'Pituitary', 'No Tumor']
IMG_SIZE = (128, 128)
STATE_DIM = IMG_SIZE[0] * IMG_SIZE[1]
ACTION_DIM = 4

@st.cache_resource
def load_agent():
    """Loads the DQN agent and model checkpoint."""
    device = get_device()
    agent = DQNAgent(state_dim=STATE_DIM, action_dim=ACTION_DIM, device=device)
    
    try:
        agent.load_checkpoint(CHECKPOINT_PATH)
        agent.epsilon = 0.0  # Turn off exploration for inference
        return agent, device, True
    except FileNotFoundError:
        return None, None, False

def preprocess_for_inference(image, img_size=(128, 128)):
    """Preprocesses an uploaded PIL image for the DQN model."""
    # Convert PIL image to numpy array (RGB)
    img_array = np.array(image.convert('RGB'))
    # Convert to grayscale (as cv2 would: BGR2GRAY but here it's RGB2GRAY)
    img_gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
    
    # Resize
    img_resized = cv2.resize(img_gray, img_size)
    
    # Normalize
    img_normalized = img_resized.astype(np.float32) / 255.0
    
    # Flatten
    state = img_normalized.flatten()
    return state

# --- Main App UI ---
st.title("🧠 Brain Tumor Classification")
st.subheader("Deep Q-Network (DQN) Inference")
st.write("Upload an MRI scan to classify the tumor type using the trained Reinforcement Learning agent.")

# Load agent
agent, device, is_loaded = load_agent()

if not is_loaded:
    st.error(f"⚠️ Model checkpoint not found at `{CHECKPOINT_PATH}`. Please train the model first by running `python -m src.train`.")
else:
    st.success("✅ Model successfully loaded!")

    uploaded_file = st.file_uploader("Choose an MRI image...", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        # Display the uploaded image
        image = Image.open(uploaded_file)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.image(image, caption='Uploaded MRI Scan', use_container_width=True)
            
        with col2:
            st.write("### Analysis")
            with st.spinner("Analyzing scan..."):
                try:
                    # Preprocess
                    state = preprocess_for_inference(image, IMG_SIZE)
                    
                    # Predict
                    action = agent.select_action(state, is_training=False)
                    predicted_class = CLASSES[action]
                    
                    # Get pseudo-confidence (softmax over Q-values)
                    with torch.no_grad():
                        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)
                        q_values = agent.policy_net(state_tensor)
                        probs = torch.nn.functional.softmax(q_values, dim=1).cpu().numpy()[0]
                        confidence = probs[action] * 100
                        
                    # Display Result
                    st.metric(label="Predicted Class", value=predicted_class)
                    st.metric(label="Confidence", value=f"{confidence:.2f}%")
                    
                    # Progress bar for confidence visual
                    st.progress(int(confidence))
                    
                    # Display all Q-values / Probabilities for context
                    st.write("#### Class Probabilities:")
                    for i, cls in enumerate(CLASSES):
                        st.write(f"- **{cls}**: {probs[i]*100:.1f}%")
                        
                except Exception as e:
                    st.error(f"An error occurred during prediction: {e}")
