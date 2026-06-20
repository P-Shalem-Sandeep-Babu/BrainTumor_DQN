# Brain Tumor Classification Using Reinforcement Learning

This project treats Brain Tumor classification from MRI scans as a Reinforcement Learning problem using a **Deep Q-Network (DQN)**. The implementation strictly avoids Convolutional Neural Networks (CNNs), Vision Transformers, and Transfer Learning, relying solely on fully connected layers and reinforcement learning principles.

## Features
- **Custom Gymnasium Environment**: Treats the dataset as an RL environment where the agent predicts a class and receives a reward (+10 correct, -10 wrong).
- **From-Scratch DQN Implementation**: Includes Experience Replay, Epsilon-Greedy Exploration, Target Network, and Bellman Equation updates.
- **Pure PyTorch Fully Connected Architecture**: Flattens images and processes them via deep dense layers.
- **Extensive Metrics & Visualizations**: Automatically plots reward curves, loss curves, accuracy, epsilon decay, and confusion matrices.

## Setup Instructions

1. **Install Dependencies**
   Ensure you have Python 3.8+ installed, then run:
   ```bash
   pip install -r requirements.txt
   ```

2. **Download the Dataset**
   Download the dataset from [Kaggle](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) and extract it into the `dataset/` directory.
   The structure should look like:
   ```
   BrainTumor_DQN/
   └── dataset/
       ├── Training/
       │   ├── glioma/
       │   ├── meningioma/
       │   ├── notumor/
       │   └── pituitary/
       └── Testing/
           ├── glioma/
           ├── meningioma/
           ├── notumor/
           └── pituitary/
   ```

## Usage

**Note:** Ensure your current working directory is the root of the project `BrainTumor_DQN/` when running the scripts.

### Training the Agent
To start training the DQN agent on the Training dataset:

```bash
python -m src.train --dataset_dir Dataset/Training --epochs 10 --batch_size 64
```
- The model checkpoints (`best_model.pth`, `latest_model.pth`) will be saved in the `checkpoints/` folder.
- Training graphs (Loss, Reward, Epsilon, Accuracy) will be saved in the `graphs/` folder.

### Testing the Agent
To evaluate the trained model on the Testing dataset:

```bash
python -m src.test --dataset_dir dataset/Testing --checkpoint_path checkpoints/best_model.pth
```
- Evaluation metrics (Accuracy, Precision, Recall, F1) and the Classification Report will be saved in the `reports/` folder.
- The Confusion Matrix will be saved in the `confusion_matrix/` folder.
- Individual image predictions with confidence scores and rewards will be saved as a CSV in `outputs/predictions.csv`.

### Using the Web UI (Streamlit)
To interactively upload MRI scans and see predictions in real-time using a web interface:
```bash
streamlit run app.py
```
This will open a browser window where you can upload an image and let the trained DQN agent classify it.
