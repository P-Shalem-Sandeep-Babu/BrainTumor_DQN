import os
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
import pandas as pd
from .visualize import plot_confusion_matrix

def evaluate_model(y_true, y_pred, classes, save_dir="reports"):
    """Computes evaluation metrics and saves reports."""
    os.makedirs(save_dir, exist_ok=True)
    
    acc = accuracy_score(y_true, y_pred)
    # Use macro average to treat all classes equally
    precision = precision_score(y_true, y_pred, average='macro', zero_division=0)
    recall = recall_score(y_true, y_pred, average='macro', zero_division=0)
    f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
    
    report_str = classification_report(y_true, y_pred, target_names=classes, zero_division=0)
    
    print("\n--- Evaluation Results ---")
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 Score:  {f1:.4f}")
    print("\nClassification Report:\n", report_str)
    
    # Save report to text file
    with open(os.path.join(save_dir, "classification_report.txt"), "w") as f:
        f.write(f"Accuracy:  {acc:.4f}\n")
        f.write(f"Precision: {precision:.4f}\n")
        f.write(f"Recall:    {recall:.4f}\n")
        f.write(f"F1 Score:  {f1:.4f}\n\n")
        f.write("Classification Report:\n")
        f.write(report_str)
        
    # Generate and save confusion matrix
    plot_confusion_matrix(y_true, y_pred, classes)
    
    return acc, precision, recall, f1
