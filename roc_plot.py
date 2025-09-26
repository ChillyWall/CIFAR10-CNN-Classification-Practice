import torch
from sklearn.metrics import roc_curve, auc
from sklearn.preprocessing import label_binarize
import matplotlib.pyplot as plt
from model import device
from dataset import class_names, test_loader
import numpy as np
from confusion_matrix import y_trues, model

# 假设有 10 类
n_classes = 10
y_trues_bin = label_binarize(y_trues, classes=list(range(n_classes)))
y_scores = []  # 用 softmax 后的概率

model.eval()
with torch.no_grad():
    for x, _ in test_loader:
        x = x.to(device)
        logits = model(x)
        probs = torch.softmax(logits, dim=1).cpu().numpy()
        y_scores.append(probs)
y_scores = np.vstack(y_scores)

if __name__ == "__main__":
    # 针对每一类画 ROC
    plt.figure()
    for i in range(n_classes):
        fpr, tpr, _ = roc_curve(y_trues_bin[:, i], y_scores[:, i])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f"Class {class_names[i]} (AUC = {roc_auc:.2f})")

    plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve (one-vs-rest)")
    plt.legend(loc="lower right")
    plt.savefig("roc_plot.png", dpi=300)
