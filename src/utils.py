# ==============================
# UTILITIES (Visualization)
# ==============================

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

def plot_confusion_matrix(y_true, y_pred, path="outputs/confusion_matrix.png"):
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure()
    sns.heatmap(cm, annot=True, fmt='d')
    plt.title("Confusion Matrix")
    
    plt.savefig(path)
    plt.close()