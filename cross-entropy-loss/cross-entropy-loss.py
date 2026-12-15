import numpy as np

def cross_entropy_loss(y_true: list[int], y_pred: list[list[float]]) -> float:
    """
    Returns the mean multiclass cross-entropy loss as a Python float.
    """
    # Write code here
    n=len(y_true)
    y_pred=np.array(y_pred)
    correct_prob=y_pred[np.arange(n),y_true]
    loss=-np.log(correct_prob)
    return np.mean(loss)
    pass