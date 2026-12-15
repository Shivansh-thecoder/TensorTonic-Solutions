import numpy as np

def confusion_matrix_norm(y_true: list, y_pred: list, num_classes: int | None = None, normalize: str = "none") -> np.ndarray:
    """
    Returns the confusion matrix as a NumPy array.
    """
    # Write code here
    y_true = np.array(y_true,dtype=int)
    y_pred = np.array(y_pred,dtype=int)

    if num_classes is None:
        num_classes = int(max(np.max(y_true), np.max(y_pred))) + 1

    # Create K x K matrix filled with zeros
    cm = np.zeros((num_classes, num_classes), dtype=float)

    # Count actual vs predicted combinations
    np.add.at(cm, (y_true, y_pred), 1)

    if normalize == "none":
        return cm

    elif normalize == "true":
        row_sums = cm.sum(axis=1, keepdims=True)
        return np.divide(
            cm, row_sums,
            out=np.zeros_like(cm),
            where=row_sums != 0
        )

    elif normalize == "pred":
        col_sums = cm.sum(axis=0, keepdims=True)
        return np.divide(
            cm, col_sums,
            out=np.zeros_like(cm),
            where=col_sums != 0
        )

    elif normalize == "all":
        total = cm.sum()
        return cm / total if total != 0 else cm

    else:
        raise ValueError("Invalid normalization mode")
    pass