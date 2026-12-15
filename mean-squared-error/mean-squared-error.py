import numpy as np

def mean_squared_error(y_pred: list, y_true: list) -> float:
    """
    Returns the error as a float.
    """
    # Write code here
    y_pred=np.array(y_pred)
    y_true=np.array(y_true)
    squared_error=np.square(y_pred-y_true)
    return float(np.mean(squared_error))
    pass