import numpy as np

def linear_regression_closed_form(X: list, y: list) -> list:
    """
    Returns the optimal weight vector as a list.
    """
    # Write code here
    X = np.array(X, dtype=float)
    y = np.array(y, dtype=float)

    # Calculate X transpose
    XT = X.T

    # Calculate optimal weights
    w = np.linalg.pinv(XT @ X) @ XT @ y

    return w.tolist()
    pass