import numpy as np

def softmax(x: list) -> np.ndarray:
    """
    Returns stable softmax probabilities as a NumPy array matching the shape of x.
    """
    max_val=np.max(x)
    numerator=np.exp(x-max_val)
    denominator=np.sum(numerator,axis=-1,keepdims=True)
    return (numerator/denominator)
    pass