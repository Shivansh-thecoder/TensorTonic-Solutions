import numpy as np

def classification_metrics(y_true: list[int], y_pred: list[int], average: str = "micro", pos_label: int = 1) -> dict:
    """
    Returns a dictionary containing accuracy, precision, recall, and f1. Rounding to six decimals is optional.
    """
    # Write code here
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    accuracy = np.mean(y_true == y_pred)

    classes = np.unique(np.concatenate((y_true, y_pred)))

    tp = []
    fp = []
    fn = []
    support = []

    # Calculate one-vs-rest metrics for every class
    for c in classes:
        tp_c = np.sum((y_true == c) & (y_pred == c))
        fp_c = np.sum((y_true != c) & (y_pred == c))
        fn_c = np.sum((y_true == c) & (y_pred != c))

        tp.append(tp_c)
        fp.append(fp_c)
        fn.append(fn_c)
        support.append(np.sum(y_true == c))

    tp = np.array(tp)
    fp = np.array(fp)
    fn = np.array(fn)
    support = np.array(support)

    precision_per_class = np.divide(
        tp, tp + fp,
        out=np.zeros(len(classes), dtype=float),
        where=(tp + fp) != 0
    )

    recall_per_class = np.divide(
        tp, tp + fn,
        out=np.zeros(len(classes), dtype=float),
        where=(tp + fn) != 0
    )

    f1_per_class = np.divide(
        2 * precision_per_class * recall_per_class,
        precision_per_class + recall_per_class,
        out=np.zeros(len(classes), dtype=float),
        where=(precision_per_class + recall_per_class) != 0
    )

    if average == "micro":
        total_tp = np.sum(tp)
        total_fp = np.sum(fp)
        total_fn = np.sum(fn)

        precision = total_tp / (total_tp + total_fp) if total_tp + total_fp else 0.0
        recall = total_tp / (total_tp + total_fn) if total_tp + total_fn else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0.0
        )

    elif average == "macro":
        precision = np.mean(precision_per_class)
        recall = np.mean(recall_per_class)
        f1 = np.mean(f1_per_class)

    elif average == "weighted":
        total_support = np.sum(support)

        precision = np.average(precision_per_class, weights=support) if total_support else 0.0
        recall = np.average(recall_per_class, weights=support) if total_support else 0.0
        f1 = np.average(f1_per_class, weights=support) if total_support else 0.0

    elif average == "binary":
        if pos_label in classes:
            idx = np.where(classes == pos_label)[0][0]
            precision = precision_per_class[idx]
            recall = recall_per_class[idx]
            f1 = f1_per_class[idx]
        else:
            precision = recall = f1 = 0.0

    else:
        raise ValueError("average must be micro, macro, weighted, or binary")

    return {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1)
    }
    pass