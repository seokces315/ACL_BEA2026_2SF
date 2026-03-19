from sklearn.metrics import root_mean_squared_error
from scipy.stats import pearsonr


# Wrapping class for train statistics
def create_compute_metrics(train_mean, train_std):
    # Metric function used by HuggingFace Trainer
    def compute_metrics(eval_pred):
        # Unpacking predictions and labels
        preds, labels = eval_pred

        # Flatten to 1D arrays
        preds = preds.flatten()
        labels = labels.flatten()

        # Inverse normalization
        preds = preds * train_std + train_mean
        labels = labels * train_std + train_mean

        # Metrics
        rmse = root_mean_squared_error(labels, preds)
        pearson, _ = pearsonr(labels, preds)

        # Return evaluation metrics dictionary
        return {"rmse": rmse, "pearson": pearson}

    return compute_metrics


# Metric function used by HuggingFace Trainer
def compute_metrics(eval_pred):
    # Unpacking predictions and labels
    preds, labels = eval_pred

    if isinstance(preds, tuple):
        preds = preds[0]

    # Flatten to 1D arrays
    preds = preds.flatten()
    labels = labels.flatten()

    # Metrics
    rmse = root_mean_squared_error(labels, preds)
    pearson, _ = pearsonr(labels, preds)

    # Return evaluation metrics dictionary
    return {"rmse": rmse, "pearson": pearson}
