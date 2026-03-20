import torch.nn as nn


def metric(pred, true):
    """Calculate metrics for soft sensor"""
    mae = (abs(pred - true)).mean()
    mse = ((pred - true) ** 2).mean()
    rmse = mse ** 0.5
    mape = (abs((pred - true) / true)).mean() * 100
    mspe = ((pred - true) / true ** 2).mean() * 100
    return mae, mse, rmse, mape, mspe
