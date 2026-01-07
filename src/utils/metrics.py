"""
Evaluation metrics for ZipGAN.
"""

import tensorflow as tf
from .transforms import normalize_ds


def resolve(model, lr_batch):
    """Run inference on a batch."""
    return model(lr_batch)


def psnr(x1, x2):
    """
    Compute Peak Signal-to-Noise Ratio.
    
    Args:
        x1: First tensor
        x2: Second tensor
        
    Returns:
        PSNR value
    """
    return tf.image.psnr(x1, x2, max_val=1.0)


def PSNR(y_true, y_pred):
    """
    Keras-compatible PSNR metric.
    
    PSNR = 20 * log10(MAX_I) - 10 * log10(MSE)
    For normalized input [-1, 1], MAX_I = 1.
    
    Args:
        y_true: Ground truth tensor
        y_pred: Predicted tensor
        
    Returns:
        PSNR value
    """
    mse = tf.reduce_mean(tf.square(y_pred - y_true))
    return -10.0 * tf.math.log(mse) / tf.math.log(10.0)


def evaluate_psnr(model, dataset, normalization):
    """
    Compute mean PSNR on validation dataset.
    
    Args:
        model: Generator model
        dataset: Validation dataset
        normalization: Normalization parameters
        
    Returns:
        Mean PSNR value
    """
    psnr_values = []
    for lr, hr in dataset:
        lr = normalize_ds(lr, normalization)
        hr = normalize_ds(hr, normalization)
        
        sr = resolve(model, lr)
        psnr_value = psnr(hr, sr)[0]
        psnr_values.append(psnr_value)
        
    return tf.reduce_mean(psnr_values)


def evaluate_ssim(model, dataset, normalization):
    """
    Compute mean SSIM on validation dataset.
    
    Args:
        model: Generator model
        dataset: Validation dataset
        normalization: Normalization parameters
        
    Returns:
        Mean SSIM value
    """
    ssim_values = []
    for lr, hr in dataset:
        lr = normalize_ds(lr, normalization)
        hr = normalize_ds(hr, normalization)
        
        sr = resolve(model, lr)
        ssim_value = tf.image.ssim(hr, sr, max_val=1.0)[0]
        ssim_values.append(ssim_value)
        
    return tf.reduce_mean(ssim_values)


def evaluate_mae(model, dataset, normalization):
    """
    Compute Mean Absolute Error on validation dataset.
    
    Args:
        model: Generator model
        dataset: Validation dataset
        normalization: Normalization parameters
        
    Returns:
        Mean MAE value
    """
    mae_values = []
    for lr, hr in dataset:
        lr = normalize_ds(lr, normalization)
        hr = normalize_ds(hr, normalization)
        
        sr = resolve(model, lr)
        mae_value = tf.reduce_mean(tf.abs(hr - sr))
        mae_values.append(mae_value)
        
    return tf.reduce_mean(mae_values)


def evaluate_mse(model, dataset, normalization):
    """
    Compute Mean Squared Error on validation dataset.
    
    Args:
        model: Generator model
        dataset: Validation dataset
        normalization: Normalization parameters
        
    Returns:
        Mean MSE value
    """
    mse_values = []
    for lr, hr in dataset:
        lr = normalize_ds(lr, normalization)
        hr = normalize_ds(hr, normalization)
        
        sr = resolve(model, lr)
        mse_value = tf.reduce_mean(tf.square(hr - sr))
        mse_values.append(mse_value)
        
    return tf.reduce_mean(mse_values)


def evaluate_srt(model, dataset, normalization, loss):
    """
    Compute Strain-Rate Tensor loss on validation dataset.
    
    Args:
        model: Generator model
        dataset: Validation dataset
        normalization: Normalization parameters
        loss: Loss function
        
    Returns:
        Mean SRT loss value
    """
    from .gradients import strain_rate_tensor
    
    srt_values = []
    for lr, hr in dataset:
        lr = normalize_ds(lr, normalization)
        hr = normalize_ds(hr, normalization)
        
        sr = resolve(model, lr)
        srt_hr = strain_rate_tensor(hr)
        srt_sr = strain_rate_tensor(sr)
        
        srt_value = loss(srt_hr, srt_sr)
        srt_values.append(srt_value)
        
    return tf.reduce_mean(srt_values)
