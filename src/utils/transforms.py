"""
Normalization transforms for ZipGAN.

Functions for normalizing and denormalizing velocity/scalar fields
during training and inference.
"""

import tensorflow as tf
import numpy as np


def normalize_ds(ds, normalization):
    """
    Normalize dataset based on normalization type.
    
    Supports:
    - variance: Divide by variance
    - velocity_magnitude: Divide by peak velocity magnitude
    - velocity_components: Min-max normalize each component independently
    
    Args:
        ds: Input tensor (2D or 3D boxes)
        normalization: List [type, value1, value2, ...] with normalization parameters
        
    Returns:
        Normalized tensor in range [0, 1]
    """
    normalization_type = normalization[0]
    
    if normalization_type == "variance":
        variance = tf.cast(normalization[1], dtype=tf.float32)
        variance_tensor = tf.math.multiply(tf.ones_like(ds), variance)
        ds_norm = tf.math.divide(ds, variance_tensor)
        
    elif normalization_type == "velocity_magnitude":
        peak_vel_mag = tf.cast(normalization[1], dtype=tf.float32)
        peak_vel_mag_tensor = tf.math.multiply(tf.ones_like(ds), peak_vel_mag)
        ds_norm = tf.math.divide(ds, peak_vel_mag_tensor)
        
    elif normalization_type == "velocity_components":
        min_u_vel = tf.cast(normalization[1], dtype=tf.float32)
        max_u_vel = tf.cast(normalization[2], dtype=tf.float32)
        min_v_vel = tf.cast(normalization[3], dtype=tf.float32)
        max_v_vel = tf.cast(normalization[4], dtype=tf.float32)
        min_w_vel = tf.cast(normalization[5], dtype=tf.float32)
        max_w_vel = tf.cast(normalization[6], dtype=tf.float32)
        
        if len(normalization) > 7:
            min_ps = tf.cast(normalization[7], dtype=tf.float32)
            max_ps = tf.cast(normalization[8], dtype=tf.float32)
            
        if len(tf.shape(ds)) == 4:  # 2D boxes
            ds_norm = _normalize_2d(ds, min_u_vel, max_u_vel, min_v_vel, max_v_vel, 
                                   min_w_vel, max_w_vel, normalization)
        else:  # 3D boxes
            ds_norm = _normalize_3d(ds, min_u_vel, max_u_vel, min_v_vel, max_v_vel,
                                   min_w_vel, max_w_vel, normalization)
    else:
        raise ValueError(f"Normalization type {normalization_type} invalid!")
        
    return ds_norm


def _normalize_2d(ds, min_u, max_u, min_v, max_v, min_w, max_w, normalization):
    """Normalize 2D data."""
    num_boxes = tf.shape(ds)[0]
    x_box = tf.shape(ds)[1]
    y_box = tf.shape(ds)[2]
    
    ds_u = tf.cast(tf.slice(ds, [0, 0, 0, 0], [num_boxes, x_box, y_box, 1]), dtype=tf.float32)
    ds_v = tf.cast(tf.slice(ds, [0, 0, 0, 1], [num_boxes, x_box, y_box, 1]), dtype=tf.float32)
    ds_w = tf.cast(tf.slice(ds, [0, 0, 0, 2], [num_boxes, x_box, y_box, 1]), dtype=tf.float32)
    
    ds_u = _minmax_normalize(ds_u, min_u, max_u)
    ds_v = _minmax_normalize(ds_v, min_v, max_v)
    ds_w = _minmax_normalize(ds_w, min_w, max_w)
    
    if len(normalization) > 7:
        min_ps = tf.cast(normalization[7], dtype=tf.float32)
        max_ps = tf.cast(normalization[8], dtype=tf.float32)
        ds_ps = tf.cast(tf.slice(ds, [0, 0, 0, 3], [num_boxes, x_box, y_box, 1]), dtype=tf.float32)
        ds_ps = _minmax_normalize(ds_ps, min_ps, max_ps)
        return tf.concat([ds_u, ds_v, ds_w, ds_ps], axis=3)
    
    return tf.concat([ds_u, ds_v, ds_w], axis=3)


def _normalize_3d(ds, min_u, max_u, min_v, max_v, min_w, max_w, normalization):
    """Normalize 3D data."""
    num_boxes = tf.shape(ds)[0]
    x_box = tf.shape(ds)[1]
    y_box = tf.shape(ds)[2]
    z_box = tf.shape(ds)[3]
    
    ds_u = tf.cast(tf.slice(ds, [0, 0, 0, 0, 0], [num_boxes, x_box, y_box, z_box, 1]), dtype=tf.float32)
    ds_v = tf.cast(tf.slice(ds, [0, 0, 0, 0, 1], [num_boxes, x_box, y_box, z_box, 1]), dtype=tf.float32)
    ds_w = tf.cast(tf.slice(ds, [0, 0, 0, 0, 2], [num_boxes, x_box, y_box, z_box, 1]), dtype=tf.float32)
    
    ds_u = _minmax_normalize(ds_u, min_u, max_u)
    ds_v = _minmax_normalize(ds_v, min_v, max_v)
    ds_w = _minmax_normalize(ds_w, min_w, max_w)
    
    if len(normalization) > 7:
        min_ps = tf.cast(normalization[7], dtype=tf.float32)
        max_ps = tf.cast(normalization[8], dtype=tf.float32)
        ds_ps = tf.cast(tf.slice(ds, [0, 0, 0, 0, 3], [num_boxes, x_box, y_box, z_box, 1]), dtype=tf.float32)
        ds_ps = _minmax_normalize(ds_ps, min_ps, max_ps)
        return tf.concat([ds_u, ds_v, ds_w, ds_ps], axis=4)
    
    return tf.concat([ds_u, ds_v, ds_w], axis=4)


def _minmax_normalize(data, min_val, max_val):
    """Apply min-max normalization: (data - min) / (max - min)."""
    min_tensor = tf.math.scalar_mul(min_val, tf.ones_like(data))
    max_tensor = tf.math.scalar_mul(max_val, tf.ones_like(data))
    return tf.math.divide(
        tf.math.subtract(data, min_tensor),
        tf.math.subtract(max_tensor, min_tensor)
    )


def denormalize_ds(ds, normalization):
    """
    Denormalize dataset back to original scale.
    
    Args:
        ds: Normalized input tensor
        normalization: Normalization parameters
        
    Returns:
        Denormalized tensor
    """
    normalization_type = normalization[0]
    
    if normalization_type == "variance":
        variance = tf.cast(normalization[1], dtype=tf.float32)
        variance_tensor = tf.math.multiply(tf.ones_like(ds), variance)
        ds_denorm = tf.math.multiply(ds, variance_tensor)
        
    elif normalization_type == "velocity_magnitude":
        peak_vel_mag = tf.cast(normalization[1], dtype=tf.float32)
        peak_vel_mag_tensor = tf.math.multiply(tf.ones_like(ds), peak_vel_mag)
        ds_denorm = tf.math.multiply(ds, peak_vel_mag_tensor)
        
    elif normalization_type == "velocity_components":
        min_u_vel = tf.cast(normalization[1], dtype=tf.float32)
        max_u_vel = tf.cast(normalization[2], dtype=tf.float32)
        min_v_vel = tf.cast(normalization[3], dtype=tf.float32)
        max_v_vel = tf.cast(normalization[4], dtype=tf.float32)
        min_w_vel = tf.cast(normalization[5], dtype=tf.float32)
        max_w_vel = tf.cast(normalization[6], dtype=tf.float32)
        
        if len(tf.shape(ds)) == 4:  # 2D
            ds_denorm = _denormalize_2d(ds, min_u_vel, max_u_vel, min_v_vel, max_v_vel,
                                       min_w_vel, max_w_vel, normalization)
        else:  # 3D
            ds_denorm = _denormalize_3d(ds, min_u_vel, max_u_vel, min_v_vel, max_v_vel,
                                       min_w_vel, max_w_vel, normalization)
    else:
        raise ValueError(f"Normalization type {normalization_type} invalid!")
        
    return ds_denorm


def _denormalize_2d(ds, min_u, max_u, min_v, max_v, min_w, max_w, normalization):
    """Denormalize 2D data."""
    num_boxes = tf.shape(ds)[0]
    x_box = tf.shape(ds)[1]
    y_box = tf.shape(ds)[2]
    
    ds_u = tf.cast(tf.slice(ds, [0, 0, 0, 0], [num_boxes, x_box, y_box, 1]), dtype=tf.float32)
    ds_v = tf.cast(tf.slice(ds, [0, 0, 0, 1], [num_boxes, x_box, y_box, 1]), dtype=tf.float32)
    ds_w = tf.cast(tf.slice(ds, [0, 0, 0, 2], [num_boxes, x_box, y_box, 1]), dtype=tf.float32)
    
    ds_u = _minmax_denormalize(ds_u, min_u, max_u)
    ds_v = _minmax_denormalize(ds_v, min_v, max_v)
    ds_w = _minmax_denormalize(ds_w, min_w, max_w)
    
    if len(normalization) > 7:
        min_ps = tf.cast(normalization[7], dtype=tf.float32)
        max_ps = tf.cast(normalization[8], dtype=tf.float32)
        ds_ps = tf.cast(tf.slice(ds, [0, 0, 0, 3], [num_boxes, x_box, y_box, 1]), dtype=tf.float32)
        ds_ps = _minmax_denormalize(ds_ps, min_ps, max_ps)
        return tf.concat([ds_u, ds_v, ds_w, ds_ps], axis=3)
    
    return tf.concat([ds_u, ds_v, ds_w], axis=3)


def _denormalize_3d(ds, min_u, max_u, min_v, max_v, min_w, max_w, normalization):
    """Denormalize 3D data."""
    num_boxes = tf.shape(ds)[0]
    x_box = tf.shape(ds)[1]
    y_box = tf.shape(ds)[2]
    z_box = tf.shape(ds)[3]
    
    ds_u = tf.cast(tf.slice(ds, [0, 0, 0, 0, 0], [num_boxes, x_box, y_box, z_box, 1]), dtype=tf.float32)
    ds_v = tf.cast(tf.slice(ds, [0, 0, 0, 0, 1], [num_boxes, x_box, y_box, z_box, 1]), dtype=tf.float32)
    ds_w = tf.cast(tf.slice(ds, [0, 0, 0, 0, 2], [num_boxes, x_box, y_box, z_box, 1]), dtype=tf.float32)
    
    ds_u = _minmax_denormalize(ds_u, min_u, max_u)
    ds_v = _minmax_denormalize(ds_v, min_v, max_v)
    ds_w = _minmax_denormalize(ds_w, min_w, max_w)
    
    if len(normalization) > 7:
        min_ps = tf.cast(normalization[7], dtype=tf.float32)
        max_ps = tf.cast(normalization[8], dtype=tf.float32)
        ds_ps = tf.cast(tf.slice(ds, [0, 0, 0, 0, 3], [num_boxes, x_box, y_box, z_box, 1]), dtype=tf.float32)
        ds_ps = _minmax_denormalize(ds_ps, min_ps, max_ps)
        return tf.concat([ds_u, ds_v, ds_w, ds_ps], axis=4)
    
    return tf.concat([ds_u, ds_v, ds_w], axis=4)


def _minmax_denormalize(data, min_val, max_val):
    """Inverse min-max normalization: data * (max - min) + min."""
    min_tensor = tf.math.scalar_mul(min_val, tf.ones_like(data))
    max_tensor = tf.math.scalar_mul(max_val, tf.ones_like(data))
    return tf.math.add(
        tf.math.multiply(data, tf.math.subtract(max_tensor, min_tensor)),
        min_tensor
    )
