"""
Gradient computation utilities for ZipGAN.

Provides functions for computing spatial gradients and strain-rate tensors,
used for physics-informed losses (continuity constraint).

Two implementations are provided:
    - ``tf_grad*``: Pure TensorFlow ops (use in @tf.function / training)
    - ``grad*``: NumPy-based (use in evaluation / post-processing)

Note:
    The TF versions use central differences with REFLECT padding for edges.
    For incompressible flow: div(u) = du/dx + dv/dy + dw/dz = 0
"""

import numpy as np
import tensorflow as tf


# =============================================================================
# Pure TensorFlow gradient functions (for use in tf.function/graph mode)
# =============================================================================

def tf_grad1(tensor):
    """
    Compute gradient along axis 1 (x dimension) using TensorFlow ops.
    Uses central differences with edge handling.
    """
    # Central differences for interior points
    # Forward/backward differences for edges
    padded = tf.pad(tensor, [[0, 0], [1, 1], [0, 0], [0, 0], [0, 0]], mode='REFLECT')
    grad = (padded[:, 2:, :, :, :] - padded[:, :-2, :, :, :]) / 2.0
    return grad


def tf_grad2(tensor):
    """
    Compute gradient along axis 2 (y dimension) using TensorFlow ops.
    """
    padded = tf.pad(tensor, [[0, 0], [0, 0], [1, 1], [0, 0], [0, 0]], mode='REFLECT')
    grad = (padded[:, :, 2:, :, :] - padded[:, :, :-2, :, :]) / 2.0
    return grad


def tf_grad3(tensor):
    """
    Compute gradient along axis 3 (z dimension) using TensorFlow ops.
    """
    padded = tf.pad(tensor, [[0, 0], [0, 0], [0, 0], [1, 1], [0, 0]], mode='REFLECT')
    grad = (padded[:, :, :, 2:, :] - padded[:, :, :, :-2, :]) / 2.0
    return grad


# =============================================================================
# NumPy gradient functions (for evaluation/non-graph mode)
# =============================================================================

def grad0(matrix):
    """Compute gradient along axis 0 (batch dimension)."""
    return np.gradient(matrix, axis=0, edge_order=2)


def grad1(matrix):
    """Compute gradient along axis 1 (x dimension)."""
    return np.gradient(matrix, axis=1, edge_order=2)


def grad2(matrix):
    """Compute gradient along axis 2 (y dimension)."""
    return np.gradient(matrix, axis=2, edge_order=2)


def grad3(matrix):
    """Compute gradient along axis 3 (z dimension)."""
    return np.gradient(matrix, axis=3, edge_order=2)


def strain_rate_tensor(box):
    """
    Compute the Strain-Rate Tensor.
    
    Returns a 3x3 tensor of velocity gradients:
    [[du/dx, dv/dx, dw/dx],
     [du/dy, dv/dy, dw/dy],
     [du/dz, dv/dz, dw/dz]]
    
    Args:
        box: Input tensor of shape [batch, x, y, z, channels]
             where channels = [u, v, w] velocity components
             
    Returns:
        3x3 list of gradient tensors
    """
    num_boxes = tf.shape(box)[0]
    x_box = tf.shape(box)[1]
    y_box = tf.shape(box)[2]
    z_box = tf.shape(box)[3]
    
    # Extract velocity components
    sr_u = tf.cast(
        tf.slice(box, [0, 0, 0, 0, 0], [num_boxes, x_box, y_box, z_box, 1]), 
        dtype=tf.float32
    ).numpy()
    sr_v = tf.cast(
        tf.slice(box, [0, 0, 0, 0, 1], [num_boxes, x_box, y_box, z_box, 1]), 
        dtype=tf.float32
    ).numpy()
    sr_w = tf.cast(
        tf.slice(box, [0, 0, 0, 0, 2], [num_boxes, x_box, y_box, z_box, 1]), 
        dtype=tf.float32
    ).numpy()
    
    # Compute gradients of each component
    sr_u_dx = tf.cast(grad1(sr_u), dtype=tf.float32)
    sr_v_dx = tf.cast(grad2(sr_u), dtype=tf.float32)
    sr_w_dx = tf.cast(grad3(sr_u), dtype=tf.float32)

    sr_u_dy = tf.cast(grad1(sr_v), dtype=tf.float32)
    sr_v_dy = tf.cast(grad2(sr_v), dtype=tf.float32)
    sr_w_dy = tf.cast(grad3(sr_v), dtype=tf.float32)

    sr_u_dz = tf.cast(grad1(sr_w), dtype=tf.float32)
    sr_v_dz = tf.cast(grad2(sr_w), dtype=tf.float32)
    sr_w_dz = tf.cast(grad3(sr_w), dtype=tf.float32)
    
    # Assemble strain-rate tensor
    strain_tensor = [
        [sr_u_dx, sr_v_dx, sr_w_dx],
        [sr_u_dy, sr_v_dy, sr_w_dy],
        [sr_u_dz, sr_v_dz, sr_w_dz]
    ]
    
    return strain_tensor


def divergence(velocity_field):
    """
    Compute divergence of velocity field (du/dx + dv/dy + dw/dz).
    
    For incompressible flow, divergence should be zero.
    
    Args:
        velocity_field: Tensor of shape [batch, x, y, z, 3]
        
    Returns:
        Divergence scalar field
    """
    num_boxes = tf.shape(velocity_field)[0]
    x_box = tf.shape(velocity_field)[1]
    y_box = tf.shape(velocity_field)[2]
    z_box = tf.shape(velocity_field)[3]
    
    u = tf.cast(
        tf.slice(velocity_field, [0, 0, 0, 0, 0], [num_boxes, x_box, y_box, z_box, 1]), 
        dtype=tf.float32
    ).numpy()
    v = tf.cast(
        tf.slice(velocity_field, [0, 0, 0, 0, 1], [num_boxes, x_box, y_box, z_box, 1]), 
        dtype=tf.float32
    ).numpy()
    w = tf.cast(
        tf.slice(velocity_field, [0, 0, 0, 0, 2], [num_boxes, x_box, y_box, z_box, 1]), 
        dtype=tf.float32
    ).numpy()
    
    du_dx = tf.cast(grad1(u), dtype=tf.float32)
    dv_dy = tf.cast(grad2(v), dtype=tf.float32)
    dw_dz = tf.cast(grad3(w), dtype=tf.float32)
    
    return du_dx + dv_dy + dw_dz
