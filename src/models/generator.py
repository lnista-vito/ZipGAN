"""
Generator (Decoder) Model for ZipGAN.

The generator acts as a **decoder** that reconstructs full-resolution DNS fields
from compressed (filtered + downsampled) representations. This enables high
compression ratios (up to 512x) for storing/transferring large DNS datasets.

Compression workflow:
    1. Encode: Original DNS → box filter + downsample → compressed file (small)
    2. Decode: Compressed file → ZipGAN Generator → reconstructed DNS

Architecture:
    - Uses RRDB (Residual-in-Residual Dense Blocks) for feature extraction
    - Upsampling via 3D nearest-neighbor interpolation + convolution
    - Output activation: tanh (outputs in range [-1, 1])

Example:
    >>> generator = generator_tsrgan3D(num_filters=64, channels=3, upfactor=4)
    >>> compressed = tf.random.normal([1, 16, 16, 16, 3])  # Compressed input
    >>> reconstructed = generator(compressed)  # Shape: [1, 64, 64, 64, 3]

References:
    - Nista et al., "ZipGAN: SR-GAN Framework for Data Compression of DNS"
      https://arxiv.org/abs/2412.14150
    - ESRGAN: https://arxiv.org/abs/1809.00219
"""

import tensorflow as tf
from tensorflow.keras.layers import (
    UpSampling3D, Add, Conv3D, Input, LeakyReLU, 
    Concatenate, Lambda, Activation
)
from tensorflow.keras.models import Model


def dense_block(input, num_filters: int = 64):
    """
    Residual Dense Block (RDB).
    
    Implements dense connections where each conv layer receives features
    from all preceding layers. Uses residual scaling (beta=0.2) for 
    stable training of deep networks.
    
    Architecture:
        input -> Conv+LReLU -> concat(input, x1)
              -> Conv+LReLU -> concat(input, x1, x2)
              -> ... (5 conv layers total)
              -> scale by 0.2 -> add to input
    
    Args:
        input: Input tensor of shape [batch, x, y, z, channels]
        num_filters: Number of conv filters (default: 64)
        
    Returns:
        Output tensor with same shape as input
    """
    x1 = Conv3D(num_filters, kernel_size=3, strides=1, padding='same', use_bias=True)(input)
    x1 = LeakyReLU(0.2)(x1)
    x1 = Concatenate()([input, x1])

    x2 = Conv3D(num_filters, kernel_size=3, strides=1, padding='same', use_bias=True)(x1)
    x2 = LeakyReLU(0.2)(x2)
    x2 = Concatenate()([input, x1, x2])

    x3 = Conv3D(num_filters, kernel_size=3, strides=1, padding='same', use_bias=True)(x2)
    x3 = LeakyReLU(0.2)(x3)
    x3 = Concatenate()([input, x1, x2, x3])

    x4 = Conv3D(num_filters, kernel_size=3, strides=1, padding='same', use_bias=True)(x3)
    x4 = LeakyReLU(0.2)(x4)
    x4 = Concatenate()([input, x1, x2, x3, x4])

    x5 = Conv3D(num_filters, kernel_size=3, strides=1, padding='same', use_bias=True)(x4)
    x5 = Lambda(lambda x: x * 0.2)(x5)  # Residual scaling with beta=0.2
    
    x = Add()([x5, input])
    return x


def RRDB(input, num_filters=64):
    """
    Residual in Residual Dense Block.
    
    Stacks 3 dense blocks with residual scaling for deeper feature extraction.
    
    Args:
        input: Input tensor
        num_filters: Number of filters for convolutions
        
    Returns:
        Output tensor with residual connection
    """
    x = dense_block(input, num_filters)
    x = dense_block(x, num_filters)
    x = dense_block(x, num_filters)
    x = Lambda(lambda x: x * 0.2)(x)  # Residual scaling with beta=0.2
    out = Add()([x, input])
    return out


def upsample(x_in, num_filters=64):
    """
    Upsampling block using 3D upsampling followed by convolution.
    
    Args:
        x_in: Input tensor
        num_filters: Number of filters
        
    Returns:
        Upsampled tensor (2x in each spatial dimension)
    """
    x = UpSampling3D(size=2)(x_in)
    x = Conv3D(filters=num_filters, kernel_size=3, strides=1, padding='same')(x)
    x = LeakyReLU(0.2)(x)
    return x


def generator_tsrgan3D(num_filters=64, channels=3, upfactor=4):
    """
    TSRGAN 3D Generator.
    
    Takes low-resolution input and generates high-resolution output
    using RRDB blocks and upsampling layers.
    
    Args:
        num_filters: Base number of filters (default: 64)
        channels: Number of input/output channels (default: 3 for u,v,w velocity)
        upfactor: Upsampling factor (default: 4, achieved via 2x upsampling twice)
        
    Returns:
        Keras Model: Generator model
    """
    lr_inputs = Input(shape=(None, None, None, channels))

    # Pre-residual block
    x_start = Conv3D(
        filters=num_filters, 
        data_format="channels_last", 
        kernel_size=3, 
        strides=1, 
        padding='same', 
        name="conv3D_1"
    )(lr_inputs)
    x_start = LeakyReLU(0.2)(x_start)

    # Residual-in-Residual Dense Block
    x = RRDB(x_start, num_filters)

    # Post-residual block
    x = Conv3D(
        filters=num_filters, 
        kernel_size=3, 
        strides=1, 
        padding='same', 
        name="conv3D_afterRRDB"
    )(x)
    x = Lambda(lambda x: x * 0.2)(x)
    x = Add()([x, x_start])

    # Upsampling layers (2x2 = 4x total upsampling)
    x = upsample(x, num_filters=64)
    x = upsample(x, num_filters=64)

    # Final convolutional layers
    x = Conv3D(
        filters=num_filters, 
        kernel_size=3, 
        strides=1, 
        padding='same', 
        name="conv3D_Final"
    )(x)
    x = LeakyReLU(0.2)(x)

    x = Conv3D(filters=channels, kernel_size=9, strides=1, padding='same')(x)
    hr_output = Activation(activation='tanh', dtype='float32')(x)

    return Model(lr_inputs, hr_output, name="generator_tsrgan3D")
