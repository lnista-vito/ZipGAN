"""
Discriminator Model for ZipGAN.

The discriminator distinguishes between original DNS fields and reconstructed
(decoded) fields from the generator. It provides:
1. Adversarial training signal to improve reconstruction quality
2. Quality score (Qs) to evaluate decoded fields without original DNS reference

Architecture:
    - Progressive downsampling via strided convolutions
    - BatchNorm for training stability  
    - Outputs logits (use with sigmoid for probability/quality score)

Example:
    >>> discriminator = discriminator_tsrgan3D(num_filters=64, channels=3)
    >>> dns_field = tf.random.normal([1, 64, 64, 64, 3])
    >>> logits = discriminator(dns_field)  # Quality score / real-fake logits

References:
    - Nista et al., "ZipGAN: SR-GAN Framework for Data Compression of DNS"
      https://arxiv.org/abs/2412.14150
"""

import tensorflow as tf
from tensorflow.keras.layers import (
    Conv3D, Dense, Input, LeakyReLU, BatchNormalization, Dropout
)
from tensorflow.keras.models import Model


def discriminator_block(x_in, num_filters, strides=1, batchnorm=True, name=None):
    """
    Discriminator convolutional block.
    
    Args:
        x_in: Input tensor
        num_filters: Number of filters
        strides: Convolution stride (default: 1)
        batchnorm: Whether to apply batch normalization (default: True)
        name: Layer name
        
    Returns:
        Output tensor
    """
    x = Conv3D(
        filters=num_filters, 
        kernel_size=3, 
        strides=strides, 
        padding='same', 
        name=name
    )(x_in)
    x = LeakyReLU(alpha=0.2)(x)
    if batchnorm:
        x = BatchNormalization(momentum=0.8)(x)
    return x


def discriminator_tsrgan3D(num_filters=64, channels=3):
    """
    TSRGAN 3D Discriminator (PatchGAN style).
    
    Takes high-resolution data and outputs a scalar indicating
    whether the input is real or generated.
    
    Args:
        num_filters: Base number of filters (default: 64)
        channels: Number of input channels (default: 3 for u,v,w velocity)
        
    Returns:
        Keras Model: Discriminator model
    """
    img = Input(shape=(None, None, None, channels))

    # Downsampling blocks
    x = discriminator_block(img, num_filters, batchnorm=False, name='conv0_0')
    x = discriminator_block(x, num_filters, strides=2, name='conv0_1')

    x = discriminator_block(x, num_filters * 2, name='conv1_0')
    x = discriminator_block(x, num_filters * 2, strides=2, name='conv1_1')

    x = discriminator_block(x, num_filters * 4, name='conv2_0')
    x = discriminator_block(x, num_filters * 4, strides=2, name='conv2_1')

    x = discriminator_block(x, num_filters * 8, name='conv3_0')
    x = discriminator_block(x, num_filters * 8, strides=2, name='conv3_1')

    # Dense layers
    x = Dense(num_filters * 16)(x)
    x = LeakyReLU(alpha=0.2)(x)
    x = Dropout(0.4)(x)
    
    # Output layer (probability real/fake)
    out = Dense(units=1, name='linear2', dtype='float32')(x)

    return Model(img, out, name="discriminator_tsrgan3D")
