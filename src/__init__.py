"""
ZipGAN - GAN-based Data Compression for DNS Turbulence Data

A deep learning framework for compressing and decompressing 3D Direct Numerical
Simulation (DNS) datasets of turbulent flows. Achieves compression ratios up to
512x while preserving fine-scale turbulence features.

Workflow:
    1. Encode: Original DNS → box filter + downsample → compressed file
    2. Decode: Compressed file → ZipGAN Generator → reconstructed DNS

Quick Start:
    >>> from src.models import generator_tsrgan3D, discriminator_tsrgan3D
    >>> from src.data import Flow, load_or_compute_norm
    >>> from src.training import TsrganGeneratorTrainer, get_loss_function
    >>> 
    >>> # Create decoder model
    >>> generator = generator_tsrgan3D(num_filters=64, channels=3, upfactor=4)
    >>> 
    >>> # Load paired compressed/original data
    >>> flow = Flow(dns_dir='...', les_dir='...', vars_h5=['u','v','w'], Delta=4)
    >>> train_ds = flow.make_dataset(batch_size=4)
    >>> 
    >>> # Train decoder
    >>> trainer = TsrganGeneratorTrainer(model=generator, loss=get_loss_function('mae'), ...)
    >>> trainer.train(train_ds, valid_ds, norm_list, steps=100000)

For command-line training:
    $ mpirun -np 4 python -m src.train --config config/config.json --mode full

References:
    Nista et al., "ZipGAN: SR-GAN Framework for Data Compression of DNS"
    https://arxiv.org/abs/2412.14150
"""

from .models import generator_tsrgan3D, discriminator_tsrgan3D
from .data import Flow, load_or_compute_norm
from .training import Trainer, TsrganGeneratorTrainer, TsrganTrainer, get_loss_function

__version__ = "1.0.0"
__author__ = "ZipGAN Team"

__all__ = [
    # Models
    'generator_tsrgan3D',
    'discriminator_tsrgan3D',
    # Data
    'Flow',
    'load_or_compute_norm',
    # Training
    'Trainer',
    'TsrganGeneratorTrainer',
    'TsrganTrainer',
    'get_loss_function',
]
