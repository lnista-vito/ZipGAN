#!/usr/bin/env python
"""
ZipGAN - Main Training Script

Super Resolution GAN for LES to DNS upscaling of turbulent flow fields.
Supports distributed training with Horovod.

Usage:
    mpirun -np <NUM_GPUS> python -m zipgan.train --config config/config.json
"""

import os
import argparse
import json
from datetime import datetime

# Set CUDA environment before importing TensorFlow
os.environ['CUDA_DIR'] = os.environ.get(
    'CUDA_DIR', 
    '/cvmfs/software.hpc.rwth.de/Linux/RH9/x86_64/intel/sapphirerapids/software/CUDA/12.3.0/'
)
os.environ['XLA_FLAGS'] = os.environ.get(
    'XLA_FLAGS',
    f"--xla_gpu_cuda_data_dir={os.environ['CUDA_DIR']}"
)

import tensorflow as tf
from tensorflow.keras.optimizers import Adam
from tensorflow.keras import mixed_precision
import horovod.tensorflow as hvd

from .models import generator_tsrgan3D, discriminator_tsrgan3D
from .data import Flow, load_or_compute_norm
from .training import TsrganGeneratorTrainer, TsrganTrainer, get_loss_function


def setup_horovod():
    """Initialize Horovod and configure GPUs."""
    hvd.init()

    # Pin each Horovod process to one GPU
    gpus = tf.config.experimental.list_physical_devices('GPU')

    local_rank = int(
        os.environ.get(
            "OMPI_COMM_WORLD_LOCAL_RANK",
            os.environ.get("SLURM_LOCALID", hvd.local_rank())
        )
    )

    tf.config.experimental.set_visible_devices(gpus[local_rank], 'GPU')
    tf.config.experimental.set_memory_growth(gpus[local_rank], True)

    print(
        f"rank={hvd.rank()} hvd_local_rank={hvd.local_rank()} "
        f"used_local_rank={local_rank} size={hvd.size()} "
        f"visible_gpus={tf.config.experimental.list_physical_devices('GPU')}",
        flush=True,
    )

    if hvd.rank() == 0:
        print('------> HOROVOD LOADED')
        print(f"  size = {hvd.size()}")
        print(f"  global_rank = {hvd.rank()}")
        print(f"  local_rank = {hvd.local_rank()}")
        print(f"  Num GPUs Available: {len(tf.config.list_physical_devices('GPU'))}")

def load_config(config_path):
    """Load configuration from JSON file."""
    with open(config_path, 'r') as f:
        return json.load(f)


def train_pretrain(config, train_ds, valid_ds, norm_list):
    """Pre-train the generator with pixel loss only."""
    if hvd.rank() == 0:
        print('------> PRE-TRAINING GENERATOR')
    
    # Setup mixed precision
    policy = mixed_precision.Policy('mixed_float16')
    mixed_precision.set_global_policy(policy)
    
    # Create generator
    generator = generator_tsrgan3D(
        num_filters=config.get('num_filters', 64),
        upfactor=config.get('upfactor', 4),
        channels=config.get('channels', 3)
    )
    
    learning_rate = config.get('learning_rate', 0.0001)
    loss_type = config.get('loss_type', 'mae')
    
    if hvd.rank() == 0:
        print(f'  Using {loss_type.upper()} loss for pre-training')
    
    # Create trainer
    trainer = TsrganGeneratorTrainer(
        model=generator,
        loss=get_loss_function(loss_type),
        optimizer=Adam(learning_rate),
        checkpoint_dir='ckpt/pre_generator',
        losses_dir=config.get('losses_dir', 'losses/')
    )
    
    # Train
    trainer.train(
        train_ds,
        valid_ds,
        normalization=norm_list,
        steps=config.get('pretrain_steps', 100000),
        evaluate_every=config.get('evaluate_every', 500),
        save_best_only=config.get('save_best_only', False)
    )
    
    # Save final weights
    if hvd.rank() == 0:
        trainer.model.save_weights(config.get('weights_dir', 'weights/') + 'pre_generator_final.weights.h5')
        print('------> PRE-TRAINING COMPLETE')
    
    return trainer.model


def train_gan(config, generator, train_ds, norm_list):
    """Train full GAN (generator + discriminator)."""
    if hvd.rank() == 0:
        print('------> GAN TRAINING')
    
    # Setup mixed precision
    policy = mixed_precision.Policy('mixed_float16')
    mixed_precision.set_global_policy(policy)
    
    # Create discriminator
    discriminator = discriminator_tsrgan3D(
        num_filters=config.get('num_filters', 64),
        channels=config.get('channels', 3)
    )
    
    # Load pre-trained generator weights if provided
    if config.get('pretrained_generator'):
        generator.load_weights(config['pretrained_generator'])
    
    loss_type = config.get('loss_type', 'mse')
    
    if hvd.rank() == 0:
        print(f'  Using {loss_type.upper()} loss for GAN training')
    
    # Create GAN trainer
    trainer = TsrganTrainer(
        generator=generator,
        discriminator=discriminator,
        physics_active=config.get('physics_active', False),
        loss_pixel=get_loss_function(loss_type),
        pixel_loss_weight=config.get('pixel_loss_weight', 5.0),
        grad_pixel_loss_weight=config.get('grad_pixel_loss_weight', 0.1),
        RaGan_loss_weight=config.get('ragan_loss_weight', 1e-5),
        continuity_loss_weight=config.get('continuity_loss_weight', 0.01),
        generator_optimizer=Adam(config.get('gen_lr', 1e-5)),
        discriminator_optimizer=Adam(config.get('disc_lr', 1e-4)),
        checkpoint_dir='ckpt/gan',
        losses_dir=config.get('losses_dir', 'losses/')
    )
    
    # Train
    trainer.train(
        train_ds,
        normalization=norm_list,
        steps=config.get('gan_steps', 100000),
        evaluate_every=config.get('evaluate_every', 1000)
    )
    
    # Save final weights
    if hvd.rank() == 0:
        weights_dir = config.get('weights_dir', 'weights/')
        trainer.generator.save_weights(weights_dir + 'gan_generator_final.weights.h5')
        trainer.discriminator.save_weights(weights_dir + 'gan_discriminator_final.weights.h5')
        print('------> GAN TRAINING COMPLETE')


def main():
    parser = argparse.ArgumentParser(description='Train ZipGAN')
    parser.add_argument('--config', type=str, default='config/config.json',
                       help='Path to configuration file')
    parser.add_argument('--mode', type=str, default='pretrain',
                       choices=['pretrain', 'gan', 'full'],
                       help='Training mode')
    args = parser.parse_args()
    
    # Initialize Horovod
    setup_horovod()
    
    # Load configuration
    config = load_config(args.config)
    
    # Create directories
    os.makedirs(config.get('weights_dir', 'weights/'), exist_ok=True)
    os.makedirs(config.get('losses_dir', 'losses/'), exist_ok=True)
    
    start = datetime.now()
    if hvd.rank() == 0:
        print(f"Start Time = {start.strftime('%H:%M:%S')}")
    
    # Load normalization
    norm_list = load_or_compute_norm(
        dns_dataset=config.get('dns_dataset', 'R0'),
        dns_dir=config.get('dns_dir'),
        prefix=config.get('prefix', 'Boxes_'),
        vars_h5=config.get('vars_h5', ['u', 'v', 'w']),
        norm=config.get('normalization', 'velocity_components')
    )
    
    if hvd.rank() == 0:
        print(f'---> Normalizing with {norm_list[0]}!')
    
    # Load training data
    if hvd.rank() == 0:
        print('------> LOADING TRAINING DATABASE')
    
    flow_data_train = Flow(
        dns_dir=config['dns_dir'],
        les_dir=config['les_dir'],
        prefix=config.get('prefix', 'Boxes_'),
        vars_h5=config.get('vars_h5', ['u', 'v', 'w']),
        Delta=config.get('delta', 4)
    )
    
    train_ds = flow_data_train.make_dataset(
        num_boxes=config.get('num_boxes'),
        batch_size=config.get('batch_size', 4),
        repeat_count=None,
        random_transform=config.get('random_transform', False)
    )
    
    if hvd.rank() == 0:
        print('------> TRAINING DATABASE LOADED!')
    
    # Load validation data
    if hvd.rank() == 0:
        print('------> LOADING VALIDATION DATABASE')
    
    flow_data_valid = Flow(
        dns_dir=config['valid_dns_dir'],
        les_dir=config['valid_les_dir'],
        prefix=config.get('valid_prefix', 'Boxes16_'),
        vars_h5=config.get('vars_h5', ['u', 'v', 'w']),
        Delta=config.get('delta', 4)
    )
    
    valid_ds = flow_data_valid.make_dataset(
        num_boxes=None,
        batch_size=1,
        repeat_count=None,
        random_transform=False
    )
    
    if hvd.rank() == 0:
        print('------> VALIDATION DATABASE LOADED!')
    
    # Training
    if args.mode == 'pretrain':
        train_pretrain(config, train_ds, valid_ds.take(4), norm_list)
    elif args.mode == 'gan':
        policy = mixed_precision.Policy('mixed_float16')
        mixed_precision.set_global_policy(policy)
        generator = generator_tsrgan3D(
            num_filters=config.get('num_filters', 64),
            channels=config.get('channels', 3)
        )
        train_gan(config, generator, train_ds, norm_list)
    elif args.mode == 'full':
        generator = train_pretrain(config, train_ds, valid_ds.take(4), norm_list)
        train_gan(config, generator, train_ds, norm_list)
    
    end = datetime.now()
    if hvd.rank() == 0:
        print(f"End Time = {end.strftime('%H:%M:%S')}")
        print(f"Total Duration = {end - start}")


if __name__ == '__main__':
    main()
