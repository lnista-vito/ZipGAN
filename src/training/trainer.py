"""
Training classes for ZipGAN.

Provides Trainer classes for distributed training with Horovod:

- ``Trainer``: Base class with checkpointing and mixed precision
- ``TsrganGeneratorTrainer``: Pre-trains decoder with pixel loss only
- ``TsrganTrainer``: Full GAN training (decoder + discriminator)

Training Strategy (from paper):
    1. Pre-train generator (decoder) with pixel loss (L_pixel) for Δ=2
    2. Progressive transfer learning: Δ=2 → Δ=4 → Δ=8 → Δ=16
    3. GAN training with full loss function

Loss Functions:
    - Pixel loss: L1 (MAE) or L2 (MSE) between decoded and original DNS
    - Gradient loss: L1/L2 on spatial gradients (preserves small-scale features)
    - RaGAN loss: Relativistic adversarial loss
    - Continuity loss: div(u) = 0 constraint (incompressible flow physics)

Example:
    >>> trainer = TsrganGeneratorTrainer(
    ...     model=generator,
    ...     loss=get_loss_function('mae'),
    ...     optimizer=Adam(1e-4),
    ...     checkpoint_dir='ckpt/',
    ...     losses_dir='losses/'
    ... )
    >>> trainer.train(train_ds, valid_ds, norm_list, steps=100000)

References:
    - Nista et al., "ZipGAN: SR-GAN Framework for Data Compression of DNS"
      https://arxiv.org/abs/2412.14150
"""

import time
import tensorflow as tf
from tensorflow.keras.losses import BinaryCrossentropy, MeanAbsoluteError, MeanSquaredError
import horovod.tensorflow as hvd
from tensorflow.keras import mixed_precision

from ..utils.metrics import evaluate_psnr, evaluate_ssim, evaluate_srt
from ..utils.transforms import normalize_ds
from ..utils.gradients import tf_grad1, tf_grad2, tf_grad3


def broadcast_variables_manually(variables, root_rank=0):
    """Broadcast variables manually to avoid Horovod/Keras SymbolicTensor issue."""
    for var in variables:
        var.assign(hvd.broadcast(var, root_rank=root_rank))


def get_loss_function(loss_type: str):
    """
    Get Keras loss function by name.
    
    Args:
        loss_type: Loss function name. Options:
            - 'mae' or 'l1': Mean Absolute Error
            - 'mse' or 'l2': Mean Squared Error
        
    Returns:
        tf.keras.losses.Loss: Configured loss function
        
    Raises:
        ValueError: If loss_type is not recognized
        
    Example:
        >>> loss_fn = get_loss_function('mae')
        >>> loss_value = loss_fn(y_true, y_pred)
    """
    loss_type = loss_type.lower()
    if loss_type in ('mae', 'l1'):
        return MeanAbsoluteError()
    elif loss_type in ('mse', 'l2'):
        return MeanSquaredError()
    else:
        raise ValueError(f"Unknown loss type: {loss_type}. Use 'mae' or 'mse'.")


class Trainer:
    """
    Base Trainer class for model training.
    
    Handles checkpointing, distributed training with Horovod,
    and mixed precision training.
    """
    
    def __init__(
        self,
        model,
        loss,
        optimizer=None,
        checkpoint_dir=None,
        losses_dir=None
    ):
        """
        Initialize the trainer.
        
        Args:
            model: Model to train
            loss: Loss function
            optimizer: Optimizer (will be wrapped with LossScaleOptimizer)
            checkpoint_dir: Directory for saving checkpoints
            losses_dir: Directory for saving loss logs
        """
        self.now = None
        self.loss = loss
        
        # Wrap optimizer for mixed precision
        optimizer = mixed_precision.LossScaleOptimizer(optimizer)
        self.optimizer = optimizer

        # Setup checkpointing
        self.checkpoint = tf.train.Checkpoint(
            step=tf.Variable(0, name='step'),
            psnr=tf.Variable(-1.0),
            optimizer=optimizer,
            model=model
        )

        self.checkpoint_manager = tf.train.CheckpointManager(
            checkpoint=self.checkpoint,
            directory=checkpoint_dir,
            max_to_keep=5
        )
        
        self.restore()
        self.losses_dir = losses_dir

    @property
    def model(self):
        """Get the model from checkpoint."""
        return self.checkpoint.model

    def train(
        self,
        train_dataset,
        valid_dataset,
        normalization,
        steps=None,
        evaluate_every=None,
        save_best_only=False
    ):
        """
        Train the model.
        
        Args:
            train_dataset: Training dataset
            valid_dataset: Validation dataset
            normalization: Normalization parameters
            steps: Total number of training steps
            evaluate_every: Evaluation frequency
            save_best_only: Only save when metrics improve
        """
        ckpt_mgr = self.checkpoint_manager
        ckpt = self.checkpoint
        self.now = time.perf_counter()

        for batch, (lr, hr) in enumerate(train_dataset.take(steps // hvd.size())):
            ckpt.step.assign_add(1)
            step = ckpt.step.numpy()

            total_loss = self.train_step(lr, hr, batch == 0, normalization)

            if step % evaluate_every == 0 and hvd.rank() == 0: 
                psnr_value = self.evaluate_psnr(valid_dataset, normalization)
                duration = time.perf_counter() - self.now
                
                print(f'{step}/{steps}: loss = {total_loss.numpy():.8f}, '
                      f'PSNR = {psnr_value.numpy():.5f} ({duration:.3f}s)')

                # Log losses
                loss_file = open(self.losses_dir + "pre-generator_losses.txt", "a+")
                loss_file.write(f'{step}; {total_loss.numpy():.8f}; '
                               f'{psnr_value.numpy():.5f}; {duration:.3f}\n')
                loss_file.close()

                if save_best_only and psnr_value <= ckpt.psnr:
                    self.now = time.perf_counter()
                    continue

                # Save checkpoint (only on rank 0)
                if hvd.rank() == 0:
                    ckpt.psnr = psnr_value
                    self.checkpoint.model.save_weights(
                        f'weights/pre_generator_step_{step:.1f}.weights.h5'
                    )
                    ckpt_mgr.save()

                self.now = time.perf_counter()

    @tf.function
    def train_step(self, lr, hr, first_batch, normalization):
        """
        Single training step.
        
        Args:
            lr: Low-resolution input batch
            hr: High-resolution target batch
            first_batch: Whether this is the first batch (for broadcasting)
            normalization: Normalization parameters
            
        Returns:
            Total loss value
        """
        with tf.GradientTape() as tape:
            # Normalize data
            lr = normalize_ds(lr, normalization)
            hr = normalize_ds(hr, normalization)

            sr = self.checkpoint.model(lr, training=True)

            # Compute losses
            losses = {}
            losses['reg'] = tf.reduce_sum(self.model.losses)
            losses['pixel'] = 1.0 * self.loss(hr, sr)
            total_loss = tf.add_n([l for l in losses.values()])

        # Compute gradients
        gradients = tape.gradient(
            total_loss, 
            self.checkpoint.model.trainable_variables
        )
        
        # Average gradients across workers (Horovod distributed training)
        gradients = [hvd.allreduce(g, average=True) if g is not None else None for g in gradients]

        self.checkpoint.optimizer.apply_gradients(
            zip(gradients, self.checkpoint.model.trainable_variables)
        )

        # Broadcast variables on first batch (only for multi-GPU training)
        if first_batch and hvd.size() > 1:
            broadcast_variables_manually(self.checkpoint.model.trainable_variables, root_rank=0)
            broadcast_variables_manually(self.checkpoint.model.non_trainable_variables, root_rank=0)
            broadcast_variables_manually(self.checkpoint.optimizer.variables, root_rank=0)

        return total_loss

    def evaluate_psnr(self, dataset, normalization):
        """Compute PSNR on validation dataset."""
        return evaluate_psnr(self.checkpoint.model, dataset, normalization)

    def evaluate_srt(self, dataset, normalization, loss):
        """Compute Strain-Rate Tensor loss on validation dataset."""
        return evaluate_srt(self.checkpoint.model, dataset, normalization, loss)

    def evaluate_ssim(self, dataset, normalization):
        """Compute SSIM on validation dataset."""
        return evaluate_ssim(self.checkpoint.model, dataset, normalization)

    def restore(self):
        """Restore latest checkpoint if available."""
        if self.checkpoint_manager.latest_checkpoint:
            self.checkpoint.restore(self.checkpoint_manager.latest_checkpoint)
            if hvd.rank() == 0:
                print(f'Model restored from checkpoint at step {self.checkpoint.step.numpy()}.')
        else:
            if hvd.rank() == 0:
                print("Initializing from scratch.")


class TsrganGeneratorTrainer(Trainer):
    """
    Trainer for pre-training the TSRGAN generator.
    
    Uses pixel loss only (no adversarial training).
    """
    
    def __init__(
        self,
        model,
        loss=None,
        optimizer=None,
        checkpoint_dir=None,
        losses_dir=None
    ):
        super().__init__(
            model,
            loss=loss,
            optimizer=optimizer,
            checkpoint_dir=checkpoint_dir,
            losses_dir=losses_dir
        )

    def train(self, train_dataset, valid_dataset, normalization, 
              steps=None, evaluate_every=None, save_best_only=True):
        super().train(train_dataset, valid_dataset, normalization, 
                     steps, evaluate_every, save_best_only)


class TsrganTrainer:
    """
    Full GAN Trainer for TSRGAN.
    
    Trains both generator and discriminator with multiple loss functions:
    - Pixel loss
    - Gradient pixel loss  
    - RaGAN adversarial loss
    - Continuity (divergence) loss (optional physics loss)
    """
    
    def __init__(
        self,
        generator,
        discriminator,
        physics_active=None,
        loss_pixel=None,
        pixel_loss_weight=5.0,
        grad_pixel_loss_weight=0.1,
        RaGan_loss_weight=1e-5,
        continuity_loss_weight=0.01,
        generator_optimizer=None,
        discriminator_optimizer=None,
        checkpoint_dir=None,
        losses_dir=None,
        lr_dir=None
    ):
        """
        Initialize GAN trainer.
        
        Args:
            generator: Generator model
            discriminator: Discriminator model
            physics_active: Enable physics-based losses
            loss_pixel: Pixel loss function (MSE or MAE)
            pixel_loss_weight: Weight for pixel loss
            grad_pixel_loss_weight: Weight for gradient pixel loss
            RaGan_loss_weight: Weight for RaGAN loss
            continuity_loss_weight: Weight for continuity loss
            generator_optimizer: Optimizer for generator
            discriminator_optimizer: Optimizer for discriminator
            checkpoint_dir: Directory for checkpoints
            losses_dir: Directory for loss logs
            lr_dir: Directory for learning rate logs
        """
        self.now = None
        self.loss = loss_pixel

        # Wrap optimizers for mixed precision
        generator_optimizer = mixed_precision.LossScaleOptimizer(generator_optimizer)
        discriminator_optimizer = mixed_precision.LossScaleOptimizer(discriminator_optimizer)
        self.generator_optimizer = generator_optimizer
        self.discriminator_optimizer = discriminator_optimizer

        # Setup checkpointing
        self.checkpoint = tf.train.Checkpoint(
            step=tf.Variable(0, name='step'),
            generator_optimizer=generator_optimizer,
            discriminator_optimizer=discriminator_optimizer,
            generator=generator,
            discriminator=discriminator
        )

        self.checkpoint_manager = tf.train.CheckpointManager(
            checkpoint=self.checkpoint,
            directory=checkpoint_dir,
            max_to_keep=5
        )

        self.restore()

        self.losses_dir = losses_dir
        self.lr_dir = lr_dir

        self.generator = generator
        self.discriminator = discriminator

        self.physics_active = physics_active

        # Loss weights
        self.pixel_loss_weight = pixel_loss_weight
        self.grad_pixel_loss_weight = grad_pixel_loss_weight
        self.RaGan_loss_weight = RaGan_loss_weight
        self.continuity_loss_weight = continuity_loss_weight

    def train(self, train_dataset, normalization, steps=None, evaluate_every=None):
        """
        Train the GAN.
        
        Args:
            train_dataset: Training dataset
            normalization: Normalization parameters
            steps: Total training steps
            evaluate_every: Logging frequency
        """
        ckpt_mgr = self.checkpoint_manager
        ckpt = self.checkpoint
        self.now = time.perf_counter()

        for batch, (lr, hr) in enumerate(train_dataset.take(steps // hvd.size())):
            ckpt.step.assign_add(1)
            step = ckpt.step.numpy()

            if self.physics_active:
                results = self.train_step_physics(lr, hr, batch == 0, normalization)
                total_loss_G, total_loss_D, pixel, pixel_gradient, ragan, continuity = results

                if batch == 0 and hvd.size() > 1:
                    broadcast_variables_manually(self.checkpoint.generator.trainable_variables, root_rank=0)
                    broadcast_variables_manually(self.checkpoint.generator.non_trainable_variables, root_rank=0)
                    broadcast_variables_manually(self.checkpoint.discriminator.trainable_variables, root_rank=0)
                    broadcast_variables_manually(self.checkpoint.discriminator.non_trainable_variables, root_rank=0)
                    broadcast_variables_manually(self.checkpoint.generator_optimizer.variables, root_rank=0)
                    broadcast_variables_manually(self.checkpoint.discriminator_optimizer.variables, root_rank=0)
                
                if step % evaluate_every == 0 and hvd.rank() == 0:
                    duration = time.perf_counter() - self.now
                    print(f'{step}/{steps}, generator loss = {total_loss_G.numpy():.7f}, '
                          f'discriminator loss = {total_loss_D.numpy():.7f} ({duration:.3f}s)')

                    # Log losses
                    with open(self.losses_dir + "gan_losses.txt", "a+") as loss_file:
                        loss_file.write(f'{step}; {total_loss_G.numpy():.7f}; '
                                       f'{total_loss_D.numpy():.7f}; {duration:.3f}\n')

                    with open(self.losses_dir + "gan_losses_evaluation.txt", "a+") as losses_file:
                        losses_file.write(f'{step}; {pixel:.7f}; {pixel_gradient.numpy():.7f}; '
                                         f'{ragan:.7f}; {continuity.numpy():.7f}\n')

                    if hvd.rank() == 0:
                        ckpt_mgr.save()
                        self.checkpoint.generator.save_weights(
                            f'weights/gan_generator_step_{step:.1f}.weights.h5'
                        )
                        self.checkpoint.discriminator.save_weights(
                            f'weights/gan_discriminator_step_{step:.1f}.weights.h5'
                        )

                    self.now = time.perf_counter()

            else:
                results = self.train_step_standard(lr, hr, batch == 0, normalization)
                total_loss_G, total_loss_D, pixel, pixel_gradient, ragan = results

                if batch == 0 and hvd.size() > 1:
                    broadcast_variables_manually(self.checkpoint.generator.trainable_variables, root_rank=0)
                    broadcast_variables_manually(self.checkpoint.generator.non_trainable_variables, root_rank=0)
                    broadcast_variables_manually(self.checkpoint.discriminator.trainable_variables, root_rank=0)
                    broadcast_variables_manually(self.checkpoint.discriminator.non_trainable_variables, root_rank=0)
                    broadcast_variables_manually(self.checkpoint.generator_optimizer.variables, root_rank=0)
                    broadcast_variables_manually(self.checkpoint.discriminator_optimizer.variables, root_rank=0)

                if step % evaluate_every == 0 and hvd.rank() == 0:
                    duration = time.perf_counter() - self.now
                    print(f'{step}/{steps}, generator loss = {total_loss_G.numpy():.7f}, '
                          f'discriminator loss = {total_loss_D.numpy():.7f} ({duration:.3f}s)')

                    with open(self.losses_dir + "gan_losses.txt", "a+") as loss_file:
                        loss_file.write(f'{step}; {total_loss_G.numpy():.7f}; '
                                       f'{total_loss_D.numpy():.7f}; {duration:.3f}\n')

                    with open(self.losses_dir + "gan_losses_evaluation.txt", "a+") as losses_file:
                        losses_file.write(f'{step}; {pixel.numpy():.7f}; '
                                         f'{pixel_gradient.numpy():.7f}; {ragan.numpy():.7f}\n')

                    if hvd.rank() == 0:
                        ckpt_mgr.save()
                        self.checkpoint.generator.save_weights(
                            f'weights/gan_generator_step_{step:.1f}.weights.h5'
                        )
                        self.checkpoint.discriminator.save_weights(
                            f'weights/gan_discriminator_step_{step:.1f}.weights.h5'
                        )

                    self.now = time.perf_counter()

    def train_step_physics(self, lr, hr, first_batch, normalization):
        """GAN training step with physics-based losses."""
        with tf.GradientTape() as gen_tape, tf.GradientTape() as disc_tape:
            lr = normalize_ds(lr, normalization)
            hr = normalize_ds(hr, normalization)

            sr = self.checkpoint.generator(lr, training=True)
            hr_output = self.checkpoint.discriminator(hr, training=True)
            sr_output = self.checkpoint.discriminator(sr, training=True)

            # Compute losses
            losses_G = {}
            losses_D = {}
            losses_G['reg'] = tf.reduce_sum(self.generator.losses)
            losses_D['reg'] = tf.reduce_sum(self.discriminator.losses)

            losses_G['pixel'] = self.pixel_loss_weight * self.loss(hr, sr)
            losses_G['pixel_gradient'] = self.grad_pixel_loss_weight * self._grad_pixel_loss(hr, sr)
            losses_G['gan'] = self.RaGan_loss_weight * self._generator_loss_ragan(hr_output, sr_output)
            losses_G['continuity'] = self.continuity_loss_weight * self._divergence_loss(sr)

            losses_D['gan'] = self._discriminator_loss_ragan(hr_output, sr_output)

            pixel = self.loss(hr, sr)
            pixel_gradient = self._grad_pixel_loss(hr, sr)
            ragan = self._generator_loss_ragan(hr_output, sr_output)
            continuity = self._divergence_loss(sr)

            total_loss_G = tf.add_n([l for l in losses_G.values()])
            total_loss_D = tf.add_n([l for l in losses_D.values()])

        # Compute gradients
        gradients_of_generator = gen_tape.gradient(
            total_loss_G, self.checkpoint.generator.trainable_variables
        )
        
        gradients_of_discriminator = disc_tape.gradient(
            total_loss_D, self.checkpoint.discriminator.trainable_variables
        )
        
        # Average gradients across workers (Horovod distributed training)
        gradients_of_generator = [hvd.allreduce(g, average=True) if g is not None else None 
                                  for g in gradients_of_generator]
        gradients_of_discriminator = [hvd.allreduce(g, average=True) if g is not None else None 
                                      for g in gradients_of_discriminator]

        # Apply gradients
        self.checkpoint.generator_optimizer.apply_gradients(
            zip(gradients_of_generator, self.checkpoint.generator.trainable_variables)
        )
        self.checkpoint.discriminator_optimizer.apply_gradients(
            zip(gradients_of_discriminator, self.checkpoint.discriminator.trainable_variables)
        )

        return total_loss_G, total_loss_D, pixel, pixel_gradient, ragan, continuity

    def train_step_standard(self, lr, hr, first_batch, normalization):
        """Standard GAN training step without physics losses."""
        with tf.GradientTape() as gen_tape, tf.GradientTape() as disc_tape:
            lr = normalize_ds(lr, normalization)
            hr = normalize_ds(hr, normalization)

            sr = self.checkpoint.generator(lr, training=True)
            hr_output = self.checkpoint.discriminator(hr, training=True)
            sr_output = self.checkpoint.discriminator(sr, training=True)

            losses_G = {}
            losses_D = {}
            losses_G['reg'] = tf.reduce_sum(self.generator.losses)
            losses_D['reg'] = tf.reduce_sum(self.discriminator.losses)

            losses_G['pixel'] = self.pixel_loss_weight * self.loss(hr, sr)
            losses_G['pixel_gradient'] = self.grad_pixel_loss_weight * self._grad_pixel_loss(hr, sr)
            losses_G['gan'] = self.RaGan_loss_weight * self._generator_loss_ragan(hr_output, sr_output)
            
            losses_D['gan'] = self._discriminator_loss_ragan(hr_output, sr_output)

            pixel = self.loss(hr, sr)
            pixel_gradient = self._grad_pixel_loss(hr, sr)
            ragan = self._generator_loss_ragan(hr_output, sr_output)

            total_loss_G = tf.add_n([l for l in losses_G.values()])
            total_loss_D = tf.add_n([l for l in losses_D.values()])

        # Compute gradients
        gradients_of_generator = gen_tape.gradient(
            total_loss_G, self.checkpoint.generator.trainable_variables
        )
        
        gradients_of_discriminator = disc_tape.gradient(
            total_loss_D, self.checkpoint.discriminator.trainable_variables
        )
        
        # Average gradients across workers (Horovod distributed training)
        gradients_of_generator = [hvd.allreduce(g, average=True) if g is not None else None 
                                  for g in gradients_of_generator]
        gradients_of_discriminator = [hvd.allreduce(g, average=True) if g is not None else None 
                                      for g in gradients_of_discriminator]

        self.checkpoint.generator_optimizer.apply_gradients(
            zip(gradients_of_generator, self.checkpoint.generator.trainable_variables)
        )
        self.checkpoint.discriminator_optimizer.apply_gradients(
            zip(gradients_of_discriminator, self.checkpoint.discriminator.trainable_variables)
        )

        return total_loss_G, total_loss_D, pixel, pixel_gradient, ragan

    def _grad_pixel_loss(self, hr_out, sr_out):
        """
        Compute gradient pixel loss using pure TensorFlow ops.
        
        Computes L1/L2 loss on spatial gradients in all 3 directions.
        """
        # Cast to float32 for gradient computation
        hr_out = tf.cast(hr_out, dtype=tf.float32)
        sr_out = tf.cast(sr_out, dtype=tf.float32)
        
        # Compute gradients using TF ops (graph-compatible)
        grad_hr_1 = tf_grad1(hr_out)
        grad_hr_2 = tf_grad2(hr_out)
        grad_hr_3 = tf_grad3(hr_out)

        grad_sr_1 = tf_grad1(sr_out)
        grad_sr_2 = tf_grad2(sr_out)
        grad_sr_3 = tf_grad3(sr_out)

        return (self.loss(grad_hr_1, grad_sr_1) + 
                self.loss(grad_hr_2, grad_sr_2) + 
                self.loss(grad_hr_3, grad_sr_3))

    def _generator_loss_ragan(self, hr_out, sr_out):
        """RaGAN generator loss."""
        cross_entropy = tf.keras.losses.BinaryCrossentropy(from_logits=False)
        sigma = tf.sigmoid
        return 0.5 * (
            cross_entropy(tf.ones_like(sr_out), sigma(sr_out - tf.reduce_mean(hr_out))) +
            cross_entropy(tf.zeros_like(hr_out), sigma(hr_out - tf.reduce_mean(sr_out)))
        )

    def _discriminator_loss_ragan(self, hr_out, sr_out):
        """RaGAN discriminator loss."""
        cross_entropy = tf.keras.losses.BinaryCrossentropy(from_logits=False)
        sigma = tf.sigmoid
        return 0.5 * (
            cross_entropy(tf.ones_like(hr_out), sigma(hr_out - tf.reduce_mean(sr_out))) +
            cross_entropy(tf.zeros_like(sr_out), sigma(sr_out - tf.reduce_mean(hr_out)))
        )

    def _divergence_loss(self, sr_out):
        """
        Continuity/divergence loss for physics constraint.
        
        For incompressible flow: div(u) = du/dx + dv/dy + dw/dz = 0
        Uses pure TensorFlow ops for graph compatibility.
        """
        sr_out = tf.cast(sr_out, dtype=tf.float32)
        
        # Extract velocity components [batch, x, y, z, 1]
        sr_u = sr_out[..., 0:1]
        sr_v = sr_out[..., 1:2]
        sr_w = sr_out[..., 2:3]
        
        # Compute divergence using TF gradient ops
        sr_out_dx = tf_grad1(sr_u)
        sr_out_dy = tf_grad2(sr_v)
        sr_out_dz = tf_grad3(sr_w)
        
        sr_divergence = sr_out_dx + sr_out_dy + sr_out_dz
        return self.loss(sr_divergence, tf.zeros_like(sr_divergence))

    def restore(self):
        """Restore latest checkpoint if available."""
        if self.checkpoint_manager.latest_checkpoint:
            self.checkpoint.restore(self.checkpoint_manager.latest_checkpoint)
            if hvd.rank() == 0:
                print(f'Model restored from checkpoint at step {self.checkpoint.step.numpy()}.')
        else:
            if hvd.rank() == 0:
                print("Initializing from scratch.")
