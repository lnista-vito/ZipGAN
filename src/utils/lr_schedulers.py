"""
Learning rate schedulers for ZipGAN.
"""

import numpy as np
import tensorflow as tf
import horovod.tensorflow as hvd
from tensorflow.keras import backend as K


def MultiStepLR(initial_learning_rate, lr_steps, lr_rate):
    """
    Multi-step learning rate scheduler.
    
    Decreases learning rate by a factor at specified steps.
    
    Args:
        initial_learning_rate: Starting learning rate
        lr_steps: List of steps at which to decrease LR
        lr_rate: Decay factor at each step
        
    Returns:
        PiecewiseConstantDecay scheduler
    """
    lr_steps_value = [initial_learning_rate * hvd.size()]
    for _ in range(len(lr_steps)):
        lr_steps_value.append(lr_steps_value[-1] * lr_rate)
    return tf.keras.optimizers.schedules.PiecewiseConstantDecay(
        boundaries=lr_steps, values=lr_steps_value
    )


def exponential_decay_with_warmup(
    warmup_step,
    learning_rate_base,
    global_step,
    learning_rate_step,
    learning_rate_decay,
    stair=False
):
    """
    Exponential decay learning rate with linear warmup.
    
    Args:
        warmup_step: Number of warmup steps
        learning_rate_base: Maximum learning rate after warmup
        global_step: Current global step (tf.Variable with trainable=False)
        learning_rate_step: Decay every N steps
        learning_rate_decay: Decay rate (0.95-0.995 recommended)
        stair: Use staircase decay
        
    Returns:
        Learning rate tensor
    """
    with tf.name_scope("exponential_decay_with_warmup"):
        linear_increase = learning_rate_base * tf.cast(global_step / warmup_step, tf.float32)
        exponential_decay = tf.keras.optimizers.schedules.ExponentialDecay(
            learning_rate_base,
            global_step - warmup_step,
            learning_rate_decay,
            staircase=stair
        )
        learning_rate = tf.cond(
            global_step <= warmup_step,
            lambda: linear_increase,
            lambda: exponential_decay
        )
        return learning_rate


def cosine_decay_with_warmup(
    global_step,
    learning_rate_base,
    total_steps,
    warmup_learning_rate=0.0,
    warmup_steps=0,
    hold_base_rate_steps=0
):
    """
    Cosine decay schedule with warmup period.
    
    Reference: Loshchilov and Hutter, SGDR: Stochastic Gradient Descent 
    with Warm Restarts. ICLR 2017. https://arxiv.org/abs/1608.03983
    
    Args:
        global_step: Current global step
        learning_rate_base: Base learning rate
        total_steps: Total training steps
        warmup_learning_rate: Initial warmup learning rate
        warmup_steps: Number of warmup steps
        hold_base_rate_steps: Steps to hold at base rate before decay
        
    Returns:
        Learning rate value
        
    Raises:
        ValueError: If warmup_learning_rate > learning_rate_base
    """
    if total_steps < warmup_steps:
        raise ValueError('total_steps must be >= warmup_steps.')
        
    learning_rate = 0.5 * learning_rate_base * (1 + np.cos(
        np.pi * (global_step - warmup_steps - hold_base_rate_steps) /
        float(total_steps - warmup_steps - hold_base_rate_steps)
    ))
    
    if hold_base_rate_steps > 0:
        learning_rate = np.where(
            global_step > warmup_steps + hold_base_rate_steps,
            learning_rate, learning_rate_base
        )
        
    if warmup_steps > 0:
        if learning_rate_base < warmup_learning_rate:
            raise ValueError('learning_rate_base must be >= warmup_learning_rate.')
        slope = (learning_rate_base - warmup_learning_rate) / warmup_steps
        warmup_rate = slope * global_step + warmup_learning_rate
        learning_rate = np.where(global_step < warmup_steps, warmup_rate, learning_rate)
        
    return np.where(global_step > total_steps, 0.0, learning_rate)


class WarmUpCosineDecayScheduler(tf.keras.optimizers.schedules.LearningRateSchedule):
    """
    Cosine decay with warmup learning rate scheduler.
    
    Keras-compatible scheduler that can be passed directly to optimizers.
    """
    
    def __init__(
        self,
        learning_rate_base,
        total_steps,
        global_step_init=0,
        warmup_learning_rate=0.0,
        warmup_steps=0,
        hold_base_rate_steps=0,
        verbose=0
    ):
        """
        Initialize scheduler.
        
        Args:
            learning_rate_base: Base learning rate
            total_steps: Total number of training steps
            global_step_init: Initial global step (e.g., from checkpoint)
            warmup_learning_rate: Initial warmup learning rate
            warmup_steps: Number of warmup steps
            hold_base_rate_steps: Steps to hold base rate before decay
            verbose: 0 = quiet, 1 = update messages
        """
        super(WarmUpCosineDecayScheduler, self).__init__()
        self.learning_rate_base = learning_rate_base
        self.total_steps = total_steps
        self.global_step = global_step_init
        self.warmup_learning_rate = warmup_learning_rate
        self.warmup_steps = warmup_steps
        self.hold_base_rate_steps = hold_base_rate_steps
        self.verbose = verbose
        self.learning_rates = []

    def __call__(self, step):
        """Compute learning rate for given step."""
        if self.total_steps < self.warmup_steps:
            raise ValueError('total_steps must be >= warmup_steps.')

        learning_rate = 0.5 * self.learning_rate_base * (1 + np.cos(
            np.pi * (self.global_step - self.warmup_steps - self.hold_base_rate_steps) /
            float(self.total_steps - self.warmup_steps - self.hold_base_rate_steps)
        ))

        if self.hold_base_rate_steps > 0:
            learning_rate = np.where(
                self.global_step > self.warmup_steps + self.hold_base_rate_steps,
                learning_rate, self.learning_rate_base
            )

        if self.warmup_steps > 0:
            if self.learning_rate_base < self.warmup_learning_rate:
                raise ValueError('learning_rate_base must be >= warmup_learning_rate.')

            slope = (self.learning_rate_base - self.warmup_learning_rate) / self.warmup_steps
            warmup_rate = slope * self.global_step + self.warmup_learning_rate
            learning_rate = np.where(
                self.global_step < self.warmup_steps, 
                warmup_rate,
                learning_rate
            )
            
            if self.verbose > 0:
                lr = cosine_decay_with_warmup(
                    global_step=self.global_step,
                    learning_rate_base=self.learning_rate_base,
                    total_steps=self.total_steps,
                    warmup_learning_rate=self.warmup_learning_rate,
                    warmup_steps=self.warmup_steps,
                    hold_base_rate_steps=self.hold_base_rate_steps
                )
                print(f'\nBatch {self.global_step:05d}: setting learning rate to {lr}.')

        return np.where(self.global_step > self.total_steps, 0.0, learning_rate)


def CosineAnnealingLR_Restart(initial_learning_rate, t_period, lr_min):
    """
    Cosine annealing learning rate scheduler with restart.
    
    Args:
        initial_learning_rate: Starting learning rate
        t_period: Period for first decay cycle
        lr_min: Minimum learning rate
        
    Returns:
        CosineDecayRestarts scheduler
    """
    return tf.keras.experimental.CosineDecayRestarts(
        initial_learning_rate=initial_learning_rate,
        first_decay_steps=t_period, 
        t_mul=1.0, 
        m_mul=1.0,
        alpha=lr_min / initial_learning_rate
    )
