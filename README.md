# ZipGAN - GAN-based Data Compression for DNS Turbulence Data

## Overview

ZipGAN is a deep learning framework for **compressing and decompressing** 3D Direct Numerical Simulation (DNS) datasets of turbulent flows. It uses a Super-Resolution GAN to reconstruct full-resolution DNS fields from compressed (filtered + downsampled) representations, achieving compression ratios of up to **512x** while preserving fine-scale turbulence features.

**Key Concept:**
- **Encoding (Compression)**: Filter and downsample original DNS → small compressed file
- **Decoding (Decompression)**: ZipGAN reconstructs the full DNS from the compressed file

The architecture is based on TSRGAN with:
- **Generator (Decoder)**: Uses Residual-in-Residual Dense Blocks (RRDB) for reconstruction
- **Discriminator**: PatchGAN-style discriminator for adversarial training (ensures realistic small-scale features)
- **Physics-Informed Losses**: Continuity constraint (div(u) = 0) for incompressible flows

**Reference:** [Nista et al. (2023). "ZipGAN: Super-resolution-based generative adversarial network framework for data compression of direct numerical simulations". In International Conference on Emerging Technologies in Computational Science for Industry, Sustainability and Innovation (pp. 143-161). Cham: Springer Nature Switzerland.](https://link.springer.com/chapter/10.1007/978-3-031-95709-3_9)

## Project Structure
```
zipgan/
├── config/
│   └── config.json          # Training configuration
├── src/
│   ├── __init__.py          # Package exports
│   ├── train.py             # Main training script
│   ├── models/
│   │   ├── __init__.py
│   │   ├── generator.py     # TSRGAN Generator (RRDB-based)
│   │   └── discriminator.py # PatchGAN Discriminator
│   ├── data/
│   │   ├── __init__.py
│   │   ├── dataloader.py    # HDF5 data loading (Flow class)
│   │   └── normalization.py # Velocity normalization
│   ├── training/
│   │   ├── __init__.py
│   │   └── trainer.py       # Training loops (Trainer, TsrganTrainer)
│   └── utils/
│       ├── __init__.py
│       ├── transforms.py    # Normalization transforms
│       ├── metrics.py       # PSNR, SSIM evaluation
│       ├── lr_schedulers.py # Learning rate schedulers
│       └── gradients.py     # Gradient/strain-rate computation
├── scripts/
│   ├── train.sh             # Single GPU SLURM job
│   └── train_multi_gpu.sh   # Multi-GPU SLURM job
├── examples/
├── weights/                 # Saved model weights
├── losses/                  # Training loss logs
└── README.md
```

---

## HPC Python Environment Setup (TensorFlow + Horovod)

If you are running on an HPC cluster (e.g., RWTH), use the following steps to set up a Python environment with TensorFlow and Horovod:

1. Load required modules:
   ```bash
   module purge
   module load GCCcore/12.3.0
   module load Python/3.11.3
   module load GCC/12.3.0
   module load OpenMPI/4.1.5
   module load CUDA/12.3.0
   module load NCCL/2.20.5-CUDA-12.3.0
   module load cuDNN/8.9.7.29-CUDA-12.3.0
   ```

2. Create and activate a virtual environment:
   ```bash
   python3 -m venv ~/py_env/tf_hvd_env
   source ~/py_env/tf_hvd_env/bin/activate
   pip install --upgrade pip
   ```

3. Install TensorFlow and Horovod:
   ```bash
   pip install "tensorflow[and-cuda]==2.17.0"
   
   CC=mpicc CXX=mpicxx \
   HOROVOD_WITH_TENSORFLOW=1 \
   HOROVOD_WITH_MPI=1 \
   HOROVOD_WITHOUT_PYTORCH=1 \
   HOROVOD_WITH_GLOO=1 \
   HOROVOD_WITHOUT_MXNET=1 \
   HOROVOD_GPU=CUDA \
   HOROVOD_GPU_OPERATIONS=NCCL \
   HOROVOD_NCCL_HOME=$EBROOTNCCL \
   HOROVOD_CUDA_HOME=$EBROOTCUDA \
   HOROVOD_NCCL_INCLUDE=$EBROOTNCCL/include \
   HOROVOD_NCCL_LIB=$EBROOTNCCL/lib \
   HOROVOD_NCCL_LINK=SHARED \
   pip install --no-cache-dir --no-build-isolation horovod
   
   pip install scipy pandas natsort matplotlib scikit-learn h5py
   ```

4. (Optional) Set XLA flags for CUDA:
   ```bash
   export XLA_FLAGS=--xla_gpu_cuda_data_dir=/cvmfs/software.hpc.rwth.de/Linux/RH9/x86_64/intel/sapphirerapids/software/CUDA/12.3.0/
   ```
   > **Note**: Set the path to match your loaded CUDA version. Do not use double slashes or trailing single quotes.

5. Test your environment:
   ```bash
   python -c "import tensorflow as tf; import horovod; import horovod.tensorflow as hvd; hvd.init(); print('TF:', tf.__version__, 'Horovod:', horovod.__version__)"
   ```

---

## Configuration

Edit `config/config.json` to configure:

```json
{
  "dns_dir": "/path/to/DNS/data/",
  "les_dir": "/path/to/LES/data/",
  "valid_dns_dir": "/path/to/validation/DNS/",
  "valid_les_dir": "/path/to/validation/LES/",
  
  "vars_h5": ["u", "v", "w"],
  "delta": 4,
  "batch_size": 4,
  
  "pretrain_steps": 100000,
  "learning_rate": 0.0001,
  
  "physics_active": false,
  "pixel_loss_weight": 5.0
}
```

## Usage

### Training

**Single GPU:**
```bash
cd /path/to/zipgan
source ~/py_env/tf_hvd_env/bin/activate

# Pre-train generator only
mpirun -np 1 python -m src.train --config config/config.json --mode pretrain

# GAN training
mpirun -np 1 python -m src.train --config config/config.json --mode gan

# Full training (pretrain + GAN)
mpirun -np 1 python -m src.train --config config/config.json --mode full
```

**Multi-GPU (SLURM):**
```bash
sbatch scripts/train_multi_gpu.sh
```

### Python API

```python
from src.models import generator_tsrgan3D, discriminator_tsrgan3D
from src.data import Flow, load_or_compute_norm
from src.training import TsrganGeneratorTrainer

# Create models
generator = generator_tsrgan3D(num_filters=64, channels=3)
discriminator = discriminator_tsrgan3D(num_filters=64, channels=3)

# Load data
flow = Flow(
    dns_dir="/path/to/DNS/",
    les_dir="/path/to/LES/",
    prefix="Boxes_",
    vars_h5=["u", "v", "w"],
    Delta=4
)
train_ds = flow.make_dataset(batch_size=4)

# Load normalization
norm_list = load_or_compute_norm(dns_dataset='R0', vars_h5=["u", "v", "w"])

# Train
trainer = TsrganGeneratorTrainer(
    model=generator,
    loss=tf.keras.losses.MeanAbsoluteError(),
    optimizer=tf.keras.optimizers.Adam(0.0001),
    checkpoint_dir='ckpt/',
    losses_dir='losses/'
)
trainer.train(train_ds, valid_ds, norm_list, steps=100000, evaluate_every=500)
```

## Features

- **Distributed Training**: Horovod-based multi-GPU training
- **Mixed Precision**: FP16 training for faster computation
- **Physics-Informed**: Optional continuity loss for divergence-free fields
- **Flexible Data Loading**: HDF5 support for LES/DNS paired data
- **Multiple Normalizations**: Velocity components, magnitude, or variance

## Loss Functions

1. **Pixel Loss**: L1 (MAE) or L2 (MSE) between SR and HR
2. **Gradient Pixel Loss**: Loss on spatial gradients
3. **RaGAN Loss**: Relativistic adversarial loss
4. **Continuity Loss**: Divergence-free constraint (incompressible flow)

## References

- ESRGAN: Enhanced Super-Resolution Generative Adversarial Networks
- TSRGAN: Turbulence Super-Resolution using GANs
- Horovod: Distributed deep learning training

## Contribution
Contributions are welcome! Please submit a pull request or open an issue for any enhancements or bug fixes.

## License
This project is licensed under the MIT License. See the LICENSE file for details.
