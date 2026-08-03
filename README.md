# ZipGAN - SR-GAN-based data compression framework for large-scale CFD datasets

## Overview

ZipGAN is a super-resolution-based generative adversarial network (SR-GAN) for **compressing and decompressing** large-scale three-dimensional flow fields produced by CFD codes on structured (Cartesian) grids. An encoder filters and downsamples each DNS snapshot into a compact low-resolution field; the pretrained SR-GAN generator reconstructs the full-resolution field on demand, preserving small-scale turbulence structures and velocity-gradient statistics. A progressive transfer-learning scheme keeps training affordable across different compression ratios. The ZipGAN discriminator provides a built-in quality score that can evaluate decoded field fidelity even in the absence of the original high-fidelity data.

Compression ratios of up to 64× have been validated on homogeneous isotropic turbulence (HIT) DNS datasets, with negligible degradation of velocity-gradient statistics and structural similarity relative to the original fields.

**Method Summary:**
- **Encoding (compression)**: each DNS snapshot is filtered with a box kernel and downsampled by a factor n ∈ {2, 4, 8, 16}, yielding a compressed field at compression ratios θ = n³ ∈ {8, 64, 512, 4096}.
- **Decoding (decompression)**: the SR-GAN generator upsamples the encoded field back to full resolution. The generator loss combines pixel loss, velocity-gradient loss, continuity loss (divergence-free constraint), and a relativistic average adversarial loss.
- **Transfer learning**: models are trained progressively from n = 2 upward, with each converged model initializing the next. This reduces training time by approximately 50% per doubling of n.
- **Quality scoring**: the pretrained discriminator outputs a quality score Qs for any decoded field. High Qs values correlate with high SSIM and low NMSE of velocity gradients, enabling fidelity assessment without access to the original DNS.

## Reference

If you use ZipGAN in your work, please cite:

[Nista, L., Schumann, C. D. K., Fröde, F., Gowely, M., Grenga, T., MacArt, J. F., Attili, A., & Pitsch, H. (2025). ZipGAN: Super-resolution-based generative adversarial network framework for data compression
of direct numerical simulations. In M. Giacomini et al. (Eds.), Emerging Technologies in Computational Sciences for Industry, Sustainability and Innovation, Lecture Notes in Computational Science and Engineering, Vol. 146 (pp. 143–161). Springer Nature Switzerland.](https://doi.org/10.1007/978-3-031-95709-3_9)


## Repository Structure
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

## Environment Setup (TensorFlow + Horovod)

Tested on RWTH CLAIX-2023 with the modules listed below. Adapt module versions to your cluster.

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

5. Verify your installation:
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

delta corresponds to the downsampling factor n; set delta = 2, 4, 8, 16 for compression ratios θ = 8, 64, 512, 4096 respectively. Set ``physics_active'': true to enable the continuity loss for incompressible flows.

## Data Preprocessing

This repository also contains helper scripts for preparing DNS/LES HDF5 data for ZipGAN training. They can be used to extract paired DNS/LES boxes from full flow-field snapshots and to combine the generated box files into larger stage files.

More details are provided in [`ExampleData/README.md`](ExampleData/README.md).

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
