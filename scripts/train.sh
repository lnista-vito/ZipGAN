#!/usr/local_rwth/bin/zsh

## SLURM Job Configuration for ZipGAN Training
## =============================================

## Job name
#SBATCH --job-name=ZipGAN_Train

## Output and error files
#SBATCH -o logs/zipgan_%j.out
#SBATCH -e logs/zipgan_%j.err

## Email notifications
#SBATCH --mail-type=begin,end,fail
#SBATCH --mail-user=your.email@example.com

## Environment setup
#SBATCH --export=NONE

## Account and resources
#SBATCH --account='rwth1480'
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --exclusive

## Runtime (max 24 hours recommended)
#SBATCH --time=18:00:00

###############################################
## END OF SLURM INSTRUCTIONS
###############################################

echo " "
echo " Nodelist       := " $SLURM_JOB_NODELIST
echo " Number of nodes:= " $SLURM_JOB_NUM_NODES 
echo " Ntasks per node:= " $SLURM_NTASKS_PER_NODE
echo " Ntasks         := " $SLURM_NTASKS
echo " "

echo "Running ZipGAN Training"
echo "Run started at:- "
date

## Load modules
module purge
module load GCCcore/12.3.0
module load Python/3.11.3
module load GCC/12.3.0
module load OpenMPI/4.1.5
module load CUDA/12.3.0
module load NCCL/2.20.5-CUDA-12.3.0
module load cuDNN/8.9.7.29-CUDA-12.3.0

## Activate virtual environment
source ~/py_env/tf_hvd_env/bin/activate

## Set XLA flags for CUDA
export XLA_FLAGS=--xla_gpu_cuda_data_dir=/cvmfs/software.hpc.rwth.de/Linux/RH9/x86_64/intel/sapphirerapids/software/CUDA/12.3.0/

## Create logs directory
mkdir -p logs

## Change to project directory
cd /hpcwork/itv/Ludovico/HiWi/Mohamed/zipgan

## Run training
## Options: --mode pretrain | gan | full
mpirun -np 1 \
    -bind-to none \
    -map-by slot \
    -x NCCL_DEBUG=INFO \
    -x LD_LIBRARY_PATH \
    -x PATH \
    -mca pml ob1 \
    -mca btl ^openib \
    python -m src.train --config config/config.json --mode pretrain

echo "Run completed at:- "
date
