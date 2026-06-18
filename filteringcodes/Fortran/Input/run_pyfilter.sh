#!/bin/bash

module purge
module load GCC/13.3.0
module load OpenMPI/5.0.3
module load Python/3.12.3
module load h5py/3.12.1
module load matplotlib

python3 pyfilter.py
