#!/bin/bash

## Job name
#SBATCH -J <NAME_OF_THE_JOB>

## File / path where STDOUT will be written, the %J is the job id
#SBATCH -o <MEANINGFUL_NAME>_%j.out
#SBATCH -e <MEANINGFUL_NAME>_%j.err

## specify your mail address (send feedback when job is done)
#SBATCH --mail-type=begin  				 # send email when process begins...
#SBATCH --mail-type=end    				 # ...and when it ends...
#SBATCH --mail-type=fail   		 	     # ...or when it fails.
#SBATCH --mail-user=<your_email_here>    # send notifications to this email REPLACE WITH YOUR EMAIL

## Account and partition
#SBATCH --account='<add_here_the_account>'
#SBATCH --partition='<add_here_the_partition>'

## Request the time you need for execution in hh:mm:ss
#SBATCH -t 0:10:00
 
## Request the number of tasks you want to set
#SBATCH --nodes=1
#SBATCH --ntasks=96

## Do not share nodes (much better performance)
#SBATCH --exclusive


## Load modules and execute

module purge
module load intel/2024a 
module load HDF5/1.14.5
module load Hypre/2.32.0  
module load GCCcore/13.3.0  
module load Python/3.12.3 

## Execute the filtering script

date

$MPIEXEC $FLAGS_MPI_BATCH ./LES_Filtering input_indsub_per

date

