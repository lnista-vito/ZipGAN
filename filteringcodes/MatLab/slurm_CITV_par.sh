#!/bin/bash

### Job name
#SBATCH -J matlab-LES_par

###File / path where STDOUT will be written, the %J is the job id
#SBATCH -o Matlab_LES_par_%j.out
#SBATCH -e Matlab_LES_par_%j.err

## specify your mail address (send feedback when job is done)
##SBATCH --mail-type=begin  				 # send email when process begins...
##SBATCH --mail-type=end    				 # ...and when it ends...
##SBATCH --mail-type=fail   		 	         # ...or when it fails.
##SBATCH --mail-user=l.nista@itv.rwth-aachen.de	 # send notifications to this email REPLACE WITH YOUR EMAIL

### Change to current directory (directory job is submitted from)
##SBATCH -D ./
##SBATCH --no-requeue

## Add Job to ITV job queue.
#SBATCH --account='itv'
#SBATCH --partition='ih'
##SBATCH --account=thes0719
##SBATCH --partition='c18g'

## Add Job to former CITV67
##SBATCH -C 'ivybridge'
#SBATCH -C 'broadwell'

## Setup of execution environment 
##SBATCH --export=NONE

### Avoid fragmentation of cluster
###notChanged

### Set tasks per node specific for each cluster
##SBATCH --ntasks-per-node=1

### Request the time you need for execution in hh:mm:ss
#SBATCH -t 24:00:00
 
### Request memory you need for your job
#SBATCH --mem-per-cpu=5000M
 
### Request the number of tasks you want to set
##SBATCH -n 1
#SBATCH --nodes=1
#SBATCH --ntasks=24

### Do not share nodes (much better performance)
##SBATCH --exclusive

## Set cpus per task (multiple tasks for hyperthreading)
##SBATCH --cpus-per-task=1


### Prevent loading of default modules
### Change to the work directory
##cd $HOME/workdirectory
### load modules and execute

module load MISC
module load matlab

# start non-interactive batch job

matlab -nodisplay -nodesktop -nosplash -logfile job.${SLURM_JOB_ID}.txt <<EOF
cl = parcluster('local')
tmpdirforpool = test1
mkdir(tmpdirforpool)
cl.JobStorageLocation = tmpdirforpool
cl.NumWorkers = str2num(getenv('SLURM_NTASKS'))
parpool(cl,str2num(getenv('SLURM_NTASKS')))
cl; poolobj = gcp;
disp(['%-- parpool working with (' num2str(poolobj.NumWorkers) ') workers --%']);
disp(['%-- parpool working here (' poolobj.Cluster.JobStorageLocation ')  --%']);

% now run the 'dot-m-file.m' script
run Create_LES_files3_par(1);
delete(gcp)
quit();

EOF

