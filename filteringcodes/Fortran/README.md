Version: 20/05/2026

# HOW TO COMPILE 

## CLAIX 2023 - Rocky9

1. Be sure to have loaded the following modules

    ```
    module purge
    module load intel/2024a 
    module load HDF5/1.14.5
    module load Hypre/2.32.0  
    module load GCCcore/13.3.0  
    module load Python/3.12.3  
    ```


2. Compile the code by:

    ```
    navigate to  `cd src` 
    execute `make clean`   
    execute `make -f Makefile`     
    ```

After that, the executable `LES_Filtering` should be inside `filteringcodes/Fortran/bin/`.

To run the code via SLURM, place the executable in the Input directory (the same folder where `slurm_CITV.sh` is located). You can either create a symbolic link (recommended) or copy the file.

## IRIDIS 5 (SOUTHAMPTON)

1. Be sure to have loaded the following modules

    ```
    module purge
    module load intel-compilers/2023.0.0
    module load hdf5/1.12.2/intel-mpi
    module load gcc/12.1.0
    module load aocl/4.0.0
    module load python
    ```

2. Compile the code by:

    ```
    navigate to  `cd src` 
    execute `make clean`   
    execute `make -f Makefile`     
    ```

After that, the executable `LES_Filtering` should be inside `../bin/`.


# HOW TO FILTER

1. Define path of the database to be filtered in "filenames.txt"

2. Define variable to be filtered in "var_names.txt"

     - Check the variables stored for each DNS snapshot

     - Go to the database folder

     - h5dump -H <file-name>
     
     ```text
     u,v,w : velocity components
     ps    : passive scalar (turbulence)
     T     : temperature
     ```

3. Define the filtering configuration (`input_indsub_per`)

     The file `input_indsub_per` controls the complete filtering setup.
     Before running the code, this file must be adapted to the specific case.

     - 3.1: Set `Folder for output files` to the absolute path where the filtered data
          should be written.

     - 3.2: The filtering method is controlled via `Filtering function` and
          `Gaussian coefficient`.
          The following filter types are supported:
          
          ```text
          Box filter
            - Filtering function: Box
            - Gaussian coefficient: 1.0

          Gaussian filter
            - Filtering function: Gaussian
            - Gaussian coefficient: set according to the desired filter width
              (e.g. 6.0)
 
          Spectral filter
            - Filtering function: Gaussian
            - Gaussian coefficient: 1.0
          ```

     - 3.3: Set `Filter size in each direction`:  
          This value corresponds to the half filter width in grid points.
          For example, a box filter of width 8 grid points requires:  
          `Filter size in each direction`: 4 4 4

     - 3.4: The cut-off radius `Delta` must be consistent with the chosen filter size:  
          `Delta = (2 × filter size) × Δx`,
           where `filter size` refers to the value specified in
          `Filter size in each direction` and `Δx` is given by `Mesh size for non-dimensional geometry`.     

     - 3.5: Set `Number of blocks in each direction`:                                  
                The product of the block numbers in x, y, and z must match the number of
                MPI tasks (cores) used in `slurm_CITV.sh`.

     - 3.6: Subdomain settings:  
          - `Subdomain`: enables selection of a subregion of the domain  
          - `Xmin/Xmax`, `Ymin/Ymax`, `Zmin/Zmax`: define the selected region  
          - `Periodic boundary`: enables periodic boundary conditions (e.g. required for isotropic turbulence)

         > **Note:**  
         > For periodic data, the last grid point may duplicate the first
         > and should be removed to avoid inconsistencies.

4. Run to the Cluster
     
     `sbatch slurm_CITV.sh`


# HOW TO DOWNSAMPLE

After filtering, the data can be downsampled using the provided Python script `Downsampling.py`.

1. Before execution, the following parameters in `Downsampling.py` should be checked:
    
    - `input_dir`: by default, all filtered `.h5` files in the current working directory are used as input
    - `output_dir`: directory where the downsampled files will be written
    - `datasets`: variables stored for each DNS snapshot (same as specified in `var_names.txt`)
    - `Delta`: downsampling factor (in grid points), typically chosen consistent with the applied filter size (i.e. the full filter width)

2. To execute the script, run:
    
    `bash run_downsample.sh`
   

# NEED HELPS?

Contact: hpc@itv.rwth-aachen.de
