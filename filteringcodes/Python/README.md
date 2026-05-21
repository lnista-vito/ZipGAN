# Filtering and Downsampling with `pyfilter.py`

This script applies filtering and downsampling to DNS data stored in HDF5 format.

1. Define path of the database to be filtered in "filenames.txt"

2. Define variable to be filtered in "var_names.txt"

	- Check the variables stored for each DNS snapshot        
	- Go to the database folder     
	- h5dump -H <file-name>
	
    ```text
	u,v,w:	velocity components
	ps:    	passive scalar (turbulence)
	T:     	temperature
    ```

3. Before execution, the following parameters in `pyfilter.py` should be checked:

    - `f_size`: half filter width in grid points
    - `filter_type`: filter type (`Box`, `Gaussian`, or `Spectral`)
    - `FHIT`: set to `True` for fully homogeneous isotropic turbulence (periodic in all directions), otherwise set to `False`
    - `datasets`: variables stored for each DNS snapshot (same as specified in `var_names.txt`)

4. To execute the script, run:

    `bash run_pyfilter.sh`

5. Output files:

     - The filtered files are written to: Python_output/<filter_type>_FS_<f_size>/
     - The downsampled files are written to: Python_output/<filter_type>_FS_<f_size>/Downsampled/




