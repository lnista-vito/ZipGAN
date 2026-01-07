"""
Data loading utilities for ZipGAN.

This module provides the Flow class for loading paired compressed/original DNS
velocity fields from HDF5 files and creating TensorFlow datasets for training.

Terminology:
    - Original DNS (φ_orig): Full-resolution DNS velocity fields
    - Encoded/Compressed (φ_enc): Filtered + downsampled fields (input to decoder)
    - Decoded/Reconstructed (φ_dec): Output from ZipGAN generator
    - Delta (Δ): Downsampling factor (compression ratio = Δ³ for 3D)

Compression Ratios:
    - Δ=2 → 8x compression
    - Δ=4 → 64x compression  
    - Δ=8 → 512x compression

Example:
    >>> flow = Flow(
    ...     dns_dir='/path/to/original/DNS/',    # φ_orig
    ...     les_dir='/path/to/compressed/',       # φ_enc (filtered+downsampled)
    ...     prefix='Boxes_',
    ...     vars_h5=['u', 'v', 'w'],
    ...     Delta=4  # 64x compression
    ... )
    >>> dataset = flow.make_dataset(batch_size=4, repeat_count=None)
    >>> for compressed, original in dataset:
    ...     # compressed: [4, 16, 16, 16, 3], original: [4, 64, 64, 64, 3]
    ...     pass
"""

import numpy as np
import tensorflow as tf
import horovod.tensorflow as hvd
import h5py as h5
import os
import time
from tensorflow.data import AUTOTUNE


def get_shape_of_h5(file, var):
    """
    Returns shape tuple of the variable in file.
    
    Args:
        file: Path to HDF5 file
        var: Variable path in HDF5 format, e.g. '/flow/u'
        
    Returns:
        tuple: Shape of the dataset
    """
    with h5.File(file, 'r') as f:
        return f[var].shape


def dataset_is_present(file, var):
    """
    Checks if the dataset var is present in the file.
    
    Args:
        file: Path to HDF5 file
        var: Dataset name including group, e.g. '/flow/u'
        
    Returns:
        bool: True if dataset is present
    """
    if len(var.split("/")) == 3:
        group_name = var.split("/")[1]
        dataset_name = var.split("/")[2]
        with h5.File(file, 'r') as f:
            try:
                if group_name in f.keys():
                    group = f[group_name]
                    if dataset_name in group.keys():
                        return True
                return False
            except KeyError:
                return False
    else:
        dataset_name = var.split("/")[1]
        with h5.File(file, 'r') as f:
            try:
                return dataset_name in f.keys()
            except KeyError:
                return False


def random_flip(les_data, dns_data, dim_mode, num_channels, verbose):
    """
    Randomly flips the data around an axis.
    
    Args:
        les_data: LES data array
        dns_data: DNS data array
        dim_mode: Dimensionality (2 or 3)
        num_channels: Number of channels
        verbose: Print flip information
        
    Returns:
        tuple: (flipped_les_data, flipped_dns_data)
    """
    les_data_temp = np.ndarray(les_data.shape)
    dns_data_temp = np.ndarray(dns_data.shape)
    
    for box in range(len(les_data)):
        if dim_mode == 3:
            flipping = np.random.randint(0, 2)
            if flipping:
                flip_by = np.random.randint(0, 3)
                if verbose:
                    print(f"Now flipping box {box} around axis {flip_by}!")
                for channel in range(num_channels):
                    les_data_temp[box][:, :, :, channel] = np.flip(
                        les_data[box][:, :, :, channel], axis=flip_by
                    )
                    dns_data_temp[box][:, :, :, channel] = np.flip(
                        dns_data[box][:, :, :, channel], axis=flip_by
                    )
            else:
                les_data_temp[box] = les_data[box]
                dns_data_temp[box] = dns_data[box]
        elif dim_mode == 2:
            flipping = np.random.randint(0, 2)
            if flipping:
                flip_by = np.random.randint(0, 2)
                if verbose:
                    print(f"Now flipping box {box} around axis {flip_by}!")
                for channel in range(num_channels):
                    les_data_temp[box][:, :, channel] = np.flip(
                        les_data[box][:, :, channel], axis=flip_by
                    )
                    dns_data_temp[box][:, :, channel] = np.flip(
                        dns_data[box][:, :, channel], axis=flip_by
                    )
            else:
                les_data_temp[box] = les_data[box]
                dns_data_temp[box] = dns_data[box]
        else:
            print("Dimensionality mode in random_flip is not 2D or 3D!")
            return None
            
    return les_data_temp, dns_data_temp


def random_rotate(les_data, dns_data, dim_mode, num_channels, verbose):
    """
    Randomly rotates the data around a random axis by 0, 90, 180 or 270 degrees.
    
    Args:
        les_data: LES data array
        dns_data: DNS data array
        dim_mode: Dimensionality (2 or 3)
        num_channels: Number of channels
        verbose: Print rotation information
        
    Returns:
        tuple: (rotated_les_data, rotated_dns_data)
    """
    les_data_temp = np.ndarray(shape=les_data.shape)
    dns_data_temp = np.ndarray(shape=dns_data.shape)
    
    for box in range(len(les_data)):
        rot_times = np.random.randint(4)
        if dim_mode == 3:
            rot_ax = np.random.randint(3)
            ax_to_plane = [(1, 2), (0, 2), (0, 1)]
            if verbose and hvd.rank() == 0:
                print(f"Rotating box {box} for {rot_times} times.")
                print(f"Rotational axis: {ax_to_plane[rot_ax]}.")
            for channel in range(num_channels):
                les_data_temp[box][:, :, :, channel] = np.rot90(
                    les_data[box][:, :, :, channel],
                    k=rot_times,
                    axes=ax_to_plane[rot_ax]
                )
                dns_data_temp[box][:, :, :, channel] = np.rot90(
                    dns_data[box][:, :, :, channel],
                    k=rot_times,
                    axes=ax_to_plane[rot_ax]
                )
        elif dim_mode == 2:
            rot_ax = np.random.randint(2)
            ax_to_plane = [(0, 1), (1, 0)]
            if verbose and hvd.rank() == 0:
                print(f"Rotating box {box} for {rot_times} times.")
                print(f"Rotational axis: {rot_ax}.")
            for channel in range(num_channels):
                les_data_temp[box][:, :, channel] = np.rot90(
                    les_data[box][:, :, channel],
                    k=rot_times, 
                    axes=ax_to_plane[rot_ax]
                )
                dns_data_temp[box][:, :, channel] = np.rot90(
                    dns_data[box][:, :, channel],
                    k=rot_times, 
                    axes=ax_to_plane[rot_ax]
                )
        else:
            if hvd.rank() == 0:
                print("Wrong dimensionality mode in random_rotate!")
            return None
            
    return les_data_temp, dns_data_temp


def vars_to_dataset_names(var_list):
    """
    Converts list of variable names to HDF5 dataset paths.
    
    Args:
        var_list: List of variable names ('u', 'v', 'w', 'p', 'T', 'RHO', etc.)
        
    Returns:
        tuple: (list of HDF5 paths, number of channels)
    """
    _real_vars = []
    var_mapping = {
        "u": "/flow/U",
        "v": "/flow/V", 
        "w": "/flow/W",
        "p": "/ps/ps_01",
        "T": "/T",
        "RHO": "/RHO",
        "OH": "/OH",
        "H2": "/H2",
        "H2O": "/H2O",
    }
    
    for v in var_list:
        if v in var_mapping:
            _real_vars.append(var_mapping[v])
        else:
            raise ValueError(f"Unknown channel received: {v}")
            
    return _real_vars, len(_real_vars)


class Flow:
    """
    Data loader for LES/DNS paired datasets.
    
    Loads paired low-resolution (LES) and high-resolution (DNS) data from HDF5 files
    and creates TensorFlow datasets for training.
    """
    
    def __init__(
        self,
        dns_dir="/hpcwork/itv/AI_tg/DNS_Isotropic/R4",
        les_dir="/hpcwork/itv/AI_tg/LES32_Isotropic",
        prefix=None,
        vars_h5=None,
        file_list=None,
        Delta=1
    ):
        """
        Initialize the Flow data loader.
        
        Args:
            dns_dir: Path to DNS HDF5 files
            les_dir: Path to LES HDF5 files  
            prefix: File prefix (e.g., 'Boxes_')
            vars_h5: List of variables to load (default: ['u', 'v', 'w'])
            file_list: Specific files to use (None = all files)
            Delta: Upsampling factor between LES and DNS
        """
        if vars_h5 is None:
            self.vars_h5 = ["u", "v", "w"]
        self.real_vars, self.num_channels = vars_to_dataset_names(vars_h5)
        
        # Normalize directory paths
        self.dns_dir = dns_dir if dns_dir.endswith('/') else dns_dir + '/'
        self.les_dir = les_dir if les_dir.endswith('/') else les_dir + '/'
        self.prefix = prefix if prefix.endswith("_") else prefix + "_"
        
        # Determine mode
        if file_list is None:
            self.mode = "all"
            self.file = None
        elif len(file_list) > 1:
            self.mode = "multiple"
            self.file = None
        elif len(file_list) == 1:
            self.mode = "single"
            file = file_list[0]
            if file.startswith('Filtered_'):
                self.file = self.prefix + file[9:]
        else:
            raise RuntimeError("You did not specify any files!")
            
        if Delta >= 1:
            self.Delta = Delta
        else:
            raise ValueError("Upsampling factor must be >= 1!")
            
        # Build file lists
        self._build_file_lists(file_list)
        self._validate_files()
        self._check_box_sizes()

    def _build_file_lists(self, file_list):
        """Build lists of DNS and LES files."""
        if file_list is not None:
            if self.mode == "single":
                self.file_list = [self.file]
            else:
                self.file_list = [self.prefix + f for f in file_list]
                
        self.common_files = []
        _dns_files = []
        _les_files = []
        self.dns_files = []
        self.les_files = []
        
        if hvd.rank() == 0:
            print("---> Checking for common files in DNS and LES directories...")
            
        for f in os.listdir(self.dns_dir):
            if f.endswith('.h5') and f.startswith(self.prefix):
                _dns_files.append(str(f))
                
        for f in os.listdir(self.les_dir):
            if f.endswith('.h5') and f.startswith(self.prefix):
                f_list = str(f).split('_')
                f_list.pop(1)
                _les_files.append("_".join(f_list))
                
        for f in _dns_files:
            if f in _les_files:
                self.common_files.append(f)
                
        if self.mode == 'all':
            self.file_list = self.common_files
            
        # Build full path lists
        for f in _dns_files:
            if self.mode == "all":
                self.dns_files.append(self.dns_dir + f)
            elif self.mode == "multiple" and f in self.file_list:
                self.dns_files.append(self.dns_dir + f)
            elif self.mode == "single" and f in self.file_list:
                self.dns_file = self.dns_dir + f
                self.dns_files.append(self.dns_file)
                
        for f in _les_files:
            if self.mode == "all":
                f_list_ = f.split('/')[-1].split('_')
                f_list_ = f_list_[:1] + ["DownsampledFiltered"] + f_list_[1:]
                self.les_files.append(self.les_dir + "_".join(f_list_))
            elif self.mode == "multiple" and f in self.file_list:
                f_list_ = f.split('/')[-1].split('_')
                f_list_ = f_list_[:1] + ["DownsampledFiltered"] + f_list_[1:]
                self.les_files.append(self.les_dir + "_".join(f_list_))
            elif self.mode == "single" and f in self.file_list:
                _les_file = self.les_dir + f.split('_')[0] + "_DownsampledFiltered_" + "_".join(f.split('_')[1:])
                self.les_file = _les_file
                self.les_files.append(self.les_file)

    def _validate_files(self):
        """Validate that all requested variables are present in files."""
        if hvd.rank() == 0:
            print("---> Checking if all variables are present in files...")
            
        if self.mode == "single":
            for rv in self.real_vars:
                if not dataset_is_present(self.dns_file, rv):
                    raise ValueError(f"DNS file {self.dns_file} does not include dataset {rv}!")
                if not dataset_is_present(self.les_file, rv):
                    raise ValueError(f"LES file {self.les_file} does not include dataset {rv}!")
        else:
            for file in self.dns_files:
                for rv in self.real_vars:
                    if not dataset_is_present(file, rv):
                        raise ValueError(f"DNS file {file} does not include dataset {rv}!")
            for file in self.les_files:
                for rv in self.real_vars:
                    if not dataset_is_present(file, rv):
                        raise ValueError(f"LES file {file} does not include dataset {rv}!")
                        
        if hvd.rank() == 0:
            print("---> All variables present!")

    def _check_box_sizes(self):
        """Check that box sizes are consistent."""
        if hvd.rank() == 0:
            print("---> Checking box sizes...")
            
        if self.mode == 'single':
            with h5.File(self.les_file, 'r') as f:
                self.les_box_shape = f[self.real_vars[0]][0].shape
                self.les_num_boxes = len(f[self.real_vars[0]])
            with h5.File(self.dns_file, 'r') as f:
                self.dns_box_shape = f[self.real_vars[0]][0].shape
                self.dns_num_boxes = len(f[self.real_vars[0]])
        else:
            first_file_dns = True
            first_file_les = True
            for fl in self.les_files:
                with h5.File(fl, 'r') as f:
                    if first_file_les:
                        self.les_box_shape = f[self.real_vars[0]][0].shape
                        self.les_num_boxes = len(f[self.real_vars[0]])
                        first_file_les = False
                    else:
                        _les_num_boxes = len(f[self.real_vars[0]])
                        self.les_num_boxes = min(self.les_num_boxes, _les_num_boxes)
                        
            for fl in self.dns_files:
                with h5.File(fl, 'r') as f:
                    if first_file_dns:
                        self.dns_box_shape = f[self.real_vars[0]][0].shape
                        self.dns_num_boxes = len(f[self.real_vars[0]])
                        first_file_dns = False
                    else:
                        _dns_num_boxes = len(f[self.real_vars[0]])
                        self.dns_num_boxes = min(self.dns_num_boxes, _dns_num_boxes)
                        
        if self.dns_num_boxes != self.les_num_boxes:
            self.dns_num_boxes = min(self.dns_num_boxes, self.les_num_boxes)
            
        if hvd.rank() == 0:
            print(f"---> Found DNS box size {self.dns_box_shape}!")
            print("---> Box sizes validated!")

    def make_dataset(
        self, 
        num_boxes=None, 
        batch_size=8, 
        repeat_count=None,
        random_transform=True, 
        verbose=False
    ):
        """
        Create a TensorFlow dataset from LES and DNS data.
        
        Args:
            num_boxes: Number of boxes to use (None = all)
            batch_size: Batch size for training
            repeat_count: Number of times to repeat dataset (None = infinite)
            random_transform: Apply random rotation/flip augmentation
            verbose: Print detailed information
            
        Returns:
            tf.data.Dataset: Paired (LES, DNS) dataset
        """
        t_0 = time.time()
        
        if num_boxes is not None:
            if num_boxes > self.dns_num_boxes or num_boxes > self.les_num_boxes:
                raise ValueError(
                    f"Requested {num_boxes} boxes but only found "
                    f"{self.dns_num_boxes} DNS and {self.les_num_boxes} LES boxes!"
                )
            self.dns_num_boxes = self.les_num_boxes = num_boxes
            
        if hvd.rank() == 0:
            print("---> Creating TensorFlow dataset from LES and DNS data!")
            
        ds = (
            self._dataset(self.les_files, num_boxes, "les"),
            self._dataset(self.dns_files, num_boxes, "dns")
        )
        
        dim_mode = len(self.dns_box_shape)
        
        if random_transform:
            if hvd.rank() == 0:
                print("---> Applying random rotation!")
            ds = random_rotate(ds[0], ds[1], dim_mode, self.num_channels, verbose)
            if hvd.rank() == 0:
                print("---> Applying random flipping!")
            ds = random_flip(ds[0], ds[1], dim_mode, self.num_channels, verbose)
            
        ds = tf.data.Dataset.from_tensor_slices(ds)
        
        if hvd.rank() == 0:
            print("---> Done creating TensorFlow dataset!")
            
        # Distributed training setup
        ds = ds.shard(hvd.size(), hvd.rank())
        
        if hvd.rank() == 0:
            print("---> Creating batches!")
            
        ds = ds.shuffle(buffer_size=self.dns_num_boxes)
        ds = ds.repeat(repeat_count)
        ds = ds.batch(batch_size, drop_remainder=True)
        ds = ds.prefetch(buffer_size=AUTOTUNE)
        
        t_1 = time.time()
        if hvd.rank() == 0:
            print(f"---> Finished creating dataset in {round(t_1 - t_0, 1)}s!")
            
        return ds

    def _dataset(self, f_list, num_boxes, data_type):
        """
        Create numpy array dataset from file list.
        
        Args:
            f_list: List of file paths
            num_boxes: Number of boxes to load
            data_type: 'dns' or 'les'
            
        Returns:
            np.ndarray: Dataset array
        """
        if data_type.lower() not in ["dns", "les"]:
            raise ValueError(f"Expected type 'LES' or 'DNS' but received {data_type}!")
            
        dim_mode = len(self.dns_box_shape)
        
        if dim_mode == 3:
            ds = np.array([[[[[]]]]])
            if data_type.lower() == "dns":
                x_box, y_box, z_box = self.dns_box_shape
            else:
                x_box, y_box, z_box = self.les_box_shape
        elif dim_mode == 2:
            ds = np.array([[[[]]]])
            if data_type.lower() == "dns":
                x_box, y_box = self.dns_box_shape
            else:
                x_box, y_box = self.les_box_shape
            z_box = 0
        else:
            raise ValueError("Dataset dimensionality must be 2D or 3D!")
            
        num_channels = self.num_channels
        
        for fl in f_list:
            if hvd.rank() == 0:
                print(f"Creating dataset from file {fl}!")
                
            with h5.File(fl, 'r') as f:
                if num_boxes is not None:
                    if dim_mode == 3:
                        data = np.empty((self.dns_num_boxes, x_box, y_box, z_box, num_channels))
                        for idx, var in enumerate(self.real_vars):
                            for b in range(self.dns_num_boxes):
                                data[b, :, :, :, idx] = f[var][b]
                    else:
                        data = np.empty((num_boxes, x_box, y_box, num_channels))
                        for idx, var in enumerate(self.real_vars):
                            for b in range(self.dns_num_boxes):
                                data[b, :, :, idx] = f[var][b]
                else:
                    if dim_mode == 3:
                        num_boxes_in_file = len(f[self.real_vars[0]])
                        data = np.empty((num_boxes_in_file, x_box, y_box, z_box, num_channels))
                        for idx, var in enumerate(self.real_vars):
                            data[:, :, :, :, idx] = f[var]
                    else:
                        num_boxes_in_file = len(f[self.real_vars[0]])
                        data = np.empty((num_boxes_in_file, x_box, y_box, num_channels))
                        for idx, var in enumerate(self.real_vars):
                            data[:, :, :, idx] = f[var]
                            
            if hvd.rank() == 0:
                print(f"Shape of data from file {fl} is {data.shape}.")
                
            if ds.size != 0:
                ds = np.append(ds, data, axis=0)
            else:
                ds = data
                
        if hvd.rank() == 0:
            print(f"Shape of dataset for all {data_type.upper()} files is {ds.shape}.")
            
        return ds
