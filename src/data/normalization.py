"""
Normalization utilities for ZipGAN.

Provides functions for computing and loading normalization values
for velocity and scalar fields.
"""

import numpy as np
import h5py as h5
import os
import time
import psutil
import math
import horovod.tensorflow as hvd


def dataset_is_present(file, var):
    """
    Checks if the dataset var is present in the file.
    
    Args:
        file: Path to HDF5 file
        var: Dataset name including group, e.g. '/flow/u'
        
    Returns:
        bool: True if dataset is present
    """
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


def vars_to_dataset_names(var_list):
    """
    Converts list of variable names to HDF5 dataset paths.
    
    Args:
        var_list: List of variables ('u', 'v', 'w', 'p', 'vel')
        
    Returns:
        tuple: (list of unique HDF5 paths, number of channels)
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
        elif v == "vel":
            # Special case: 'vel' means all velocity components
            _real_vars.extend(["/flow/U", "/flow/V", "/flow/W"])
        else:
            raise ValueError(f"Unknown variable: {v}")
            
    _real_vars = list(set(_real_vars))
    return _real_vars, len(_real_vars)


def compute_normalization(dns_dir, vars_h5, normalization, factor=1.0, prefix=None):
    """
    Compute normalization values from DNS data.
    
    Args:
        dns_dir: Directory containing DNS HDF5 files
        vars_h5: List of HDF5 variable paths
        normalization: Type of normalization ('velocity_components', 'variance', 'velocity_magnitude')
        factor: Scaling factor for variance normalization
        prefix: File prefix to match (e.g., 'Boxes_', 'output'). If None, matches any .h5 file.
        
    Returns:
        list: Normalization parameters [type, value1, value2, ...]
    """
    # Get list of valid DNS files
    _dns_file_list = []
    for f in os.listdir(dns_dir):
        is_valid = os.path.isfile(dns_dir + f) and f.endswith('.h5')
        
        # Apply prefix filter if specified
        if prefix is not None:
            is_valid = is_valid and f.startswith(prefix)
        else:
            # Default behavior: look for 'output' files, exclude 'box' files
            is_valid = is_valid and f.startswith('output') and "box" not in f.lower()
            
        if is_valid:
            _dns_file_list.append(dns_dir + f)
            
    # Filter files that have all required datasets
    dns_file_list = []
    for dns_f in _dns_file_list:
        all_present = True
        for ds in vars_h5:
            if not dataset_is_present(dns_f, ds):
                all_present = False
                break
        if all_present:
            dns_file_list.append(dns_f)
        elif hvd.rank() == 0:
            print(f"Removed file {dns_f.split('/')[-1]} - missing required datasets")
            
    # Determine box size based on memory constraints
    max_size_file = max(os.path.getsize(f) for f in dns_file_list)
    avail_memory = psutil.virtual_memory().available
    
    if hvd.rank() == 0:
        print(f"Max file size: {round(max_size_file * 1e-9, 2)}GB. "
              f"Available memory: {round(avail_memory * 1e-9, 2)}GB.")
              
    num_box_slices_min = math.ceil(max_size_file / avail_memory)
    
    with h5.File(dns_file_list[0], 'r') as f:
        ds_shape = f[vars_h5[0]].shape
        
    max_length_boxes = np.cbrt(ds_shape[0] ** 3 / num_box_slices_min)
    
    count = 0
    length_box = 0
    while length_box <= max_length_boxes:
        length_box = 2 ** count
        count += 1
    if length_box > max_length_boxes:
        length_box = 2 ** (count - 2)
        
    if hvd.rank() == 0:
        print(f"Using sub-boxes of length {length_box} for memory efficiency!")
        print(f"Normalizing with {normalization}!")
        
    boxes_each_dir = int(ds_shape[0] / length_box)
    
    if normalization == "velocity_components":
        return _compute_velocity_components_norm(
            dns_file_list, vars_h5, boxes_each_dir, length_box, normalization
        )
    elif normalization == "variance":
        return _compute_variance_norm(
            dns_file_list, vars_h5, ds_shape, factor, normalization
        )
    elif normalization == "velocity_magnitude":
        return _compute_velocity_magnitude_norm(
            dns_file_list, vars_h5, ds_shape, normalization
        )
    else:
        raise ValueError("Normalization must be 'velocity_components', "
                        "'velocity_magnitude' or 'variance'!")


def _compute_velocity_components_norm(dns_file_list, vars_h5, boxes_each_dir, length_box, normalization):
    """Compute min/max for velocity components."""
    min_vel = 0.0
    max_vel = 0.0
    total_num_box = boxes_each_dir ** 3
    
    for file_no, f in enumerate(dns_file_list, 1):
        current_box_no = 1
        for num_box_x in range(boxes_each_dir):
            x_start = num_box_x * length_box
            x_end = (num_box_x + 1) * length_box
            for num_box_y in range(boxes_each_dir):
                y_start = num_box_y * length_box
                y_end = (num_box_y + 1) * length_box
                for num_box_z in range(boxes_each_dir):
                    z_start = num_box_z * length_box
                    z_end = (num_box_z + 1) * length_box
                    for v in vars_h5:
                        with h5.File(f, 'r') as dns_f:
                            _max_vel = np.max(dns_f[v][x_start:x_end, y_start:y_end, z_start:z_end])
                            _min_vel = np.min(dns_f[v][x_start:x_end, y_start:y_end, z_start:z_end])
                        max_vel = max(max_vel, _max_vel)
                        min_vel = min(min_vel, _min_vel)
                    if hvd.rank() == 0:
                        print(f"Done with box {current_box_no}/{total_num_box} "
                              f"of file {file_no}/{len(dns_file_list)}!")
                    current_box_no += 1
                    
    return [normalization, min_vel, max_vel, min_vel, max_vel, min_vel, max_vel]


def _compute_variance_norm(dns_file_list, vars_h5, ds_shape, factor, normalization):
    """Compute variance-based normalization."""
    length_box = int(np.cbrt(ds_shape[0] ** 3 / 8) / 2)
    boxes_each_dir = int(ds_shape[0] / length_box)
    total_num_box = boxes_each_dir ** 3
    variance_list = []
    
    for file_no, f in enumerate(dns_file_list, 1):
        current_box_no = 1
        for num_box_x in range(boxes_each_dir):
            for num_box_y in range(boxes_each_dir):
                for num_box_z in range(boxes_each_dir):
                    x_start = num_box_x * length_box
                    x_end = (num_box_x + 1) * length_box
                    y_start = num_box_y * length_box
                    y_end = (num_box_y + 1) * length_box
                    z_start = num_box_z * length_box
                    z_end = (num_box_z + 1) * length_box
                    
                    with h5.File(f, 'r') as dns_f:
                        vel = [dns_f[v][x_start:x_end, y_start:y_end, z_start:z_end] 
                               for v in vars_h5]
                    variance_list.append(np.var(vel))
                    
                    if hvd.rank() == 0:
                        print(f"Done with box {current_box_no}/{total_num_box} "
                              f"of file {file_no}/{len(dns_file_list)}!")
                    current_box_no += 1
                    
    return [normalization, np.mean(variance_list) * factor]


def _compute_velocity_magnitude_norm(dns_file_list, vars_h5, ds_shape, normalization):
    """Compute velocity magnitude normalization."""
    length_box = int(np.cbrt(ds_shape[0] ** 3 / 8) / 2)
    boxes_each_dir = int(ds_shape[0] / length_box)
    total_num_box = boxes_each_dir ** 3
    max_vel_mag = 0.0
    min_vel_mag = float('inf')
    
    for file_no, f in enumerate(dns_file_list, 1):
        current_box_no = 1
        for num_box_x in range(boxes_each_dir):
            for num_box_y in range(boxes_each_dir):
                for num_box_z in range(boxes_each_dir):
                    x_start = num_box_x * length_box
                    x_end = (num_box_x + 1) * length_box
                    y_start = num_box_y * length_box
                    y_end = (num_box_y + 1) * length_box
                    z_start = num_box_z * length_box
                    z_end = (num_box_z + 1) * length_box
                    
                    with h5.File(f, 'r') as dns_f:
                        vel_mag = np.zeros((length_box, length_box, length_box))
                        for v in vars_h5:
                            vel_mag += np.square(dns_f[v][x_start:x_end, y_start:y_end, z_start:z_end])
                        max_vel_mag = max(max_vel_mag, np.max(vel_mag))
                        min_vel_mag = min(min_vel_mag, np.min(vel_mag))
                        
                    if hvd.rank() == 0:
                        print(f"Done with box {current_box_no}/{total_num_box} "
                              f"of file {file_no}/{len(dns_file_list)}!")
                    current_box_no += 1
                    
    return [normalization, max_vel_mag, min_vel_mag]


def load_or_compute_norm(dns_dataset=None, dns_dir=None, prefix=None, vars_h5=["vel"], norm="velocity_components"):
    """
    Load existing normalization values or compute new ones.
    
    Args:
        dns_dataset: Dataset identifier ('R0' or 'R4') - deprecated, use dns_dir instead
        dns_dir: Directory containing DNS files for normalization computation
        prefix: File prefix to match (e.g., 'Boxes_', 'output')
        vars_h5: List of variables to normalize
        norm: Normalization type
        
    Returns:
        list: Normalization parameters
    """
    if hvd.rank() == 0:
        print('Checking if normalization list is present...')
        
    if os.path.isfile('NormalizationValues.txt'):
        norm_list = []
        with open('NormalizationValues.txt', 'r') as norm_f:
            for norm_num, norm_entry in enumerate(norm_f.readlines()):
                if norm_num == 0:
                    norm_list.append(norm_entry.strip())
                else:
                    norm_list.append(float(norm_entry.strip()))
        if hvd.rank() == 0:
            print(f'Found normalization of type {norm_list[0]}!')
    else:
        if hvd.rank() == 0:
            print('No normalization values present! Computing new ones...')
            
        t_0 = time.time()
        real_vars, channels = vars_to_dataset_names(vars_h5)
        
        if channels != 3:
            raise NotImplementedError("Currently only velocity (3 channels) is supported!")
            
        # Use provided dns_dir or fall back to hardcoded paths
        if dns_dir is None:
            dataset_dirs = {
                'R0': '/hpcwork/itv/AI_tg/GaudingR0/R0/',
                'R4': '/hpcwork/itv/AI_tg/DNS_Isotropic/R4/'
            }
            if dns_dataset not in dataset_dirs:
                raise ValueError("Either dns_dir must be provided or dns_dataset must be R0 or R4!")
            dns_dir = dataset_dirs[dns_dataset]
        
        norm_list = compute_normalization(dns_dir, real_vars, normalization=norm, prefix=prefix)
        
        with open('NormalizationValues.txt', 'w+') as norm_f:
            for norm_entry in norm_list:
                norm_f.write(str(norm_entry) + '\n')
                
        delta_t = round(time.time() - t_0, 2)
        if hvd.rank() == 0:
            print(f"Made a new normalization list in {delta_t}s!")
            
    return norm_list
