# Data Preprocessing

This folder contains helper scripts for preparing DNS/LES HDF5 data for ZipGAN training.

The scripts are used to convert full DNS and LES flow-field snapshots into smaller paired training boxes and then combine these boxes into larger stage files.

The general workflow is:

```text
Full DNS/LES HDF5 snapshots
        |
        |  MakeBoxes_HIT.py
        v
Paired DNS/LES box files
        |
        |  Combine Snapshots.py
        v
Combined stage files for training
```

## `MakeBoxes_HIT.py`

`MakeBoxes_HIT.py` extracts smaller paired DNS and LES boxes from full flow-field snapshot files.

For each matching DNS/LES snapshot pair, the script chooses random crop positions, extracts the selected flow variables, and writes the resulting DNS and LES boxes to separate output directories.

The DNS and LES boxes correspond to the same physical region of the flow field. If downsampling is active, the LES crop position is mapped to the DNS grid using the downsampling factor `Delta`.

For example, with:

```python
crop_size = 16
Delta = 4
```

the LES box size is:

```text
16 x 16 x 16
```

and the corresponding DNS box size is:

```text
64 x 64 x 64
```

### 1. Set the input directories

Adjust the paths to the DNS and LES snapshot files:

```python
dns_files_dir = "/path/to/DNS/files/"
les_files_dir = "/path/to/LES/files/"
```

### 2. Select the files to process

The variable `files` controls which DNS files are processed:

```python
files = []
```

If the list is empty, all matching DNS/LES snapshot pairs are used.

To process only selected files, add the DNS filenames manually:

```python
files = ["output_0004730000.h5", "output_0004740000.h5"]
```

The corresponding LES files are expected to use the same filename with the prefix `DownsampledFiltered_`.

### 3. Select the HDF5 datasets

Choose which variables should be extracted from the HDF5 files:

```python
datasets = ["/flow/U", "/flow/V", "/flow/W"]
```

These datasets must exist in every processed DNS and LES file.

### 4. Set the downsampling factor

Set the downsampling factor between DNS and LES:

```python
Delta = 4
downsampling = True
```

Use `downsampling = True` if the LES data is downsampled compared to the DNS data. In this case, the script multiplies the LES crop positions by `Delta` to find the corresponding DNS crop positions.

### 5. Set the box settings

Choose how many boxes should be extracted from each snapshot pair:

```python
number_of_boxes = 100
```

Alternatively, the number of boxes can be estimated automatically:

```python
number_of_boxes = "auto"
```

Set whether 2D or 3D boxes should be extracted:

```python
dimensions = 3
```

Use `dimensions = 3` for 3D boxes or `dimensions = 2` for 2D slices.

Set the crop size on the LES grid:

```python
crop_size = 16
```

For 2D boxes, also choose the slicing plane:

```python
plane = "yz"
```

Possible values are:

```text
xy, xz, yz
```

### 6. Set the output directories

Choose where the generated DNS and LES box files should be written:

```python
target_dir_dns = os.getcwd() + "/Boxes" + str(crop_size) + "/DNS_1_4"
target_dir_les = os.getcwd() + "/Boxes" + str(crop_size) + "/LES_1_4"
```

The directories are created automatically if they do not already exist.

### 7. Run the script

After adjusting the settings, run:

```bash
python MakeBoxes_HIT.py
```

### Output

The script writes one DNS box file and one LES box file for each processed snapshot pair.

Example output structure:

```text
Boxes16/
├── DNS_1_4/
│   └── Boxes16_output_0004730000.h5
└── LES_1_4/
    └── Boxes16_DownsampledFiltered_output_0004730000.h5
```


## `CombineSnapshots.py`

`CombineSnapshots.py` combines multiple generated DNS/LES box-file pairs into larger stage files.

This script is used after `MakeBoxes_HIT.py` has created many individual DNS and LES box files. Instead of using many smaller files, the generated boxes are grouped into larger HDF5 files for training.

### 1. Prepare the folder structure

By default, the script assumes that it is executed from a directory containing two subdirectories:

```text
DNS/
LES/
```

Example:

```text
Boxes16/
├── DNS/
│   ├── Boxes16_output_0004730000.h5
│   └── Boxes16_output_0004740000.h5
└── LES/
    ├── Boxes16_DownsampledFiltered_output_0004730000.h5
    └── Boxes16_DownsampledFiltered_output_0004740000.h5
```

If the box files were written to differently named folders, for example `DNS_1_4/` and `LES_1_4/`, either rename the folders to `DNS/` and `LES/` or adjust the directory paths in the script.

The DNS files must start with `Boxes` and end with `.h5`.

For each DNS file, the script expects a corresponding LES file where `DownsampledFiltered` is inserted into the filename.

### 2. Set the number of boxes per stage

Choose the target number of boxes per combined stage file:

```python
num_boxes_stage = 8896
```

### 3. Set the downsampling factor

Set the downsampling factor between DNS and LES:

```python
Delta = 4
```

### 4. Select the HDF5 datasets

Choose which variables should be combined:

```python
real_vars = ["/flow/U", "/flow/V", "/flow/W"]
```

These datasets must exist in all DNS and LES box files.

### 5. Set the input and output directories

By default, the script uses the current working directory:

```python
home_dir = os.getcwd()
LES_target_dir = os.getcwd() + "/LES/"
DNS_target_dir = os.getcwd() + "/DNS/"
LES_dir = os.getcwd() + "/LES/"
DNS_dir = os.getcwd() + "/DNS/"
```

This means that the input files are read from `DNS/` and `LES/`, and the combined stage folders are also written inside these directories.

### 6. Run the script

Run the script from the directory that contains the `DNS/` and `LES/` folders:

```bash
python CombineSnapshots.py
```

### Output

For each stage, the script creates a new folder inside both the `DNS/` and `LES/` directories.

Example output:

```text
DNS/
└── stage_reduced_1/
    └── Boxes_Stage1.h5

LES/
└── stage_reduced_1/
    └── Boxes_DownsampledFiltered_Stage1.h5
```
