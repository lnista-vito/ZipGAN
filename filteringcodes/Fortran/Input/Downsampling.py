import h5py as h5
import numpy as np
import os

if __name__ == "__main__":
    # Settings
    output_dir = os.getcwd() + "/Downsampled/"
    input_dir = os.getcwd()
    datasets = ["/flow/U", "/flow/V", "/flow/W"]
    Delta = 8  # as multiple of dx
    # Code
    if not os.path.isdir(output_dir):
        os.makedirs(output_dir)
    f_list = []
    for f in os.listdir(input_dir):
        if f.startswith("Filtered") and f.endswith(".h5"):
            f_list.append(f)
    num_files = len(f_list)
    f_list.sort()
    for num_f ,f in enumerate(f_list):
        print("Working on file {}/{}".format(str(num_f+1), str(num_files)))
        os.chdir(input_dir)
        h5_f = h5.File(f, "r")
        nx_domain, ny_domain, nz_domain = np.shape(h5_f[datasets[0]][()])
        nx_downsampled = int(nx_domain / Delta)
        ny_downsampled = int(ny_domain / Delta)
        nz_downsampled = int(nz_domain / Delta)
        ds_downsampled = np.ndarray((nx_downsampled, ny_downsampled, nz_downsampled, len(datasets)))
        for idx, d in enumerate(datasets):
            ds_downsampled[:, :, :, idx] = h5_f[d][::Delta, ::Delta, ::Delta]
        h5_f.close()
        os.chdir(output_dir)
        f_name_out = "Downsampled" + f
        h5_out = h5.File(f_name_out, "w")
        for idx, d in enumerate(datasets):
            h5_out.create_dataset(d, data=ds_downsampled[:, :, :, idx])
        h5_out.close()

