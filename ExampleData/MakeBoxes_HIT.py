import h5py as h5
import numpy as np
import os
import time


def write_data(f_out_name, data, datasets_name, dim):
    h5_out = h5.File(f_out_name, "w")
    for idx_ds, ds in enumerate(datasets_name):
        if dim == 2:
            data_ds = data[:, :, :, idx_ds]
        else:
            data_ds = data[:, :, :, :, idx_ds]
        h5_out.create_dataset(ds, data=data_ds)
    h5_out.close()


def get_data(in_file, pos_list, datasets, dims, crop_size, plane):
    in_h5 = h5.File(in_file, "r")
    if dims == 2:
        data = np.ndarray((len(pos_list), crop_size, crop_size, len(datasets)))
    else:
        data = np.ndarray((len(pos_list), crop_size, crop_size, crop_size, len(datasets)))
    for idx_box, pos in enumerate(pos_list):
        x_pos, y_pos, z_pos = pos
        for idx_ds, ds in enumerate(datasets):
            if dims == 2:
                if plane.lower() == "xy":
                    # constant z:
                    data[idx_box, :, :, idx_ds] = in_h5[ds][x_pos:x_pos + crop_size,
                                                  y_pos:y_pos + crop_size, z_pos]
                elif plane.lower() == "xz":
                    # constant y:
                    data[idx_box, :, :, idx_ds] = in_h5[ds][x_pos:x_pos + crop_size,
                                                  y_pos, z_pos:z_pos + crop_size]
                else:
                    # constant x:
                    data[idx_box, :, :, idx_ds] = in_h5[ds][x_pos,
                                                  y_pos:y_pos + crop_size, z_pos:z_pos + crop_size]
            else:
                data[idx_box, :, :, :, idx_ds] = in_h5[ds][x_pos:x_pos + crop_size,
                                                 y_pos:y_pos + crop_size, z_pos:z_pos + crop_size]
    in_h5.close()
    return data


def get_random_positions(number_of_boxes, nx_les, ny_les, nz_les, dimensions, crop_size, plane,
                         Delta, downsampling=True):
    # First, ensure that boundaries are maintained
    if dimensions == 2:
        if plane.lower() == "xy" or plane.lower() == "xz":
            nx_max = nx_les - crop_size
        else:
            nx_max = nx_les
        if plane.lower() == "yz" or plane.lower() == "xy":
            ny_max = ny_les - crop_size
        else:
            ny_max = ny_les
        if plane.lower() == "xz" or plane.lower() == "yz":
            nz_max = nz_les - crop_size
        else:
            nz_max = nz_les
    else:
        nx_max = nx_les - crop_size
        ny_max = ny_les - crop_size
        nz_max = nz_les - crop_size
    boxes_pos_list_les = []
    for box_no in range(number_of_boxes):
        try:
            rand_x = np.random.randint(0, nx_max)
        except ValueError:
            rand_x = 0
        try:
            rand_y = np.random.randint(0, ny_max)
        except ValueError:
            rand_y = 0
        try:
            rand_z = np.random.randint(0, nz_max)
        except ValueError:
            rand_z = 0
        boxes_pos_list_les.append((rand_x, rand_y, rand_z))
    # Now, match these positions for DNS
    boxes_pos_list_dns = []
    if downsampling:
        for box_pos_les in boxes_pos_list_les:
            x_les, y_les, z_les = box_pos_les
            x_dns = x_les * Delta
            y_dns = y_les * Delta
            z_dns = z_les * Delta
            boxes_pos_list_dns.append((x_dns, y_dns, z_dns))
    else:
        boxes_pos_list_dns = boxes_pos_list_les
    #print("LES Pos list: ")
    #print(boxes_pos_list_les)
    #print("DNS Pos list: ")
    #print(boxes_pos_list_dns)
    return boxes_pos_list_les, boxes_pos_list_dns


def check_if_vars_present(dns_files, les_files, datasets):
    for ds in datasets:
        for fls in dns_files + les_files:
            if ds not in h5.File(fls, "r"):
                raise ValueError("Dataset {} not present in file {}!".format(ds, fls))
    print("All datasets present!")


def get_common_files(dns_dir, les_dir):
    f_list = []
    f_list_clean = []
    f_number_list = []
    for f in os.listdir(dns_dir):
        if f.endswith(".h5"):
            try:
                # output_0004730000.h5 --> 0004730000
                f_no = int(f.split("_")[-1].split(".")[0])
                f_list.append(f)
                f_number_list.append(f_no)
            except ValueError or IndexError:
                # Not the file we are looking for here
                continue
    for f in os.listdir(les_dir):
        if f.endswith(".h5"):
            try:
                # Filtered_output_0004730000.h5 --> 0004730000
                f_no = int(f.split("_")[-1].split(".")[0])
                if f_no in f_number_list:
                    f_list_clean.append("_".join(f.split("_")[1:]))
            except ValueError or IndexError:
                # Not the file we are looking for here
                continue
    f_list_clean.sort()
    print("I found " + str(len(f_list_clean)) + " common files: " + str(f_list_clean))
    return f_list_clean


def get_file_lists(f_list, les_dir, dns_dir):
    common_files = get_common_files(dns_dir, les_dir)
    les_files_with_dir = []
    dns_files_with_dir = []
    if len(f_list) == 0:
        # All files
        for f in common_files:
            les_files_with_dir.append(les_dir + "DownsampledFiltered_" + f)
            dns_files_with_dir.append(dns_dir + f)
    else:
        for f in f_list:
            if f not in common_files:
                raise ValueError(
                    "File {} not found among the common files in the DNS and LES directories you provided!".format(
                        f))
            else:
                les_files_with_dir.append(les_dir + "DownsampledFiltered_" + f)
                dns_files_with_dir.append(dns_dir + f)
    return dns_files_with_dir, les_files_with_dir


if __name__ == "__main__":
    # Settings ----------------------
    #dns_files_dir = "/hpcwork/itv/AI_tg/GaudingR0/Filtered/Box/Box_FS1/Downsampled/"
    #les_files_dir = "/hpcwork/itv/AI_tg/GaudingR0/Filtered/Box/Box_FS1/Downsampled/Filtered/Box/FS4/Downsampled/"
    dns_files_dir = "/hpcwork/itv/AI_ITV/Filter_ReL90/Delta0/"
    les_files_dir = "/hpcwork/itv/AI_ITV/Filter_ReL90/Delta4/Box/Downsampled/"
    files = []  # Leave empty for all files, otherwise, populate list with files in DNS naming convention, e.g. "output_0004730000.h5"
    datasets = ["/flow/U", "/flow/V", "/flow/W"]
    Delta = 4  # This is used as downsampling factor as well.
    downsampling = True  # Activate if boxes are downsampled
    number_of_boxes = 100  # Set to automatic to get 1.0 * number of boxes of box_size that would fit in the domain without overlap
    dimensions = 3  # 2D or 3D
    crop_size = 16  # In each direction, LES dimensions
    target_dir_dns = os.getcwd() + "/Boxes" + str(crop_size) + "/DNS_1_4"
    target_dir_les = os.getcwd() + "/Boxes" + str(crop_size) + "/LES_1_4"
    plane = 'yz'
    # Code ----------------------
    if dimensions not in [2, 3]:
        raise ValueError("Expected 2D or 3D boxes, instead got {}!".format(str(dimensions)))
    if not dns_files_dir.endswith("/"):
        dns_files_dir += "/"
    if not les_files_dir.endswith("/"):
        les_files_dir += "/"
    box_size_tuple = (crop_size,) * dimensions
    prefix = "Boxes" + str(crop_size)
    if dimensions == 2:
        if plane.lower() not in ['xy', 'yz', 'xz']:
            print("Critical Error:")
            raise ValueError(
                "Plane must be in {}, instead you entered {}!".format(str(['xy', 'yz', 'xz']),
                                                                      plane))
    dns_files, les_files = get_file_lists(files, les_files_dir, dns_files_dir)
    dns_files.sort()
    les_files.sort()
    check_if_vars_present(dns_files, les_files, datasets)
    nx_dns, ny_dns, nz_dns = np.shape(h5.File(dns_files[0], "r")[datasets[0]])
    nx_les, ny_les, nz_les = np.shape(h5.File(les_files[0], "r")[datasets[0]])
    # For now, this assumes a periodic domain (HIT):
    if not (nx_dns/nx_les) == Delta:
        print("Please check your Delta!")
        print("nx DNS: " + str(nx_dns))
        print("nx LES: " + str(nx_les))
        print("Delta: " + str(Delta))
    if not type(number_of_boxes) is int:
        if number_of_boxes.lower() == "auto":
            les_domain_size = (nx_les*ny_les*nz_les)
            if dimensions == 2:
                crop_size_vol = crop_size ** 2
            else:
                crop_size_vol = crop_size ** 3
            no_boxes = int((les_domain_size/crop_size_vol) * 1.0)
            print("Making {} number of boxes for each file...".format(str(no_boxes)))
        else:
            raise ValueError("Unexpected value for number of boxes: " + str(number_of_boxes))
    else:
        no_boxes = number_of_boxes
    os.makedirs(target_dir_dns, exist_ok=True)
    os.makedirs(target_dir_les, exist_ok=True)
    for f_idx in range(len(dns_files)):
        t_0 = time.time()
        print("Getting random positions...")
        random_pos_les, random_pos_dns = get_random_positions(no_boxes, nx_les, ny_les, nz_les,
                                                              dimensions, crop_size, plane, Delta,
                                                              downsampling)
        dns_f = dns_files[f_idx]
        print("Working on file DNS file {}".format(dns_f.split("/")[-1]))
        dns_data = get_data(dns_f, random_pos_dns, datasets, dimensions, crop_size*Delta, plane)
        os.chdir(target_dir_dns)
        write_data(prefix + "_" + dns_f.split("/")[-1], dns_data, datasets, dimensions)
        les_f = les_files[f_idx]
        print("Working on file LES file {}".format(les_f.split("/")[-1]))
        les_data = get_data(les_f, random_pos_les, datasets, dimensions, crop_size, plane)
        os.chdir(target_dir_les)
        write_data(prefix + "_" + les_f.split("/")[-1], les_data, datasets, dimensions)
        delta_t = time.time() - t_0
        print("Set of LES and DNS file took {}s".format(str(round(delta_t, 2))))
    print("Done!")

