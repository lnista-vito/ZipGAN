"""
This is a simple script to compute the energy spectrum of a .h5 file using FFT
"""
import numpy as np
import h5py
from datetime import datetime
import matplotlib.pyplot as plt
import scipy.integrate as integrate
import os

def get_resolved_energy(content):
    resolved_energy = integrate.trapz(content)
    return resolved_energy


def get_E11(u, box_size):
    all_pencils = np.zeros(shape=box_size[0])
    num_pencils = 0
    for j in range(box_size[1]):
        for k in range(box_size[2]):
            u_line = u[:, j, k]
            u_star = np.fft.fft(u_line)
            u_star_conj = np.conjugate(u_star, dtype=complex)
            e_11_pencil = np.real(np.multiply(u_star, u_star_conj, dtype=complex))
            if len(all_pencils) == 0:
                all_pencils = e_11_pencil
            else:
                all_pencils = np.add(all_pencils, e_11_pencil)
            num_pencils += 1
    avg_E_11 = np.divide(all_pencils, num_pencils)
    avg_E_11_cropped = avg_E_11[:int(box_size[0]/2)]
    return avg_E_11_cropped


def get_E22(v, box_size):
    all_pencils = np.zeros(shape=box_size[1])
    num_pencils = 0
    for j in range(box_size[0]):
        for k in range(box_size[2]):
            v_line = v[j, :, k]
            v_star = np.fft.fft(v_line)
            v_star_conj = np.conjugate(v_star, dtype=complex)
            e_22_pencil = np.real(np.multiply(v_star, v_star_conj, dtype=complex))
            if len(all_pencils) == 0:
                all_pencils = e_22_pencil
            else:
                all_pencils = np.add(all_pencils, e_22_pencil)
            num_pencils += 1
    avg_E_22 = np.divide(all_pencils, num_pencils)
    avg_E_22_cropped = avg_E_22[:int(box_size[1]/2)]
    return avg_E_22_cropped


def get_E33(w, box_size):
    all_pencils = np.zeros(shape=box_size[2])
    num_pencils = 0
    for j in range(box_size[0]):
        for k in range(box_size[1]):
            w_line = w[j, k, :]
            w_star = np.fft.fft(w_line)
            w_star_conj = np.conjugate(w_star, dtype=complex)
            e_33_pencil = np.real(np.multiply(w_star, w_star_conj, dtype=complex))
            if len(all_pencils) == 0:
                all_pencils = e_33_pencil
            else:
                all_pencils = np.add(all_pencils, e_33_pencil)
            num_pencils += 1
    avg_E_33 = np.divide(all_pencils, num_pencils)
    avg_E_33_cropped = avg_E_33[:int(box_size[2]/2)]
    return avg_E_33_cropped



def energy_spectrum_from_h5(h5_path):
    """
    Read u,v,w from an HDF5 file and compute the averaged 1D energy spectrum.
    """
    with h5py.File(h5_path, "r") as f:

        flow_group = f['flow']

        u, v, w = flow_group['U'], flow_group['V'], flow_group['W']

        x_max, y_max, z_max = np.shape(u)  #Same! It's a box!

        avg_E11 = get_E11(u, (x_max, y_max, z_max))
        avg_E22 = get_E22(v, (x_max, y_max, z_max))
        avg_E33 = get_E33(w, (x_max, y_max, z_max))

    avg_Energy = (avg_E11 + avg_E22 + avg_E33) / 3

    avg_Energy = avg_Energy*((1/np.size(avg_Energy))**2)

    return avg_Energy



if __name__ == "__main__":
    main_dir = os.getcwd()

    f_size = 4
    filter_type = "Box"
    label = f"{filter_type}_fs{f_size}"

    python_h5  = main_dir + "/Python_output/Box_FS_4/Downsampled/Downsampled_PyFiltered_output_7.31000.h5"
    fortran_h5 = main_dir + "/Downsampled/DownsampledFiltered_output_7.31000.h5"

    E_py = energy_spectrum_from_h5(python_h5)
    E_f  = energy_spectrum_from_h5(fortran_h5)

    out_txt_py = os.path.join(main_dir, f"Pyavg_Energy_{label}.txt")
    out_txt_f  = os.path.join(main_dir, f"Fortran_avg_Energy_{label}.txt")

    with open(out_txt_py, "w") as ftxt:
        for val in E_py:
            ftxt.write(f"{val}\n")

    with open(out_txt_f, "w") as ftxt:
        for val in E_f:
            ftxt.write(f"{val}\n")

    plt.figure(figsize=(10, 7))
    plt.loglog(E_py, "r-", label="Python", linewidth=2)
    plt.loglog(E_f,  "b--", label="Fortran", linewidth=2)
    plt.title(f"Energy Spectra Comparison ({label})")
    plt.xlabel("k")
    plt.ylabel("E(k)")
    plt.legend()
    plt.tight_layout()

    out_png = os.path.join(main_dir, f"Spectra_compare_{label}.png")
    plt.savefig(out_png)
    print("Saved:", out_png)











