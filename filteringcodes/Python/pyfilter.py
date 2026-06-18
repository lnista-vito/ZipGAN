import h5py as h5
import numpy as np
import os
from scipy.ndimage import gaussian_filter, uniform_filter, fourier_uniform, generic_filter
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import scipy.integrate as integrate
import math
from datetime import datetime

def Box_filter(dns,bf_size):
    dmax, dmin = np.max(dns), np.min(dns)
    fig, [ax1,ax2] = plt.subplots(1,2, figsize=(12,4))
    mid = int((np.shape(dns)[2])/2)
    c1 = ax1.contourf(dns[:,:,mid], cmap=cm.coolwarm, vmin=dmin, vmax=dmax)
    fig.colorbar(c1,ax=ax1)
    ax1.set_title('DNS')

    fil_dns = uniform_filter(dns,size=bf_size, mode='wrap')
    
    c2 = ax2.contourf(fil_dns[:,:,mid], cmap=cm.coolwarm, vmin=dmin, vmax=dmax)
    fig.colorbar(c2,ax=ax2)
    ax2.set_title('Box Filter Size %d' %((bf_size-1)/2))
    plt.savefig(output_dir+'Filtered_dns_centerslice.png')
    plt.close(fig)
    return fil_dns

def Gaussian_filter_weights(dr,f_size):
    delta = 2*f_size*dr
    w = np.zeros(shape=(2*f_size+1,2*f_size+1,2*f_size+1), dtype=np.float32)
    for i in range(-f_size,f_size+1):
        for j in range(-f_size,f_size+1):
            for k in range(-f_size,f_size+1):
                dx_tmp = i*dr
                dy_tmp = j*dr
                dz_tmp = k*dr
                r2 = dx_tmp*dx_tmp + dy_tmp*dy_tmp + dz_tmp*dz_tmp
                w[i+f_size,j+f_size,k+f_size] = np.sqrt(6/(math.pi*delta*delta))*np.exp((-6*r2)/(delta*delta))
    return w

def Gaussian_filter_func(inp,weights,f_size):
    weights = weights.flatten()
    return np.sum(inp*weights*(1/np.sum(weights)))

def Gaussian_filter(dns,dr,f_size):
    dmax, dmin = np.max(dns), np.min(dns)
    mid = int((np.shape(dns)[2])/2)
    fig, [ax1,ax2] = plt.subplots(1,2, figsize=(12,4))
    c1 = ax1.contourf(dns[:,:,mid], cmap=cm.coolwarm, vmin=dmin, vmax=dmax)
    fig.colorbar(c1,ax=ax1)
    ax1.set_title('DNS')

    weights = Gaussian_filter_weights(dr, f_size)

    fil_dns = generic_filter(dns,Gaussian_filter_func,size=(2*f_size+1), mode='wrap', extra_arguments=(weights,f_size))

    c2 = ax2.contourf(fil_dns[:,:,mid], cmap=cm.coolwarm, vmin=dmin, vmax=dmax)
    fig.colorbar(c2,ax=ax2)
    ax2.set_title('Gaussian Filter Size %f' %(2*f_size*dr))
    plt.savefig(output_dir+'Filtered_dns_centerslice.png')
    plt.close(fig)
    return fil_dns

def Spectral_filter(dns,Kc):
    dmax, dmin = np.max(dns), np.min(dns)
    mid = int((np.shape(dns)[2])/2)
    fig = plt.figure()
    c = plt.contourf(dns[:,:,mid], cmap=cm.coolwarm, vmin=dmin, vmax=dmax)
    fig.colorbar(c)
    plt.title('DNS')
    plt.savefig(output_dir+'dns_slice.png')
    plt.close(fig)

    dns_fft = np.fft.rfftn(dns)
    
    dns_fftshift = np.fft.fftshift(dns_fft)

    fig = plt.figure()
    c = plt.contourf(np.abs(dns_fftshift[:,:,mid]), cmap=cm.coolwarm)
    fig.colorbar(c)
    plt.savefig(output_dir+'magnitude_spectrum.png')
    plt.close(fig)

    row, col, depth = np.shape(dns_fftshift)
    crow, ccol, cdepth = row//2, col//2, depth//2
    mask = np.zeros_like(dns_fftshift)

    x, y, z = np.ogrid[:row,:col,:depth]
    mask_area = (x-crow)**2+(y-ccol)**2+(z-cdepth)**2 < Kc*Kc
    mask[mask_area] = 1

    dns_fftshift = dns_fftshift*mask

    dns_fft_filtered = np.fft.ifftshift(dns_fftshift)
    fil_dns = np.fft.irfftn(dns_fft_filtered)

    fig = plt.figure()
    c = plt.contourf(fil_dns[:,:,mid], cmap=cm.coolwarm, vmin=dmin, vmax=dmax)
    fig.colorbar(c)
    plt.title('Spectral Filter Kc %d' %(Kc))
    plt.savefig(output_dir+'Filtered_dns_centerslice.png')
    plt.close(fig)
    return fil_dns


if __name__ == "__main__":

    start_time = datetime.now()
    # Specify path to files containing DNS files and variables list
    dns_dir = np.loadtxt('filenames.txt',dtype=str)
    var_list = np.loadtxt('var_names.txt',dtype=str)
    
    f_size = 4                                                 # Set the filter size here
                                                               
    filter_type = 'Box'                                        # Set filter type here
                                                               # Choices - Box, Gaussian, Spectral (Use these names only)

    FHIT = True                                                # Fully homogeneous isotropic turbulence (periodic in all directions)    

    print('Applying %s Filter' %(filter_type), "\nFilter size choosen - ",f_size)
    outname = "/Python_output/"+str(filter_type)+"_FS_"+str(f_size)+"/"
    output_dir = os.getcwd() + outname
    print('\nOutput directory: ',output_dir)

    if not os.path.isdir(output_dir):
        os.makedirs(output_dir)

    print('\nStarted Filtering')
    # Filtering the files
    if np.shape(dns_dir)==():
        dns_dir = [str(dns_dir)]          # For iterating over 0d array
    for fidx,fname in enumerate(dns_dir):    
        dns_h5 = h5.File(fname, "r")
        nx,ny,nz = dns_h5[var_list[0]].shape
        dr = 2*math.pi/nx                                        # Mesh width dr = 2*pi/nx
        dns_data = np.empty(shape=(nx,ny,nz,len(var_list)))
        fil_dns_data = np.empty(shape=(nx,ny,nz,len(var_list)))

        for vidx,var in enumerate(var_list):
            dns_data[:, :, :, vidx] = dns_h5[var][:, :, :]

            if(filter_type == 'Box'):
                boxfilter_size = 2* f_size + 1
                fil_dns_data[:, :, :, vidx] = Box_filter(dns_data[:, :, :, vidx],boxfilter_size)

            if(filter_type == 'Gaussian'):
                fil_dns_data[:, :, :, vidx] = Gaussian_filter(dns_data[:, :, :, vidx], dr, f_size)

            if(filter_type == 'Spectral'):
                delta = 2*f_size*dr
                Kc = int(math.pi/delta)                               # kc = pi/delta, cutoff frequency
                fil_dns_data[:, :, :, vidx] = Spectral_filter(dns_data[:, :, :, vidx],Kc)

        dns_h5.close()

        fil_dns_name = output_dir + 'PyFiltered_' + fname.split('/')[-1]

        fil_dns_h5 = h5.File(fil_dns_name, "w")
        for vidx, var in enumerate(var_list):
            fil_dns_h5.create_dataset(var, data=fil_dns_data[:, :, :, vidx])

        fil_dns_h5.close()
        
        print('File number ', fidx+1, 'out of ',len(dns_dir),'filtered')
           
    print('\nStarted Downsampling')

    # Downsampling the files
    downsample_input = output_dir
    downsample_dir = downsample_input + "/Downsampled/"
    datasets = ["/flow/U", "/flow/V", "/flow/W"]

    Downsample_factor = 2*f_size 

    if not os.path.isdir(downsample_dir):
        os.makedirs(downsample_dir)
    f_list = []
    for f in os.listdir(downsample_input):
        if f.startswith("PyFiltered") and f.endswith(".h5"):
            f_list.append(f)
    num_files = len(f_list)
    f_list.sort()
    for num_f ,f in enumerate(f_list):
        print("Working on file {}/{}".format(str(num_f+1), str(num_files)))
        os.chdir(downsample_input)
        h5_f = h5.File(f, "r")
        nx_domain, ny_domain, nz_domain = np.shape(h5_f[datasets[0]][()])
        nx_downsampled = int(nx_domain / Downsample_factor)
        ny_downsampled = int(ny_domain / Downsample_factor)
        nz_downsampled = int(nz_domain / Downsample_factor)
        ds_downsampled = np.ndarray((nx_downsampled, ny_downsampled, nz_downsampled, len(datasets)))
        for idx, d in enumerate(datasets):
            if FHIT:
                ds_downsampled[:, :, :, idx] = h5_f[d][:-1, :-1, :-1][::Downsample_factor, ::Downsample_factor, ::Downsample_factor]
            else:
                ds_downsampled[:, :, :, idx] = h5_f[d][::Downsample_factor, ::Downsample_factor, ::Downsample_factor]
        h5_f.close()
        os.chdir(downsample_dir)
        f_name_out = "Downsampled_" + f
        h5_out = h5.File(f_name_out, "w")
        for idx, d in enumerate(datasets):
            h5_out.create_dataset(d, data=ds_downsampled[:, :, :, idx])
        h5_out.close()   


    time_elapsed = datetime.now() - start_time 
    print('\nTime elapsed (hh:mm:ss.ms) {}'.format(time_elapsed))
    
    