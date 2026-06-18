import h5py as h5
import numpy as np
import os
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib
matplotlib.use('Agg')

if __name__ == "__main__":
    # Settings
    output_dir = os.getcwd() + "/Downsampled/"
    input_dir = os.getcwd()
    datasets = ["/data/RHO", "/data/rhoUi", "/data/rhoVi", "/data/rhoWi", "/data/rhoC", "/data/rhoUiC", "/data/rhoViC", "/data/rhoWiC", "/data/rhoZMIX"]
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
    for num_f, f in enumerate(f_list):
        print("Working on file {}/{}: {}".format(str(num_f + 1), str(num_files), f))
        os.chdir(input_dir)
        h5_f = h5.File(f, "r")
        # 454, 316, 86
        nx_domain, ny_domain, nz_domain = np.shape(h5_f[datasets[0]][()])
        # Crop boundaries in non-periodic directions: 450, 312, 86 (Delta = 4)
        nx_domain -= Delta*2
        ny_domain -= Delta*2
        nz_domain -= Delta*2
        nx_downsampled = int(nx_domain / Delta) 
        ny_downsampled = int(ny_domain / Delta) 
        nz_downsampled = int(nz_domain / Delta) 
        ds_downsampled = np.ndarray((nx_downsampled, ny_downsampled, nz_downsampled, len(datasets)))
        print(np.shape(ds_downsampled))

        RHO = h5_f["/data/RHO"][int(Delta/2):nx_domain:Delta, int(Delta/2):ny_domain:Delta, int(Delta/2):nz_domain:Delta]
        rhoUi = h5_f["/data/rhoUi"][int(Delta/2):nx_domain:Delta, int(Delta/2):ny_domain:Delta, int(Delta/2):nz_domain:Delta]
        rhoVi = h5_f["/data/rhoVi"][int(Delta/2):nx_domain:Delta, int(Delta/2):ny_domain:Delta, int(Delta/2):nz_domain:Delta]
        rhoWi = h5_f["/data/rhoWi"][int(Delta/2):nx_domain:Delta, int(Delta/2):ny_domain:Delta, int(Delta/2):nz_domain:Delta]
        rhoH2 = h5_f["/data/rhoH2"][int(Delta/2):nx_domain:Delta, int(Delta/2):ny_domain:Delta, int(Delta/2):nz_domain:Delta]
        rhoH2O = h5_f["/data/rhoH2O"][int(Delta/2):nx_domain:Delta, int(Delta/2):ny_domain:Delta, int(Delta/2):nz_domain:Delta]
        rhoZMIX = h5_f["/data/rhoZMIX"][int(Delta/2):nx_domain:Delta, int(Delta/2):ny_domain:Delta, int(Delta/2):nz_domain:Delta]
        Ui = h5_f["/data/Ui"][int(Delta/2):nx_domain:Delta, int(Delta/2):ny_domain:Delta, int(Delta/2):nz_domain:Delta]
        Vi = h5_f["/data/Vi"][int(Delta/2):nx_domain:Delta, int(Delta/2):ny_domain:Delta, int(Delta/2):nz_domain:Delta]
        Wi = h5_f["/data/Wi"][int(Delta/2):nx_domain:Delta, int(Delta/2):ny_domain:Delta, int(Delta/2):nz_domain:Delta]
        H2 = h5_f["/data/H2"][int(Delta/2):nx_domain:Delta, int(Delta/2):ny_domain:Delta, int(Delta/2):nz_domain:Delta]
        H2O = h5_f["/data/H2O"][int(Delta/2):nx_domain:Delta, int(Delta/2):ny_domain:Delta, int(Delta/2):nz_domain:Delta]
        ZMIX = h5_f["/data/ZMIX"][int(Delta/2):nx_domain:Delta, int(Delta/2):ny_domain:Delta, int(Delta/2):nz_domain:Delta]

        """
        # --------------------------------
        # Plots directory # --------------
        current_dir = os.getcwd()
        plot_dir = current_dir + '/plots'
        os.makedirs(plot_dir, exist_ok=True)

        fig, axs = plt.subplots(1, 1, figsize=(15, 9), sharey=False)
        axs.set_aspect('equal')
        pcm = plt.pcolormesh(RHO[:,:,15], cmap=cm.Spectral)
        #ax.set_aspect('equal')
        plt.savefig(plot_dir + '/' + 'rho.png')

        fig, axs = plt.subplots(1, 1, figsize=(15, 9), sharey=False)
        axs.set_aspect('equal')
        pcm = plt.pcolormesh(Ui[:,:,15], cmap=cm.Spectral)
        plt.savefig(plot_dir + '/' + 'Ui.png')
        
        fig, axs = plt.subplots(1, 1, figsize=(15, 9), sharey=False)
        axs.set_aspect('equal')
        pcm = plt.pcolormesh(Vi[:,:,15], cmap=cm.Spectral)
        plt.savefig(plot_dir + '/' + 'Vi.png')

        fig, axs = plt.subplots(1, 1, figsize=(15, 9), sharey=False)
        axs.set_aspect('equal')
        pcm = plt.pcolormesh(Wi[:,:,15], cmap=cm.Spectral)
        plt.savefig(plot_dir + '/' + 'Wi.png')

        fig, axs = plt.subplots(1, 1, figsize=(15, 9), sharey=False)
        axs.set_aspect('equal')
        pcm = plt.pcolormesh(C[:,:,15], cmap=cm.Spectral)
        plt.savefig(plot_dir + '/' + 'C.png')

        fig, axs = plt.subplots(1, 1, figsize=(15, 9), sharey=False)
        axs.set_aspect('equal')
        pcm = plt.pcolormesh(ZMIX[:,:,15], cmap=cm.Spectral)
        plt.savefig(plot_dir + '/' + 'ZMIX.png')
        
        fig, axs = plt.subplots(1, 1, figsize=(15, 9), sharey=False)
        axs.set_aspect('equal')
        pcm = plt.pcolormesh(RHOUi[:,:,15], cmap=cm.Spectral)
        plt.savefig(plot_dir + '/' +'rhoUi.png')
        
        fig, axs = plt.subplots(1, 1, figsize=(15, 9), sharey=False)
        axs.set_aspect('equal')
        pcm = plt.pcolormesh(RHOVi[:,:,15], cmap=cm.Spectral)
        plt.savefig(plot_dir + '/' +'rhoVi.png')

        fig, axs = plt.subplots(1, 1, figsize=(15, 9), sharey=False)
        axs.set_aspect('equal')
        pcm = plt.pcolormesh(RHOWi[:,:,15], cmap=cm.Spectral)
        plt.savefig(plot_dir + '/' +'rhoWi.png')

        fig, axs = plt.subplots(1, 1, figsize=(15, 9), sharey=False)
        axs.set_aspect('equal')
        pcm = plt.pcolormesh(RHOZMIX[:,:,15], cmap=cm.Spectral)
        plt.savefig(plot_dir + '/' +'rhoZMIX.png')

        fig, axs = plt.subplots(1, 1, figsize=(15, 9), sharey=False)
        axs.set_aspect('equal')
        pcm = plt.pcolormesh(RHOC[:,:,15], cmap=cm.Spectral)
        plt.savefig(plot_dir + '/' +'rhoC.png')
        """

        U_favre = np.divide(rhoUi, RHO, order="F")
        V_favre = np.divide(rhoVi, RHO, order="F")
        W_favre = np.divide(rhoWi, RHO, order="F")
        H2_favre = np.divide(rhoH2, RHO, order="F")
        H2O_favre = np.divide(rhoH2O, RHO, order="F")
        ZMIX_favre = np.divide(rhoZMIX, RHO, order="F")

        print("max U: ", np.max(U_favre))
        print("min U: ", np.min(U_favre))

        print("max V: ", np.max(V_favre))
        print("min V: ", np.min(V_favre))

        print("max W: ", np.max(W_favre))
        print("min W: ", np.min(W_favre))

        print("max H2: ", np.max(H2_favre))
        print("min H2: ", np.min(H2_favre))

        print("max H2O: ", np.max(H2O_favre))
        print("min H2O: ", np.min(H2O_favre))

        print("max ZMIX: ", np.max(ZMIX_favre))
        print("min ZMIX: ", np.min(ZMIX_favre))

        """
        fig, axs = plt.subplots(1, 1, figsize=(15, 9), sharey=False)
        axs.set_aspect('equal')
        pcm = plt.pcolormesh(U_favre[:,:,15], cmap=cm.Spectral)
        plt.savefig(plot_dir + '/' + 'U_favre.png')

        fig, axs = plt.subplots(1, 1, figsize=(15, 9), sharey=False)
        axs.set_aspect('equal')
        pcm = plt.pcolormesh(V_favre[:,:,15], cmap=cm.Spectral)
        plt.savefig(plot_dir + '/' + 'V_favre.png')

        fig, axs = plt.subplots(1, 1, figsize=(15, 9), sharey=False)
        axs.set_aspect('equal')
        pcm = plt.pcolormesh(W_favre[:,:,15], cmap=cm.Spectral)
        plt.savefig(plot_dir + '/' + 'W_favre.png')

        fig, axs = plt.subplots(1, 1, figsize=(15, 9), sharey=False)
        axs.set_aspect('equal')
        pcm = plt.pcolormesh(C_favre[:,:,15], cmap=cm.Spectral)
        plt.savefig(plot_dir + '/' + 'C_favre.png')

        fig, axs = plt.subplots(1, 1, figsize=(15, 9), sharey=False)
        axs.set_aspect('equal')
        pcm = plt.pcolormesh(ZMIX_favre[:,:,15], cmap=cm.Spectral)
        plt.savefig(plot_dir + '/' + 'ZMIX_favre.png')
        """

        #for idx, d in enumerate(datasets):
        #    if idx == 0:
        #        print(idx)
        #        print(d)
        #        ds_downsampled[:, :, :, idx] = h5_f[d][int(Delta / 2):nx_domain:Delta, int(Delta / 2):ny_domain:Delta, int(Delta / 2):nz_domain:Delta]
        #    else:
        #        print(idx)
        #        print(d)
        #        ds_downsampled[:, :, :, idx] = np.divide(h5_f[d][int(Delta / 2):nx_domain:Delta, int(Delta / 2):ny_domain:Delta, int(Delta / 2):nz_domain:Delta], h5_f["/data/RHO"][int(Delta / 2):nx_domain:Delta, int(Delta / 2):ny_domain:Delta, int(Delta / 2):nz_domain:Delta], order="F")

        h5_f.close()
        
        os.chdir(output_dir)
        f_name_out = "Downsampled" + f
        h5_out = h5.File(f_name_out, "w")

        h5_out.create_dataset(name="/data/RHO", data=RHO)
        h5_out.create_dataset(name="/data/U_favre", data=U_favre)
        h5_out.create_dataset(name="/data/V_favre", data=V_favre)
        h5_out.create_dataset(name="/data/W_favre", data=W_favre)
        h5_out.create_dataset(name="/data/H2_favre", data=H2_favre)
        h5_out.create_dataset(name="/data/H2O_favre", data=H2O_favre)
        h5_out.create_dataset(name="/data/ZMIX_favre", data=ZMIX_favre)

        h5_out.close()
