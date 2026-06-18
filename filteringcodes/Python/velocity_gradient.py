import numpy as np
import h5py
import matplotlib.pyplot as plt
import os


# Central differences (periodic)
def ddx_periodic(f, dx, axis):
    return (np.roll(f, -1, axis=axis) - np.roll(f, 1, axis=axis)) / (2.0 * dx)


# Compute velocity gradient PDFs
def velocity_gradient_pdfs(h5_path, dx=1.0, sample_max=2_000_000, seed=0):

    with h5py.File(h5_path, "r") as f:
        u = f["flow"]["U"][()]
        v = f["flow"]["V"][()]
        w = f["flow"]["W"][()]

    dudx = ddx_periodic(u, dx, axis=0)
    dudy = ddx_periodic(u, dx, axis=1)
    dudz = ddx_periodic(u, dx, axis=2)

    # flatten & subsample
    rng = np.random.default_rng(seed)

    def sample(a):
        a = a.ravel()
        if a.size > sample_max:
            idx = rng.choice(a.size, sample_max, replace=False)
            a = a[idx]
        return a

    return {
        "dudx": sample(dudx),
        "dudy": sample(dudy),
        "dudz": sample(dudz),
    }


# PDF plot
def plot_pdf_lines(ax, a, b, title, bins=300):

    lo = min(np.percentile(a, 0.5), np.percentile(b, 0.5))
    hi = max(np.percentile(a, 99.5), np.percentile(b, 99.5))

    hist_a, edges = np.histogram(a, bins=bins, range=(lo, hi), density=True)
    hist_b, _     = np.histogram(b, bins=bins, range=(lo, hi), density=True)

    centers = 0.5 * (edges[:-1] + edges[1:])

    ax.plot(centers, hist_a, "r-", lw=2, label="Python")
    ax.plot(centers, hist_b, "b--", lw=2, label="Fortran")

    ax.set_yscale("log")
    ax.set_xlabel("Velocity gradient value")
    ax.set_ylabel("PDF")
    ax.set_title(title)
    ax.grid(True)
    ax.legend()



if __name__ == "__main__":

    main_dir = os.getcwd()

    python_h5  = main_dir + "/Python_output/Box_FS_4/Downsampled/Downsampled_PyFiltered_output_7.31000.h5"
    fortran_h5 = main_dir + "/Downsampled/DownsampledFiltered_output_7.31000.h5"

    dx = 1.0  

    stats_py = velocity_gradient_pdfs(python_h5, dx=dx, seed=0)
    stats_f  = velocity_gradient_pdfs(fortran_h5, dx=dx, seed=1)

    plt.figure(figsize=(12, 4))

    ax1 = plt.subplot(1, 3, 1)
    plot_pdf_lines(ax1, stats_py["dudx"], stats_f["dudx"],
                   r"PDF of $\partial u/\partial x$")

    ax2 = plt.subplot(1, 3, 2)
    plot_pdf_lines(ax2, stats_py["dudy"], stats_f["dudy"],
                   r"PDF of $\partial u/\partial y$")

    ax3 = plt.subplot(1, 3, 3)
    plot_pdf_lines(ax3, stats_py["dudz"], stats_f["dudz"],
                   r"PDF of $\partial u/\partial z$")

    plt.suptitle("Velocity-Gradient PDFs (Downsampled Field)")
    plt.tight_layout()

    out_png = os.path.join(main_dir, "VelocityGradient_PDF_Comparison.png")
    plt.savefig(out_png)
    print("Saved:", out_png)
