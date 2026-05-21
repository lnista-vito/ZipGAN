function data_f =  LES_Filtering_Isotropic_par2(data, G, Nx_fil, Ny_fil, Nz_fil)

% We will loop only on dim/nbox nodes in x-, y- and z-direction
nx = size(data,1);
ny = size(data,2);
nz = size(data,3);
data_f = zeros(nx-2*Nx_fil, ny-2*Ny_fil, nz-2*Nz_fil);

%compute G
G_tot = sum(sum(sum(G)));
G_tot = 1/G_tot;
tic
parfor ii= 1:nx-2*Nx_fil
    tmp =zeros(ny-2*Ny_fil, nz-2*Nz_fil);
    for jj= 1: ny-2*Ny_fil
        for kk=1:nz-2*Nz_fil
            tmp(jj,kk) = sum(sum(sum(data(ii:ii+2*Nx_fil, jj:jj+2*Ny_fil, kk:kk+2*Nz_fil).*G)));
            tmp(jj,kk) = tmp(jj,kk)*G_tot;
        end
    end
    data_f(ii,:,:)  = tmp;
end
 toc
end