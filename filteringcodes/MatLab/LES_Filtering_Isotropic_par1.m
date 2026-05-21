function data_f =  LES_Filtering_Isotropic_par1(data, dim, Delta,Nx_fil, Ny_fil, Nz_fil)
dr = pi/dim;
% We will loop on all grids in x-direction
nx = size(data,1);
% We will loop on all grids in x-direction
ny = size(data,2);
% We will loop only on dim/nbox nodes in z-direction
% So we should set start to Nz_fil+1 and end to nz-Nz_fil
nz = size(data,3);
data_f = zeros(nx, ny, nz-2*Nz_fil);
parfor (ii= 1: nx,24)
    for jj= 1: ny
        for kk=1:nz-2*Nz_fil
            G_tot = 0.0;
            for i_f = -Nx_fil: Nx_fil
                for j_f = -Ny_fil: Ny_fil
                    for k_f = -Nz_fil: Nz_fil
                        i_tmp = ii + i_f;
                        j_tmp = jj + j_f;
                        k_tmp = kk + k_f;
                        dx = (ii-i_tmp)*dr;
                        dy = (jj-j_tmp)*dr;
                        dz = (kk-k_tmp)*dr;
                        r2 = dx*dx + dy*dy + dz*dz;
                        G = sqrt(6/(pi*Delta*Delta))*exp(-6*r2/(Delta*Delta));
                        G_tot = G_tot + G;
                        %periodic boundaries
                        if (i_tmp > nx)
                            i_tmp = i_tmp - nx;
                        elseif( i_tmp <= 0)
                            i_tmp = i_tmp + nx;
                        end
                        if (j_tmp > ny)
                            j_tmp = j_tmp - ny;
                        elseif( j_tmp <= 0)
                            j_tmp = j_tmp + ny;
                        end
                        %if (k_tmp > nz)
                        %    k_tmp = k_tmp - nz;
                        %elseif( k_tmp <= 0)
                        %    k_tmp = k_tmp + nz;
                        %end
                        data_f(ii,jj,kk) = data_f(ii,jj,kk) + data(i_tmp,j_tmp,k_tmp)*G;
                    end
                end
            end
            data_f(ii,jj,kk) = data_f(ii,jj,kk)/G_tot;
        end
    end 
end
end