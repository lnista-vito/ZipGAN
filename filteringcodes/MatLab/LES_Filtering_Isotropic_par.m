function data_f =  LES_Filtering_Isotropic_par(data, Delta)
Nx_fil = floor(Delta);
Ny_fil = floor(Delta);
Nz_fil = floor(Delta);

nx = size(data,1);
ny = size(data,2);
nz = size(data,3);
data_f = zeros(size(data));
parfor ii= 1: nx
    for jj= 1: ny
        for kk=1:nz
            G_tot = 0.0;
            fprintf('worker=%d, kk=%d',labindex,kk)
            for i_f = -Nx_fil: Nx_fil
                for j_f = -Ny_fil: Ny_fil
                    for k_f = -Nz_fil: Nz_fil
                        i_tmp = ii + i_f;
                        j_tmp = jj + j_f;
                        k_tmp = kk + k_f;
                        
                        r2 = (ii-i_tmp)*(ii-i_tmp)+ (jj-j_tmp)*(jj-j_tmp);
                        r2 = r2 + (kk-k_tmp)*(kk-k_tmp);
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
                        if (k_tmp > nz)
                            k_tmp = k_tmp - nz;
                        elseif( k_tmp <= 0)
                            k_tmp = k_tmp + nz;
                        end
                        data_f(ii,jj,kk) = data_f(ii,jj,kk) + data(i_tmp,j_tmp,k_tmp)*G;
                    end
                end
            end
            data_f(ii,jj,kk) = data_f(ii,jj,kk)/G_tot;
        end
    end 
end
end
