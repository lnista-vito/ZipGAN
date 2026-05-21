function Create_LES_files3_par(nbox)
    %nbox = 1;
    dim =2048;
    dr = 2*pi/dim;
    scale = 4;
    Delta = pi/16/scale;
    box_tot = 16;
    Nx = dim;
    Ny = dim;
    Nz = linspace(0,dim, box_tot+1);%
    Nx_fil = 32;
    Ny_fil = 32;
    Nz_fil = 32;
    
    Nz_min = Nz-Nz_fil+1;
    Nz_max = Nz+Nz_fil;
    
    Nz_min = Nz_min(1:box_tot);
    Nz_max = Nz_max(2:box_tot+1);
    
    datasets = {'/ps/ps_01', '/flow/u', '/flow/v', '/flow/w',...
        '/flow/z1', '/flow/z2', '/flow/z3'};
    directory = '/hpcwork/itv/dd734732/R4/';
    filenames = {'output_0000810123', ...
        'output_0000820000',...
        'output_0000840000',...
        'output_0000860000',...
        'output_0000880000',...
        'output_0000900000',...
        'output_0000920000',...
        'output_0000940000',...
        'output_0000960000',...
        'output_0000980000'
        };
    
    G=zeros(2*Nx_fil+1,2*Ny_fil+1,2*Nz_fil+1);
    for i_f = -Nx_fil: Nx_fil
        for j_f = -Ny_fil: Ny_fil
            for k_f = -Nz_fil: Nz_fil
                dx = i_f*dr;
                dy = j_f*dr;
                dz = k_f*dr;
                r2 = dx*dx + dy*dy + dz*dz;
                G(i_f+ Nx_fil+1,j_f+ Ny_fil+1,k_f+ Nz_fil+1)= sqrt(6/(pi*Delta*Delta))*exp(-6*r2/(Delta*Delta));
            end
        end
    end
    
    
    tic
    for ds = 1: 1%size(datasets,2)
        for fs= 8: 8%size(filenames,2)
            ds_avail = {};
            %ds_avail1 = {};
            %ds_avail2 = {};
            h5_fname =  sprintf('%s%s.h5',directory,filenames{fs});
            fprintf('filename = %s, dataset= %s, box= %d\n', h5_fname,datasets{ds},nbox)
            if (nbox== 1)
                start_idx = [1,1,1];
                dim_idx = [Nx,Ny,Nz_max(nbox)];
                data1 = h5read(h5_fname,datasets{ds},start_idx, dim_idx);
                start_idx = [1,1,dim-Nz_fil+1];
                dim_idx = [Nx,Ny,Nz_fil];
                data2 = h5read(h5_fname,datasets{ds},start_idx, dim_idx);
                data = cat(3,data2,data1);
                clear data1 data2
            elseif (nbox==box_tot)
                start_idx = [1,1,Nz_min(nbox)];
                dim_idx = [Nx,Ny,dim-Nz_min(nbox)+1];
                data1 = h5read(h5_fname,datasets{ds},start_idx, dim_idx);
                start_idx = [1,1,1];
                dim_idx = [Nx,Ny,Nz_fil];
                data2 = h5read(h5_fname,datasets{ds},start_idx, dim_idx);
                data = cat(3,data1,data2);
                clear data1 data2
            else
                 start_idx = [1,1, Nz_min(nbox)];
                 dim_idx =[Nx,Ny, Nz_max(nbox)-Nz_min(nbox)+1];
                 data = h5read(h5_fname,datasets{ds},start_idx, dim_idx);
            end
            data = Copy_Periodic_BC(data, [1,2], [Nx_fil,Ny_fil]);
            
            ds_name = sprintf('%s_f',datasets{ds});
            h5_fname = sprintf('outputs_f32/%s_f.h5',filenames{fs});
            %h5_fname_nbox1 = sprintf('test232/%s_%d_f1.h5',filenames{fs},nbox);
            %h5_fname_nbox2 = sprintf('test232/%s_%d_f2.h5',filenames{fs},nbox);
            %h5_test_name = 'test232/test.h5';%
            if isfile(h5_fname)
                h5_info = h5info(h5_fname);
                count = 1;
                for jj=1:size(h5_info.Groups,1)
                    for ii=1:size(h5_info.Groups(jj).Datasets,1)
                        GroupN = h5_info.Groups(jj).Name;
                        DatasetN = h5_info.Groups(jj).Datasets(ii).Name;
                        ds_avail{count} = sprintf("%s/%s",GroupN,DatasetN);
                        count = count + 1;
                    end
                end
                if ~any(strcmp(string(ds_avail),ds_name))
                    h5create(h5_fname,ds_name,[dim,dim,dim]);
                end
            else
                h5create(h5_fname,ds_name,[dim,dim,dim]);
            end
            
%             if isfile(h5_test_name)
%                 h5_info1 = h5info(h5_test_name);
%                 count1 = 1;
%                 for jj=1:size(h5_info1.Groups,1)
%                     for ii=1:size(h5_info1.Groups(jj).Datasets,1)
%                         GroupN1 = h5_info1.Groups(jj).Name;
%                         DatasetN1 = h5_info1.Groups(jj).Datasets(ii).Name;
%                         ds_avail1{count1} = sprintf("%s/%s",GroupN1,DatasetN1);
%                         count1 = count1 + 1;
%                     end
%                 end
%                 if ~any(strcmp(string(ds_avail1),ds_name))
%                     h5create(h5_test_name,ds_name,[dim,dim,dim]);%
%                 end
%             else
%                 h5create(h5_test_name,ds_name,[dim,dim,dim]);%
%             end
            
%             if isfile(h5_fname_nbox1)
%                 h5_info = h5info(h5_fname_nbox1);
%                 count = 1;
%                 for jj=1:size(h5_info.Groups,1)
%                     for ii=1:size(h5_info.Groups(jj).Datasets,1)
%                         GroupN = h5_info.Groups(jj).Name;
%                         DatasetN = h5_info.Groups(jj).Datasets(ii).Name;
%                         ds_avail2{count} = sprintf("%s/%s",GroupN,DatasetN);
%                         count = count + 1;
%                     end
%                 end
%                 if ~any(strcmp(string(ds_avail2),ds_name))
%                     h5create(h5_fname_nbox1,ds_name,[Nx,Ny/2,dim/box_tot]);
%                     h5create(h5_fname_nbox2,ds_name,[Nx,Ny/2,dim/box_tot]);
%                 end
%             else
%                 h5create(h5_fname_nbox1,ds_name,[Nx,Ny/2,dim/box_tot]);
%                 h5create(h5_fname_nbox2,ds_name,[Nx,Ny/2,dim/box_tot]);
%             end
            
            disp('computing filtered data')
            disp(size(data))
            data_parts=16;
            sizeP_y = dim/data_parts;
            for i_p=1:data_parts
                if (i_p == 1)
                    fprintf('data_part: %d\n',i_p)
                    data1 = data(:,1:sizeP_y+2*Ny_fil,:);
                    fprintf('size of data_part %d: %d %d %d\n',i_p,size(data1))
                    mydata = LES_Filtering_Isotropic_par2(data1, G, Nx_fil, Ny_fil, Nz_fil);
                    %mydata1 = data1(Nx_fil+1:size(data1,1)-Nx_fil,Ny_fil+1:size(data1,2)-Ny_fil,Nz_fil+1:size(data1,3)-Nz_fil);%
                    clear data1
                    fprintf('size of mydata at P%d: %d %d %d\n',i_p,size(mydata))
                    h5write(h5_fname,ds_name,mydata,[1,1,Nz_min(nbox)+Nz_fil], [Nx,dim/data_parts,dim/box_tot]);
                    %h5write(h5_fname_nbox1,ds_name,mydata);
                    %h5write(h5_test_name,ds_name,mydata1,[1,1,Nz_min(nbox)+Nz_fil], [Nx,dim/2,dim/box_tot]);%
                    clear mydata
                elseif (i_p==data_parts)
                    fprintf('data_part: %d\n',i_p)
                    data1 = data(:,(i_p-1)*sizeP_y+1:end,:);
                    fprintf('size of data_part %d: %d %d %d\n',i_p,size(data1))
                    mydata = LES_Filtering_Isotropic_par2(data1, G, Nx_fil, Ny_fil, Nz_fil);
                    %mydata1 = data2(Nx_fil+1:size(data2,1)-Nx_fil,Ny_fil+1:size(data2,2)-Ny_fil,Nz_fil+1:size(data2,3)-Nz_fil);%
                    fprintf('size of mydata at P%d: %d %d %d\n',i_p,size(mydata))
                    clear data1
                    h5write(h5_fname,ds_name,mydata,[1,(i_p-1)*sizeP_y+1,Nz_min(nbox)+Nz_fil], [Nx,dim/data_parts,dim/box_tot]);
                    %h5write(h5_fname_nbox2,ds_name,mydata);
                    clear mydata
                    %h5write(h5_test_name,ds_name,mydata1,[1,dim/2+1,Nz_min(nbox)+Nz_fil], [Nx,dim/2,dim/box_tot]);%
                else
                    fprintf('data_part: %d\n',i_p)
                    data1 = data(:,(i_p-1)*sizeP_y+1:i_p*sizeP_y+2*Ny_fil,:);
                    fprintf('size of data_part %d: %d %d %d\n',i_p,size(data1))
                    mydata = LES_Filtering_Isotropic_par2(data1, G, Nx_fil, Ny_fil, Nz_fil);
                    %mydata1 = data1(Nx_fil+1:size(data1,1)-Nx_fil,Ny_fil+1:size(data1,2)-Ny_fil,Nz_fil+1:size(data1,3)-Nz_fil);%
                    fprintf('size of mydata at P%d: %d %d %d\n',i_p,size(mydata))
                    clear data1
                    h5write(h5_fname,ds_name,mydata,[1,(i_p-1)*sizeP_y+1,Nz_min(nbox)+Nz_fil], [Nx,dim/data_parts,dim/box_tot]);
                    %h5write(h5_fname_nbox1,ds_name,mydata);
                    %h5write(h5_test_name,ds_name,mydata1,[1,1,Nz_min(nbox)+Nz_fil], [Nx,dim/2,dim/box_tot]);%
                    clear mydata
                end 
            end
            clear data
        end
    end
    toc
end