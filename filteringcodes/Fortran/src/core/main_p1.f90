program LES_Filtering
   use parallel
   use precision
   use string
   use fileio
   use parser
   use data_in
   use read_box_nga
   use read_box_h5
   use read_dim_RenData
   use read_box_ensight_gold
   use utilities
   use writeh5

   implicit none
   character(len=str_medium) :: input_name
   integer :: i, j, k, l, b_count, f_idx, v_idx
   integer :: ierr, drank, write_coord
   integer :: drank_x, drank_y, drank_z, nvar_geo
   integer, dimension(:), allocatable :: i_idx, j_idx
   real(WP) :: avg
   character(len=str_medium_2)     :: filename_in, filename_out, extension
   character(len=str_medium)       :: varname_out, varname_out_x
   character(len=str_medium)       :: varname_out_y, varname_out_z
   character(len=str_medium)       :: fname_tmp
   character(len=str_medium)       :: group_name, dset_name
   character(len=str_medium)       :: group_name_x, group_name_y , group_name_z
   character(len=str_medium)       :: dset_name_x, dset_name_y, dset_name_z
   character(len=str_medium), dimension(3)       :: coords_names

   
   !!*****
   ! This part reads the name of the data files and
   ! compute the number of files. the file's names will 
   ! be stored in variable 'filename' and the numerb of 
   ! files will save in variable 'n'. The variable 'filename'
   ! is allocatable, so we read the file twice. We can also set
   ! the dimension of 'file name' to a big number, e.g. 1000, to avoid
   ! reading the file twice. Finally the file's names are printed.
   ! The format of file containig the neme of data files should be like
   ! "address1/filename1"
   ! "address2/filename2" ...
   !
   !
   !!***** Initialize parallel environment
   call parallel_init

   if(irank == iroot) print*, 'Tool for DMD analysis Part 1: create correlation matrix'

   !!***** Parse the command line
   call parallel_get_inputname(input_name)
  
   !!***** Parse the input file
   call parser_init
   call parser_parsefile(input_name)

   !!***** Get the file types, file names, varaible names,
   !!***** to generate the filenames to read in
   call parser_read('Input file type',filetype_in)      !Get type of data file
   call parser_read('Output file type',filetype_out)    !Get type of output file
   call parser_read('Folder for output files',outfolname)!Get the folder name for output files
   call parser_read('Name of file including filenames', fname)          !Get the name of file which includes file names
   call parser_read('Name of file including variable names', vname)     !Get the name of file which includes file names

   call parser_read('Extension', exten)!Check if there is an extension for for the output file
   if (exten) then
      call parser_read('Outputname extension', extension)     !Get the name extension of the output file
   else
      extension = ""
   end if

   !!***** Get name of the files and variables
   call read_txtfile_name(fname,filenames,nfile)
   call read_txtfile_name(vname,var_name,nvar)
   if (irank==iroot) then
      print*, nfile
      do i = 1, nfile
         print*, trim(filenames(i))
      end do
      do i = 1, nvar
         print*, trim(var_name(i))
      end do
   end if
   
   !!***** Get geometry info
   call parser_read('Geometry file', geometry)
   if (geometry) then
      call parser_read('Name of geometry file', geo_filename)
      !call read_txtfile_name(geo_file,geo_filename)
      SELECT CASE (filetype_in)
            CASE ("h5")
               call parser_getsize('Geometry variables', nvar_geo)
               if (irank==iroot) print*, nvar_geo
               if (nvar_geo .EQ. 3) then
                  call parser_read('Geometry variables',coords_names)
                  if (irank==iroot) print*, coords_names
               else
                  if (irank==iroot) print*, "Error: number of variables for geometry must be 3!"
                  go to 110
               end if
            !CASE ("nga")
            !   call box_nga(filenames(1))
            !CASE ("RenData")
            !   call dims_RenData(filenames(1))
            !CASE ("EnsightGold")
            !   call box_ensight(infolname)
      END SELECT
   else
      call parser_read('Mesh size for non-dimensional geometry',nond_dr) 
   end if

   !!***** Get filter size: domain size, periodic BC
   call parser_read('Filter size in each direction', f_size)
   call parser_read('Filtering function',filter_func)
   if (filter_func .EQ. "Gaussian") call parser_read('Gaussian coefficient',Gaussian_coef)
   
   !!***** Get domain info
   call parser_read ('Subdomain', subdomain)
   !!***** Get maximum and minimum of X, Y, Z
   call parser_read ('Getting domain size using', domain_type)
   SELECT CASE (trim(domain_type))
      CASE ("index")
         if (subdomain) then
            call parser_read('Xmin', nx_min)
            call parser_read('Xmax', nx_max)
            nx2 = nx_max - nx_min + 1
            call parser_read('Ymin', ny_min)
            call parser_read('Ymax', ny_max)
            ny2 = ny_max - ny_min + 1
            call parser_read('Zmin', nz_min)
            call parser_read('Zmax', nz_max)
            nz2 = nz_max - nz_min + 1
         else
            if (irank==iroot) print*, "WARNING: The whole domain will be considered."
         end if
      CASE ("coordinates")
         if (subdomain) then
            call parser_read('Xmin', x_min)
            call parser_read('Xmax', x_max)
    
            call parser_read('Ymin', y_min)
            call parser_read('Ymax', y_max)
    
            call parser_read('Zmin', z_min)
            call parser_read('Zmax', z_max)
         else
            if (irank==iroot) print*, "WARNING: You are reading the whole domain."
         end if
         !!***** Read the size of domain, number of nodes
         if (geometry) then
            SELECT CASE (filetype_in)
               CASE ("h5")
                  call box_h5(geo_filename, coords_names)
               CASE ("nga")
                  call box_nga(geo_filename)
               !CASE ("RenData")
               !   call dims_RenData(filenames(1))
               !CASE ("EnsightGold")
               !   call box_ensight(infolname)
            END SELECT
         else
             if (irank==iroot) print*, "Error: You are using coordinates without a geometry file! Active Geometry in input file!"
             go to 110
         end if
   END SELECT

   if( irank == iroot .AND. subdomain ) then
      print '(A,I)', "x_min: ", nx_min; print '(A,I)', "x_max", nx_max
      print '(A,I)', "y_min: ", ny_min; print '(A,I)', "y_max", ny_max
      print '(A,I)', "z_min: ", nz_min; print '(A,I)', "z_max", nz_max
   end if 
   
   call parser_read ('Periodic boundary', periodic)
   if (periodic) then
      call parser_getsize('Periodic directions', nper)
      if (.NOT. ALLOCATED(per_dir)) allocate(per_dir(nper))
      call parser_read('Periodic directions',per_dir)
      do i = 1, nper
         if (trim(per_dir(i))=='x') per_inX = .true. !call parser_read('Periodic x-index',per_xpos)
         if (trim(per_dir(i))=='y') per_inY = .true. !call parser_read('Periodic y-index',per_ypos)
         if (trim(per_dir(i))=='z') per_inZ = .true. !call parser_read('Periodic y-index',per_zpos)
      end do
   end if

   !!***** Get blocks and Computing indices    
   if(.NOT. ALLOCATED(nblocks)) allocate(nblocks(3))
   call parser_read('Number of blocks in each direction', nblocks)
   if (nproc==nblocks(1)*nblocks(2)*nblocks(3)) then
      !if filetype_in   .NE. "nga" then
      if (irank == iroot) then
         print*, "We assigned each block to one core."
         print*, "nblocks in x-direction:", nblocks(1)
         print*, "nblocks in y-direction:", nblocks(2)
         print*, "nblocks in z-direction:", nblocks(3)
      end if
   else
      print*, "WARNING: nproc is not equal to nblock."
      go to 110
   end if
     
   call MPI_Barrier(MPI_COMM_WORLD,ierr)
   if (subdomain) then
      call block_index((/nx2,ny2,nz2/), nblocks,b_idx, b_idx_loc)
      write(*,'(A,I,X,I,X,I,X,I,X,I,X,I,X,I)') "I am ", irank, b_idx_loc(1), b_idx_loc(2), b_idx_loc(3),&
                   b_idx_loc(4), b_idx_loc(5), b_idx_loc(6)
      if(irank == iroot)  print*,""
      call sleep(1)
      call MPI_Barrier(MPI_COMM_WORLD,ierr)   
   end if 
   !!***** Computing Gaussian for non-dimensional domain
   if (.NOT. geometry) then
      !if (domain_type .EQ. "index") then 
         if (.NOT. ALLOCATED(G)) allocate(G(2*f_size(1)+1,2*f_size(2)+1,2*f_size(3)+1))
         call guassian_nondimension(nond_dr, G)
      !end if
   end if

   !!***** Applying filter

   do v_idx = 1, nvar
     !!***** Read datafile
      do f_idx = 1, nfile
         filename_in = trim(filenames(f_idx))
         write_coord = 0
         if (irank==iroot) then
            write(*,'(A,A,X,A,A)') 'Reading file:',trim(filename_in), 'variable:',&
                  trim(var_name(v_idx))
         end if
         SELECT CASE (filetype_in)
            CASE ("h5")
               call get_h5_dims(filename_in,var_name(v_idx))
         END SELECT
         if (.NOT. subdomain) then
            if (filetype_in .EQ. "h5") then
               nx2 = max_dims(1)
               ny2 = max_dims(2)
               nz2 = max_dims(3)              
               nx_min = 1
               nx_max = nx2
               ny_min = 1
               ny_max = ny2
               nz_min = 1
               nz_max = nz2
            end if
            if (irank==iroot) then
               print '(A,I)', "x_min: ", nx_min; print '(A,I)', "x_max", nx_max
               print '(A,I)', "y_min: ", ny_min; print '(A,I)', "y_max", ny_max
               print '(A,I)', "z_min: ", nz_min; print '(A,I)', "z_max", nz_max
            end if
            call block_index((/nx2,ny2,nz2/), nblocks,b_idx, b_idx_loc)           
            write(*,'(A,I,X,I,X,I,X,I,X,I,X,I,X,I)') "I am ", irank,b_idx_loc(1),&
                   b_idx_loc(2), b_idx_loc(3), b_idx_loc(4), b_idx_loc(5), b_idx_loc(6)
            if(irank == iroot)  print*,""
         end if
         call find_index_2read(b_idx_loc)
         if (filetype_in .EQ. "nga") then
            ! The NGA part was writtern by Paul, He mentioned in the code that
            ! it works in special case. Therefore, it has been suggesterd to
            ! change NGA data to H5 data.
            if (.NOT. ALLOCATED(tmp_data)) allocate(tmp_data(nx_max-nx_min+1,ny_max-ny_min+1,nz_max-nz_min+1))
            if (.NOT. ALLOCATED(var_data_per)) allocate(var_data_per(nx_max-nx_min+1+delta_idx(1)+delta_idx(2),&
               ny_max-ny_min+1+delta_idx(3)+delta_idx(4),nz_max-nz_min+1+delta_idx(5)+delta_idx(6)))
         end if
         if (.NOT. ALLOCATED(var_data)) allocate(var_data(ldata(1),ldata(2),ldata(3)))
         if ((geometry) .AND. filetype_in .EQ. "h5" ) then
             if (.NOT. ALLOCATED(xcoord_loc)) allocate(xcoord_loc(ldata(1)))
             if (.NOT. ALLOCATED(ycoord_loc)) allocate(ycoord_loc(ldata(2)))
             if (.NOT. ALLOCATED(zcoord_loc)) allocate(zcoord_loc(ldata(3)))
         end if

         SELECT CASE (filetype_in)
            CASE ("h5")
               do i = 1, size(pos_blck,1)
                  call read_h5(filename_in,var_name(v_idx),idx_blck(i,:), pos_blck(i,:))
                  if (geometry) call read_local_coord(idx_blck(i,:),pos_blck(i,:))
               end do
            CASE ("nga")
               call read_nga(filenames(f_idx),v_idx, tmp_data,len_trim(filename_in))
               call extend_nga(tmp_data, var_data_per, b_idx_per)!append the periodic regions
               !select core box out of the whole file
               var_data = var_data_per((b_idx_per(1)-delta_idx(1)):(b_idx_per(2)+delta_idx(2)),&
                                       (b_idx_per(3)-delta_idx(3)):(b_idx_per(4)+delta_idx(4)),&
                                       (b_idx_per(5)-delta_idx(5)):(b_idx_per(6)+delta_idx(6)))
            !CASE ("RenData")
            !   call read_RenData(filenames(i_idx(1)),1)
            !CASE ("EnsightGold")
            !   call read_ensight(filenames(i_idx(1)),1)
         END SELECT


         if (irank==iroot) then
            write(*,'(A,A,X,A,A)') 'Filtering file:',trim(filename_in), 'variable:',&
                  trim(var_name(v_idx))
         end if
         if (.NOT. ALLOCATED(varf_data)) then 
            allocate(varf_data(b_idx_loc(2)-b_idx_loc(1)+1,b_idx_loc(4)-b_idx_loc(3)+1,b_idx_loc(6)-b_idx_loc(5)+1))
         end if
         
         SELECT CASE (trim(domain_type))
            CASE ("index")
                call apply_filter(var_data,varf_data)
            CASE ("coordinates")
                !call apply_filter1(var_data,varf_data, delta)
                call apply_filter_stretched(var_data, varf_data)
         END SELECT
         call MPI_Barrier(MPI_COMM_WORLD,ierr)

         call filename_gen(filenames(f_idx), fname_tmp)
         write(filename_out, '(A,A,''_'',A)') 'Filtered',trim(extension),trim(fname_tmp)
         if (filetype_out .EQ. "h5" .AND. filetype_in .NE. "h5") then !add .h5 extension to nga files
               filename_out(len_trim(filename_out)+1:) = ".h5"
         end if
         filename_out = trim(outfolname)//trim(filename_out)
         call find_H5dataset(var_name(v_idx), group_name, varname_out)
         if (irank==iroot) then
            write(*,'(A,A,X,A,A,X,A,A)') 'Writing file: ',trim(filename_out),'group: ',&
                  trim(group_name),'Variables: ',trim(varname_out)
         end if
         dset_name = trim(varname_out)!//"_f"
         drank=rank(varf_data)
         call Create_ds_h5(filename_out, group_name, dset_name,drank)
         call MPI_Barrier(MPI_COMM_WORLD,ierr)
         call write_h5(filename_out, group_name, dset_name, varf_data, b_idx_loc)

         if (filetype_in  .EQ. "nga") then
            if (write_coord .NE. 1) then
                  if (irank==iroot) then
                     print*, "Writing coordinates to h5"
                  end if
                  coords_names(1) = "x_coord" 
                  coords_names(2) = "y_coord"
                  coords_names(3) = "z_coord"
                  drank_x = rank(xcoord)
                  drank_y = rank(ycoord)
                  drank_z = rank(zcoord)

                  call find_H5dataset(coords_names(3), group_name_z, varname_out_z)
                  dset_name_z = trim(varname_out_z)!//"_f"
                  call Create_ds_h5(filename_out, group_name_z, dset_name_z,drank_z)
                  call MPI_Barrier(MPI_COMM_WORLD,ierr)
                  call write_h5_1d(filename_out, group_name_z, dset_name_z, zcoord, coords_names(3))

                  call find_H5dataset(coords_names(2), group_name_y, varname_out_y)
                  dset_name_y = trim(varname_out_y)!//"_f"
                  call Create_ds_h5(filename_out, group_name_y, dset_name_y,drank_y)
                  call MPI_Barrier(MPI_COMM_WORLD,ierr)
                  call write_h5_1d(filename_out, group_name_y, dset_name_y, ycoord, coords_names(2))

                  call find_H5dataset(coords_names(1), group_name_x, varname_out_x)
                  dset_name_x = trim(varname_out_x)!//"_f"
                  call Create_ds_h5(filename_out, group_name_x, dset_name_x,drank_x)
                  call MPI_Barrier(MPI_COMM_WORLD,ierr)
                  call write_h5_1d(filename_out, group_name_x, dset_name_x, xcoord, coords_names(1))

                  write_coord = 1
            end if
         end if
         deallocate(var_data, varf_data, idx_blck, pos_blck)
         if (irank==iroot) print*,''
      end do
   end do      
!
   110 continue
   call parallel_final

end program LES_Filtering
