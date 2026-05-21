module read_box_h5
  use parallel
  use precision
  use fileio
  use parser
  use data_in
  use hdf5

  implicit none
  integer(HSIZE_T), dimension(3)                :: doffset, dbox, dboxU

contains

subroutine box_h5(filename_loc, coords_names_loc)
  implicit none

  integer                                       :: error, drank
  integer                                       :: i
  real(WP), dimension(:), allocatable           :: X1, Y1, Z1
  integer(HID_T)                                :: file_id, dset_id, datatype_id
  integer(HID_T)                                :: dspace_id
  integer(HSIZE_T), dimension(:), allocatable   :: dims, maxdims
  character(len=str_medium_2)                   :: dsetname
  character(len=str_medium_2)                   :: filename_loc
  character(len=str_medium), dimension(3)       :: coords_names_loc

  !!***** Initialize FORTRAN interface.
  CALL h5open_f(error)

  !!***** Open an existing file.
  CALL h5fopen_f (trim(filename_loc), H5F_ACC_RDONLY_F, file_id, error)
  !===================================================================== 
  !!***** Section: Read Coordinates, x, y, z
  DO i = 1, 3
     !!***** Open grid datasets, x, y, z.
     !print*, trim(coords_names_loc(i))
     dsetname = trim(coords_names_loc(i))
     CALL h5dopen_f(file_id, dsetname, dset_id, error)

     !!***** Getting dims from dataspace
     CALL h5dget_space_f(dset_id, dspace_id, error)
     CALL h5sget_simple_extent_ndims_f(dspace_id, drank, error)
     if( .NOT. ALLOCATED(dims)) allocate (dims(drank), maxdims(drank))
     CALL h5sget_simple_extent_dims_f(dspace_id, dims, maxdims, error)

     !!***** Getting type
     CALL h5dget_type_f(dset_id, datatype_id, error)

     !!***** Read Coordinates
     SELECT CASE (i)
        CASE (1)
           nx1 = dims(1)
           if( .NOT. ALLOCATED(X1)) allocate (X1(dims(1)))
           CALL h5dread_f(dset_id, datatype_id, X1, dims, error)
        CASE (2)
           ny1 = dims(1)
           if( .NOT. ALLOCATED(Y1)) allocate (Y1(dims(1)))
           CALL h5dread_f(dset_id, datatype_id, Y1, dims, error)
        CASE (3)
           nz1 = dims(1)
           if( .NOT. ALLOCATED(Z1)) allocate (Z1(dims(1)))
           CALL h5dread_f(dset_id, datatype_id, Z1, dims, error)
     END SELECT
     CALL h5dclose_f(dset_id, error)
  END DO

  CALL h5fclose_f(file_id, error)
  CALL h5close_f(error)

  if (irank==iroot) then 
     print*, "dimensions are:"
     print*, nx1, ny1, nz1
  end if

  !!***** Find the coordinates in the box
  if (irank==iroot) then
     print '(A,f8.6)', "min x-value in domain:  ", minval(X1); print'(A,f8.6)',"max x-value in domain:  ", maxval(x1)
     print '(A,f8.6)', "min y-value in domain:  ", minval(Y1); print '(A,f8.6)',"max y-value in domain:  ", maxval(y1)
     print '(A,f8.6)', "min z-value in domain:  ", minval(Z1); print '(A,f8.6)',"max z-value in domain:  ", maxval(z1)
  end if

  !!***** Check  subdomain to be in domain!!!
  if (subdomain) then
     if (irank==iroot) then
     if (x_min .lt. minval(X1)) print*, 'WARNING! the x_min inputed for subdomain is out of the domain,we will condsider domain boundary as x_min=', minval(X1)
     if (x_max .gt. maxval(x1)) print*, 'WARNING! the x_max inputed for subdomain is out of the domain,we will condsider domain boundary as x_max=', maxval(x1)
     if (y_min .lt. minval(Y1)) print*, 'WARNING! the y_min inputed for subdomain is out of the domain,we will condsider domain boundary as y_min=', minval(Y1)
     if (y_max .gt. maxval(y1)) print*, 'WARNING! the y_max inputed for subdomain is out of the domain,we will condsider domain boundary as y_max=', maxval(Y1)
     if (z_min .lt. minval(Z1)) print*, 'WARNING! the z_min inputed for subdomain is out of the domain,we will condsider domain boundary as z_min=', minval(Z1)
     if (z_max .gt. maxval(z1)) print*, 'WARNING! the z_max inputed for subdomain is out of the domain,we will condsider domain boundary as z_max=', maxval(z1)
     end if
  end  if

  if (.not.subdomain) then
     nx_min = 1
     nx_max = nx1
     ny_min = 1
     ny_max = ny1
     nz_min = 1
     nz_max = nz1
  else
     do i = 1,nx1
        nx_min = i
        if (x1(i) .ge. x_min) EXIT
     end do
     do i = 1,ny1
        ny_min = i
        if (y1(i) .ge. y_min) EXIT
     end do
     do i = 1,nz1
        nz_min = i
        if (z1(i) .ge. z_min) EXIT
     end do
     do i = nx1,1,-1
        nx_max = i
        if (x1(i) .le. x_max) EXIT
     end do
     do i = ny1,1,-1
        ny_max = i
        if (y1(i) .le. y_max) EXIT
     end do
     do i = nz1,1,-1
        nz_max = i
        if (z1(i) .le. z_max) EXIT
     end do
  end if

  if (irank==iroot) then
     print*, ""
     print *, 'the collected subdomain/domain boundries are:'
     print '(A,f8.6)', 'x_min =  ', x1(nx_min); print '(A,f8.6)', 'x_max = ', x1(nx_max)
     print '(A,f8.6)', 'y_min =  ', y1(ny_min); print '(A,f8.6)', 'y_max = ', y1(ny_max)
     print '(A,f8.6)', 'z_min =  ', z1(nz_min); print '(A,f8.6)', 'z_max = ', z1(nz_max)
  end if

  if (irank==iroot) then
     print '(A,i)', 'nx_min =  ', nx_min; print '(A,i)', 'nx_max =  ', nx_max
     print '(A,i)', 'ny_min =  ', ny_min; print '(A,i)', 'ny_max =  ', ny_max
     print '(A,i)', 'nz_min =  ', nz_min; print '(A,i)', 'nz_max =  ', nz_max
  end if 

  nx2 = MAX(nx_max - nx_min + 1,2)
  ny2 = MAX(ny_max - ny_min + 1,2)
  nz2 = MAX(nz_max - nz_min + 1,2)
  
  if (irank==iroot) then
     print*, ""
     print '(A,i)', 'Number of nodes in x-direction (Nx): ', nx2
     print '(A,i)', 'Number of nodes in x-direction (Ny): ', ny2
     print '(A,i)', 'Number of nodes in x-direction (Nz): ', nz2
  end if

  if( .NOT. ALLOCATED(xcoord)) allocate(xcoord(nx2))
  if( .NOT. ALLOCATED(ycoord)) allocate(ycoord(ny2))
  if( .NOT. ALLOCATED(zcoord)) allocate(zcoord(nz2))

  xcoord = x1(nx_min:nx_max)
  ycoord = y1(ny_min:ny_max)
  zcoord = z1(nz_min:nz_max)


  if (irank==iroot) then
     print*, "first 5 coordinates"
     do i = 1, 5
        print*, xcoord(i), ycoord(i), zcoord(i)
     end do
  end if

  if (irank==iroot) then
      print*, "last 5 coordinates"
      do i = 5, 1, -1
         print*, xcoord(nx2-i+1), ycoord(ny2-i+1), zcoord(nz2-i+1)
      end do
  end if

  deallocate (dims, maxdims, X1, Y1, Z1)
!  !===================================================================== 

end subroutine box_h5

!===================================================================== 

subroutine get_h5_dims(filename_loc,varname_loc)
   implicit none

   integer                                       :: i
   integer(HID_T)                                :: file_id, dset_id, datatype_id
   integer(HID_T)                                :: dspace_id, memspace
   integer(HSIZE_T), dimension(:), allocatable   :: dims
   integer(HSIZE_T), dimension(:), allocatable   :: maxh5dims
   integer                                       :: error, drank
   character(len=str_medium_2)                   :: dsetname
   character(len=str_medium_2)                   :: filename_loc
   character(len=str_medium_2)                   :: varname_loc

   !***** Initialize FORTRAN interface.
   CALL h5open_f(error)
 
   !!***** Open an existing file.
   CALL h5fopen_f (trim(filename_loc), H5F_ACC_RDONLY_F, file_id, error)
   !===================================================================== 
 
   !print*, trim("Reading Variable: "),trim(varname_loc)
   !!***** Open the dataset   
   dsetname = trim(varname_loc)
   CALL h5dopen_f(file_id, dsetname, dset_id, error)

   !!***** Get the variable dimensions
   CALL h5dget_space_f(dset_id, dspace_id, error)
   CALL h5sget_simple_extent_ndims_f(dspace_id, drank, error)
   if( .NOT. ALLOCATED(dims)) allocate (dims(drank), maxh5dims(drank))
   CALL h5sget_simple_extent_dims_f(dspace_id, dims, maxh5dims, error)
   if (.NOT. ALLOCATED(max_dims)) allocate(max_dims(drank))
   do i = 1, drank
      max_dims(i) = dims(i)
   end do
   CALL h5sclose_f(dspace_id, error)
   CALL h5fclose_f(file_id, error)
   CALL h5close_f(error)
   deallocate (maxh5dims)

end subroutine get_h5_dims

!=====================================================================
subroutine read_h5(filename_loc,varname_loc,index_loc,pos_loc)
  implicit none

  integer(HID_T)                                :: file_id, dset_id, odtype_id, dtype_id
  integer(HID_T)                                :: dspace_id, memspace
  integer(HSIZE_T), allocatable                 :: dims(:), maxdims(:)
  integer(HSIZE_T), dimension(3)                :: stride = (/1,1,1/) !Hyperslab stride 
  integer(HSIZE_T), dimension(3)                :: block = (/1,1,1/)  !Hyperslab block size
  integer                                       :: error, drank
  integer                                       :: i, j, l, m, n
  integer                                       :: byteorder
  integer, dimension(6)                         :: index_loc
  integer, dimension(6)                         :: pos_loc
  character(len=str_medium_2)                   :: dsetname
  character(len=str_medium_2)                   :: filename_loc
  character(len=str_medium_2)                   :: varname_loc
  
  !!***** Section: Read the Varibales
  !!***** Variable Offset
  doffset(1) = index_loc(1) - 1
  doffset(2) = index_loc(3) - 1
  doffset(3) = index_loc(5) - 1
  !!***** Variable Size
  dbox(1) = index_loc(2) - index_loc(1) + 1
  dbox(2) = index_loc(4) - index_loc(3) + 1
  dbox(3) = index_loc(6) - index_loc(5) + 1

  !!***** Initialize FORTRAN interface.
  CALL h5open_f(error)
  
  !!***** Open an existing file.
  CALL h5fopen_f (trim(filename_loc), H5F_ACC_RDONLY_F, file_id, error)  
  !===================================================================== 
  

  !if( .NOT. ALLOCATED(var_data))  allocate(var_data(dbox(1),dbox(2),dbox(3)))
  !print*, trim("Reading Variable: "),trim(varname_loc)
  !!***** Open the dataset   
  dsetname = trim(varname_loc)
  CALL h5dopen_f(file_id, dsetname, dset_id, error)

  !!***** Get the variable dimensions
  CALL h5dget_space_f(dset_id, dspace_id, error)
  CALL h5sget_simple_extent_ndims_f(dspace_id, drank, error)
  if( .NOT. ALLOCATED(dims)) allocate (dims(drank), maxdims(drank))
  CALL h5sget_simple_extent_dims_f(dspace_id, dims, maxdims, error)
  
  !!***** Getting type
  CALL h5dget_type_f(dset_id, odtype_id, error)
  CALL h5tget_order_f(odtype_id, byteorder, error)
  CALL h5tcopy_f(odtype_id, dtype_id, error)
  if (byteorder .NE. 0) CALL h5tset_order_f(dtype_id, 0, error)
  CALL h5tget_order_f(dtype_id, byteorder, error)
  !!***** Specify the memory for variables on cell edges
  CALL h5sselect_hyperslab_f( &
    dspace_id, H5S_SELECT_SET_F, doffset, dbox, error, stride, block)
  !CALL h5sselect_hyperslab_f(dspace_id, H5S_SELECT_SET_F, & doffset, dbox, error, stride, block)
  CALL h5screate_simple_f(drank, dbox, memspace, error)

  CALL h5dread_f(dset_id, dtype_id, &
               var_data(pos_loc(1):pos_loc(2), pos_loc(3):pos_loc(4), pos_loc(5):pos_loc(6)), &
               dbox, error, &
               memspace, dspace_id)

  !CALL h5dread_f(dset_id, dtype_id, var_data(pos_loc(1):pos_loc(2),pos_loc(3):pos_loc(4),pos_loc(5):pos_loc(6)), &
  !              dbox, error, & memspace, dspace_id)
  CALL h5tclose_f(dtype_id, error)
  CALL h5sclose_f(dspace_id, error)
  CALL h5sclose_f(memspace, error)
  CALL h5dclose_f(dset_id, error)
  deallocate (dims, maxdims)

  CALL h5fclose_f(file_id, error)
  CALL h5close_f(error)

end subroutine read_h5



end module read_box_h5

