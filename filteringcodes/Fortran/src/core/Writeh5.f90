module writeh5
  use parallel
  use precision
  use string
  use fileio
  use parser
  use data_in
  use hdf5
  implicit none
contains
subroutine Create_ds_h5(filename_loc, gname_loc, dsetname_loc,drank)
   implicit none
   integer(HID_T)               :: file_id, dset_id, datatype_id, group_id
   integer(HID_T)               :: filespace     ! Dataspace identifier in file 
   integer(HID_T)               :: memspace      ! Dataspace identifier in memory
   integer(HID_T)               :: plist_id      ! Property list identifier
   INTEGER(HID_T) :: h5_kind_type_wp ! HDF type corresponding to the specified KIND
   integer(HSIZE_T), dimension(3)               :: dimsfi
   integer                      :: error, drank
   character(len=str_medium),intent(in)  :: gname_loc
   character(len=str_medium)  :: dsetname_loc
   character(len=str_medium_2),intent(in)  :: filename_loc
   logical           :: file_exists, g_exists, ds_exists

   !!***** Dataset Size
   dimsfi(1) = nx2
   dimsfi(2) = ny2
   dimsfi(3) = nz2
 
   if (irank==iroot) then
      !!***** Initialize FORTRAN interface.
      CALL h5open_f(error)
      !!***** Create the file collectively.
      inquire( file=trim(filename_loc), exist=file_exists )
      if (file_exists) then
         CALL h5fopen_f (trim(filename_loc), H5F_ACC_RDWR_F,file_id,error)
      else
         CALL h5fcreate_f(trim(filename_loc), H5F_ACC_TRUNC_F, file_id, error)
      end if
      !!***** Create group
      if (gname_loc .NE. '/') then
         CALL h5lexists_f(file_id, trim(gname_loc), g_exists, error)
         if (.NOT. g_exists) then
            CALL h5gcreate_f(file_id, trim(gname_loc), group_id, error)
         end if
      end if

      !!***** Create the data space for the  dataset. 
      h5_kind_type_wp = h5kind_to_type(WP,H5_REAL_KIND)     
      CALL h5screate_simple_f(drank, dimsfi, filespace, error)
      CALL h5lexists_f(file_id, trim(dsetname_loc), ds_exists, error)
      if (.NOT. ds_exists) then
         CALL h5dcreate_f(file_id, trim(dsetname_loc),h5_kind_type_wp,filespace,&
                      dset_id, error)
      end if
      !!***** Close dataspaces.
      CALL h5sclose_f(filespace, error)
      !!***** Close the dataset.
      if (.NOT. ds_exists) CALL h5dclose_f(dset_id, error)
      !!***** Close the group
      if (.NOT. g_exists) CALL h5gclose_f(group_id, error)
      !!***** Close the file.
      CALL h5fclose_f(file_id, error)

      !!***** Close FORTRAN interfaces and HDF5 library.
      CALL h5close_f(error)
   end if
   !!***** Empty dataset name
   !dsetname_loc = ''


end subroutine Create_ds_h5



subroutine write_h5(filename_loc, gname_loc, dsetname_loc,data_loc,index_loc)
   implicit none
   integer(HID_T)               :: file_id, dset_id, datatype_id, group_id
   integer(HID_T)               :: filespace     ! Dataspace identifier in file 
   integer(HID_T)               :: memspace      ! Dataspace identifier in memory
   integer(HID_T)               :: plist_id      ! Property list identifier
   integer(HID_T)               :: plink_id      ! Property link identifier
   INTEGER(HID_T) :: h5_kind_type_wp ! HDF type corresponding to the specified KIND
   integer(HSIZE_T), dimension(3)               :: doffset, chunk_dims, dimsfi 
   integer(HSIZE_T), dimension(3)               :: stride = (/1,1,1/) !Hyperslab stride 
   integer(HSIZE_T), dimension(3)               :: count = (/1,1,1/)  !Hyperslab count
   integer(HSIZE_T), dimension(3)               :: block              !Hyperslab block size
   integer                      :: error, drank, comm, info
   integer                      :: ds_avail
   integer, dimension(6)        :: index_loc
   real(WP), dimension(:,:,:), intent(in)        :: data_loc
   character(len=str_medium),intent(in)  :: gname_loc
   character(len=str_medium)  :: dsetname_loc
   character(len=str_medium_2),intent(in)  :: filename_loc
   logical           :: file_exists, g_exists, ds_exists

   !!***** Variable Offset
   doffset(1) = index_loc(1) - nx_min
   doffset(2) = index_loc(3) - ny_min
   doffset(3) = index_loc(5) - nz_min
   !!***** Variable Size
   chunk_dims(1) = index_loc(2) - index_loc(1) + 1
   chunk_dims(2) = index_loc(4) - index_loc(3) + 1
   chunk_dims(3) = index_loc(6) - index_loc(5) + 1
   !!***** Dataset Size
   dimsfi(1) = nx2
   dimsfi(2) = ny2
   dimsfi(3) = nz2
   !!***** Block size
   block(1) = chunk_dims(1)
   block(2) = chunk_dims(2)
   block(3) = chunk_dims(3)
   
   comm = MPI_COMM_WORLD
   info = MPI_INFO_NULL

   !!***** Initialize FORTRAN interface.
   CALL h5open_f(error)
   !!***** Setup file access property list with parallel I/O access.
   CALL h5pcreate_f(H5P_FILE_ACCESS_F, plist_id, error)
   CALL h5pset_fapl_mpio_f(plist_id, comm, info, error)

   !!***** Create the file collectively.
   CALL h5fopen_f (trim(filename_loc), H5F_ACC_RDWR_F, file_id,error,access_prp=plist_id)
   CALL h5pclose_f(plist_id, error)
   
   !!***** Create the data space for the  dataset. 
   drank = rank(data_loc)
   CALL h5screate_simple_f(drank, dimsfi, filespace, error)
   CALL h5screate_simple_f(drank, chunk_dims, memspace, error)
   
   !!***** Create chunked dataset.
   CALL h5pcreate_f(H5P_DATASET_CREATE_F, plist_id, error)
   CALL h5pset_chunk_f(plist_id, drank, chunk_dims, error)
   h5_kind_type_wp = h5kind_to_type(WP,H5_REAL_KIND)

   !!***** Open dataset
   CALL h5dopen_f(file_id, trim(dsetname_loc), dset_id, error)
   CALL h5sclose_f(filespace, error)

   !!***** Select hyperslab in the file.
   CALL h5dget_space_f(dset_id, filespace, error)
   CALL h5sselect_hyperslab_f (filespace, H5S_SELECT_SET_F, doffset, count, error, &
                                 stride, block)

   !!***** Create property list for collective dataset write
   CALL h5pcreate_f(H5P_DATASET_XFER_F, plist_id, error) 
   CALL h5pset_dxpl_mpio_f(plist_id, H5FD_MPIO_COLLECTIVE_F, error)

   !!***** Write the dataset collectively. 
   CALL h5dwrite_f(dset_id, h5_kind_type_wp, data_loc, dimsfi, error, &
                  file_space_id = filespace, mem_space_id = memspace,xfer_prp = plist_id)

   !!***** Close dataspaces.
   CALL h5sclose_f(filespace, error)
   CALL h5sclose_f(memspace, error)

   !!***** Close the dataset.
   CALL h5dclose_f(dset_id, error)
   !!***** Close the property list.
   CALL h5pclose_f(plist_id, error)
   !!***** Close the file.
   CALL h5fclose_f(file_id, error)

   !!***** Close FORTRAN interfaces and HDF5 library.
   CALL h5close_f(error)
   
   !!***** Empty dataset name
   dsetname_loc = ''
   
end subroutine write_h5
   
subroutine write_h5_1d(filename_loc, gname_loc,dsetname_loc,data_loc,case_var)
   implicit none
   integer(HID_T)               :: file_id, dset_id, datatype_id, group_id
   integer(HID_T)               :: filespace     ! Dataspace identifier in file 
   integer(HID_T)               :: memspace      ! Dataspace identifier in memory
   integer(HID_T)               :: plist_id      ! Property list identifier
   integer(HID_T)               :: plink_id      ! Property link identifier
   INTEGER(HID_T) :: h5_kind_type_wp ! HDF type corresponding to the specified KIND
   integer(HSIZE_T), dimension(1)               :: doffset, chunk_dims, dimsfi 
   integer(HSIZE_T), dimension(1)               :: stride = (/1/) !Hyperslab stride 
   integer(HSIZE_T), dimension(1)               :: count = (/1/)  !Hyperslab count
   integer(HSIZE_T), dimension(1)               :: block              !Hyperslab block size
   integer                      :: error, drank, comm, info
   integer                      :: ds_avail
   real(WP), dimension(:), intent(in)        :: data_loc
   character(len=str_medium),intent(in)  :: gname_loc
   character(len=str_medium)  :: dsetname_loc
   character(len=str_medium_2),intent(in)  :: filename_loc
   character(len=str_medium)  :: case_var
   logical           :: file_exists, g_exists, ds_exists

   SELECT CASE(case_var)
      case ("x_coord")
         doffset(1) = 0
         chunk_dims(1) = nx_max-nx_min + 1
         dimsfi(1) = nx2
         block(1) = chunk_dims(1)
      case ("y_coord")
         doffset(1) = 0
         chunk_dims(1) = ny_max - ny_min + 1
         dimsfi(1) = ny2
         block(1) = chunk_dims(1)
      case ("z_coord")
         doffset(1) = 0
         chunk_dims(1) = nz_max - nz_min + 1
         dimsfi(1) = nz2
         block(1) = chunk_dims(1)
      end SELECT
   
   comm = MPI_COMM_WORLD
   info = MPI_INFO_NULL

   !!***** Initialize FORTRAN interface.
   CALL h5open_f(error)
   !!***** Setup file access property list with parallel I/O access.
   CALL h5pcreate_f(H5P_FILE_ACCESS_F, plist_id, error)
   CALL h5pset_fapl_mpio_f(plist_id, comm, info, error)

   !!***** Create the file collectively.
   CALL h5fopen_f (trim(filename_loc), H5F_ACC_RDWR_F, file_id,error,access_prp=plist_id)
   CALL h5pclose_f(plist_id, error)
   
   !!***** Create the data space for the  dataset. 
   drank = rank(data_loc)
   CALL h5screate_simple_f(drank, dimsfi, filespace, error)
   CALL h5screate_simple_f(drank, chunk_dims, memspace, error)
   
   !!***** Create chunked dataset.
   CALL h5pcreate_f(H5P_DATASET_CREATE_F, plist_id, error)
   CALL h5pset_chunk_f(plist_id, drank, chunk_dims, error)
   h5_kind_type_wp = h5kind_to_type(WP,H5_REAL_KIND)

   !!***** Open dataset
   CALL h5dopen_f(file_id, trim(dsetname_loc), dset_id, error)
   CALL h5sclose_f(filespace, error)

   !!***** Select hyperslab in the file.
   CALL h5dget_space_f(dset_id, filespace, error)
   CALL h5sselect_hyperslab_f (filespace, H5S_SELECT_SET_F, doffset, count, error, &
                                 stride, block)

   !!***** Create property list for collective dataset write
   CALL h5pcreate_f(H5P_DATASET_XFER_F, plist_id, error) 
   CALL h5pset_dxpl_mpio_f(plist_id, H5FD_MPIO_COLLECTIVE_F, error)

   !!***** Write the dataset collectively. 
   CALL h5dwrite_f(dset_id, h5_kind_type_wp, data_loc, dimsfi, error, &
                  file_space_id = filespace, mem_space_id = memspace,xfer_prp = plist_id)

   !!***** Close dataspaces.
   CALL h5sclose_f(filespace, error)
   CALL h5sclose_f(memspace, error)

   !!***** Close the dataset.
   CALL h5dclose_f(dset_id, error)
   !!***** Close the property list.
   CALL h5pclose_f(plist_id, error)
   !!***** Close the file.
   CALL h5fclose_f(file_id, error)

   !!***** Close FORTRAN interfaces and HDF5 library.
   CALL h5close_f(error)
   
   !!***** Empty dataset name
   dsetname_loc = ''
   
end subroutine write_h5_1d


end module writeh5




