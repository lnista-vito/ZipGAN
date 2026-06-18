module data_in
   use precision
   use string
   implicit none
   integer :: nvar, nx1, ny1, nz1, lenvar, nx2, ny2, nz2, ne
   integer :: nfile, fname_num, nper
   integer :: nx_min, nx_max, ny_min, ny_max, nz_min, nz_max
   integer, dimension(3)  :: f_size, ldata
   integer, dimension(2)  :: per_xpos, per_ypos, per_zpos
   integer, dimension(6)  :: delta_idx, b_idx_loc, b_idx_per
   integer, allocatable :: nblocks(:), b_idx(:,:), max_dims(:)
   integer, allocatable :: idx_blck(:,:), pos_blck(:,:)
   character(len = str_medium), allocatable :: per_dir(:)
   character(len = str_medium_2), allocatable :: var_name(:)
   character(len = str_medium_2), allocatable :: filenames(:)
   character(len = str_medium_2) :: geo_filename
   character(len = str_medium)  :: filter_func
   character(len = str_medium)  :: fname, vname, geo_file, geo_var
   character(len = str_medium)  :: filetype_in
   character(len = str_medium)  :: filetype_out
   character(len = str_medium)  :: domain_type
   character(len = str_medium_2)   :: infolname
   character(len = str_medium_2)   :: outfolname
   real(WP) :: nond_dr, Gaussian_coef
   real(WP) :: x_min, x_max, y_min, y_max, z_min, z_max
   real(WP), allocatable  :: xcoord(:), ycoord(:), zcoord(:)
   real(WP), allocatable  :: xcoord_loc(:), ycoord_loc(:), zcoord_loc(:)
   real(WP), allocatable  :: var_data (:,:,:), G(:,:,:), varf_data(:,:,:)
   real(WP), allocatable  :: var_data_per (:,:,:), tmp_data(:,:,:)
   logical :: W_Indata
   logical :: subdomain
   logical :: Periodic, per_inX, per_inY, per_inZ
   logical :: geometry, exten

end module data_in
