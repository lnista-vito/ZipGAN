module utilities
  use parallel
  use precision
  use fileio
  use parser
  use data_in
  use string
  implicit none


contains

subroutine read_txtfile_name(fname_loc,filenames_loc,nline)
   integer                              :: file_id=17
   integer                              :: i, j, ios, counts
   integer, optional                    :: nline
   character(len=str_medium)            :: fname_loc
   character(len=str_medium_2)              :: line
   character(len=str_medium_2),allocatable  :: filenames_loc(:)
   !!***** Open the text file
   OPEN(UNIT=file_id,file=fname_loc, IOSTAT=ios)
   if ( ios .NE. 0 ) stop "Couldn't find the file"
   !!***** Count the number of line
   counts = 0 
   do
     read(file_id,'(A)',IOSTAT=ios) line
     if (ios .NE. 0) then
!        print*, "Error reading data in line: ", counts+1
        exit
     end if
     counts = counts + 1
   end do
   if (present(nline)) nline = counts
   if(.NOT. ALLOCATED(filenames_loc)) allocate(filenames_loc(counts))
   rewind(file_id)
   do i=1, counts
     read(file_id,'(A)',IOSTAT=ios) line
     filenames_loc(i) =  trim(line)
   end do
   CLOSE(file_id)
   
end subroutine read_txtfile_name

subroutine filename_gen(fname_in, fname_out)
   implicit none
   integer                      :: i, pslash, counts
   character(len=str_medium_2),intent(in)        :: fname_in
   character(len=str_medium),intent(out)      :: fname_out
   pslash = 0
   do i = 1, len_trim(fname_in)
      if (fname_in(i:i) == '/') pslash = i
   end do
   counts = 0
   if (pslash .GT. 0) then
      do i = pslash+1, len_trim(fname_in)
         fname_out(i-pslash:i-pslash) = fname_in(i:i)
         counts = i-pslash
      end do
      do i = counts + 1, len(fname_out)
         fname_out(i:i) = ' '
      end do
   else 
      fname_out = fname_in
   end if
end subroutine


subroutine find_H5dataset(varname_loc,g_name,ds_name)
   implicit none
   integer                      :: i, pslash, var_len
   character(len=str_medium),intent(in)        :: varname_loc
   character(len=str_medium),intent(out)      :: g_name
   character(len=str_medium),intent(out)       :: ds_name
   character(len=str_medium)       :: tmp_name
   pslash = 1
   do i = 1, len_trim(varname_loc)
      if (varname_loc(i:i) == '/') pslash = i
   end do
   ds_name =  varname_loc
   if (pslash == 1) then
      g_name = '/'
   else
      g_name = trim(varname_loc(1:pslash-1))
   end if
end subroutine find_H5dataset

subroutine block_index(domain_size, nblcks,blck_idx, b_idx_node)
   implicit none
   integer              :: i, j, k, b_count
   integer              :: nx_block, ny_block, nz_block
   integer, dimension(3)                :: domain_size, nblcks
   integer, dimension(6)                :: b_idx_node
   integer, allocatable                :: blck_idx(:,:)
   if(.NOT. ALLOCATED(b_idx)) allocate(b_idx(nproc,6))
   nx_block = domain_size(1)/nblcks(1)
   ny_block = domain_size(2)/nblcks(2)
   nz_block = domain_size(3)/nblcks(3)
   b_count = 1
   do k=1,nblcks(3)
      do j=1, nblcks(2)
         do i=1, nblcks(1)
            blck_idx(b_count, 1) = (i-1)*nx_block + nx_min
            blck_idx(b_count, 2) = i*nx_block + nx_min - 1
            blck_idx(b_count, 3) = (j-1)*ny_block + ny_min
            blck_idx(b_count, 4) = j*ny_block + ny_min - 1
            blck_idx(b_count, 5) = (k-1)*nz_block + nz_min
            blck_idx(b_count, 6) = k*nz_block + nz_min - 1
            if (i==nblocks(1)) blck_idx(b_count, 2)= nx_max
            if (j==nblocks(2)) blck_idx(b_count, 4)= ny_max
            if (k==nblocks(3)) blck_idx(b_count, 6)= nz_max
            b_count = b_count + 1
         end do
      end do
   end do
   b_idx_node = blck_idx(irank,:)
end subroutine

subroutine find_index_2read(idx_in)
   implicit none
   integer                              :: i, j, k, count_per
   integer, dimension(:), intent(in)    :: idx_in
   integer, dimension(6)                :: idx_tmp, pos_inbox
   integer, dimension(2)                :: per_x, per_y, per_z
   integer, dimension(2)                :: id_x, id_y, id_z

   per_x = 0
   per_y = 0
   per_z = 0
   ldata(1)  = idx_in(2) - idx_in(1) + 1
   ldata(2)  = idx_in(4) - idx_in(3) + 1 
   ldata(3)  = idx_in(6) - idx_in(5) + 1
   if ((idx_in(1)-f_size(1)) .GE. 1) then
      idx_tmp(1) = idx_in(1) - f_size(1)
      delta_idx(1)  = f_size(1)
      ldata(1) = ldata(1) + f_size(1)
      pos_inbox(1) = 1
   else
      delta_idx(1) = idx_in(1) - 1
      ldata(1) = ldata(1) + delta_idx(1)
      idx_tmp(1) = 1
      pos_inbox(1) = 1
      if (periodic .AND. per_inX) then
         per_x(1) = 1
         ldata(1) = ldata(1) - delta_idx(1) + f_size(1)
         pos_inbox(1) = f_size(1) - delta_idx(1) + 1
      end if 
   end if

   if ((idx_in(3)-f_size(2)) .GE. 1) then
      idx_tmp(3) = idx_in(3) - f_size(2)
      delta_idx(3)  = f_size(2)
      ldata(2) = ldata(2) + f_size(2)
      pos_inbox(3) = 1
   else
      delta_idx(3) = idx_in(3) - 1
      ldata(2) = ldata(2) + delta_idx(3)
      idx_tmp(3) = 1
      pos_inbox(3) = 1
      if (periodic .AND. per_inY) then
         per_y(1) = 1
         ldata(2) = ldata(2) - delta_idx(3) + f_size(2)
         pos_inbox(3) = f_size(2) - delta_idx(3) + 1
      end if
   end if

   if ((idx_in(5)-f_size(3)) .GE. 1) then
      idx_tmp(5) = idx_in(5) - f_size(3)
      delta_idx(5)  = f_size(3)
      ldata(3) = ldata(3) + f_size(3)
      pos_inbox(5) = 1
   else
      delta_idx(5) = idx_in(5) - 1
      ldata(3) = ldata(3) + delta_idx(5)
      idx_tmp(5) = 1
      pos_inbox(5) = 1
      if (periodic .AND. per_inZ) then
         per_z(1) = 1
         ldata(3) = ldata(3) - delta_idx(5) + f_size(3)
         pos_inbox(5) = f_size(3) - delta_idx(5) + 1
      end if
   end if

   if ((idx_in(2)+f_size(1)) .LE. max_dims(1)) then
      idx_tmp(2) = idx_in(2) + f_size(1)
      delta_idx(2)  = f_size(1)
      ldata(1) = ldata(1) + f_size(1)
      pos_inbox(2) = ldata(1)
   else
      delta_idx(2) = max_dims(1) - idx_in(2)
      ldata(1) = ldata(1) + delta_idx(2)
      idx_tmp(2) = max_dims(1)
      pos_inbox(2) = ldata(1)
      if (periodic .AND. per_inX) then
         per_x(2) = 1
         pos_inbox(2) = pos_inbox(1) + idx_tmp(2) - idx_tmp(1)
         ldata(1) = ldata(1) - delta_idx(2) + f_size(1)
      end if
   end if

   if ((idx_in(4)+f_size(2)) .LE. max_dims(2)) then
      idx_tmp(4) = idx_in(4) + f_size(2)
      delta_idx(4)  = f_size(2)
      ldata(2) = ldata(2) + f_size(2)
      pos_inbox(4) = ldata(2)
   else
      delta_idx(4) = max_dims(2) - idx_in(4)
      ldata(2) = ldata(2) + delta_idx(4)
      idx_tmp(4) = max_dims(2)
      pos_inbox(4) = ldata(2)
      if (periodic .AND. per_inY) then
         per_y(2) = 1
         pos_inbox(4) = pos_inbox(3) + idx_tmp(4) - idx_tmp(3)
         ldata(2) = ldata(2) - delta_idx(4) + f_size(2)
      end if
   end if

   if ((idx_in(6)+f_size(3)) .LE. max_dims(3)) then
      idx_tmp(6) = idx_in(6) + f_size(3)
      delta_idx(6)  = f_size(3)
      ldata(3) = ldata(3) + f_size(3)
      pos_inbox(6) = ldata(3)
   else
      delta_idx(6) = max_dims(3) - idx_in(6)
      ldata(3) = ldata(3) + delta_idx(6)
      idx_tmp(6) = max_dims(3)
      pos_inbox(6) = ldata(3)
      if (periodic .AND. per_inZ) then
         per_z(2) = 1
         pos_inbox(6) = pos_inbox(5) + idx_tmp(6) - idx_tmp(5)
         ldata(3) = ldata(3) - delta_idx(6) + f_size(3)
      end if
   end if

   count_per = 0
   if (periodic) then
      do i = 1, 2
         if (per_x(i)==1) count_per = count_per + 1
         if (per_y(i)==1) count_per = count_per + 1
         if (per_z(i)==1) count_per = count_per + 1
         do j = 1, 2
            if (per_x(i)*per_y(j)==1) count_per =count_per + 1
            if (per_x(i)*per_z(j)==1) count_per = count_per + 1
            if (per_y(i)*per_z(j)==1) count_per = count_per + 1
            do k = 1,2
               if (per_x(i)*per_y(j)*per_z(k)==1) count_per = count_per + 1                       
            end do
         end do
      end do
   end if

   if (.NOT. ALLOCATED(idx_blck)) allocate(idx_blck(1+count_per,6),pos_blck(1+count_per,6))
   idx_blck(1,:) = idx_tmp
   pos_blck(1,:) = pos_inbox
   
   if (periodic) then
      count_per = 1
      do i = 1, 2
         if (per_x(i)==1) then
            count_per = count_per + 1
            idx_blck(count_per,:) = idx_tmp
            pos_blck(count_per,:) = pos_inbox
            if (i==1) then
               idx_blck(count_per,1) = max_dims(1) - f_size(1) + delta_idx(1) + 1
               idx_blck(count_per,2) = max_dims(1)
               delta_idx(1) = f_size(1)
               id_x(i) = count_per
               pos_blck(count_per,1) = 1
               pos_blck(count_per,2) = pos_inbox(1) - 1
            else
               idx_blck(count_per,1) = 1
               idx_blck(count_per,2) = 1 + f_size(1) - delta_idx(2) - 1
               delta_idx(2) = f_size(1)
               id_x(i) = count_per
               pos_blck(count_per,1) = pos_inbox(2) + 1
               pos_blck(count_per,2) = ldata(1)
            end if
         end if

         if (per_y(i)==1) then
            count_per = count_per + 1
            idx_blck(count_per,:) = idx_tmp
            pos_blck(count_per,:) = pos_inbox
            if (i==1) then
               idx_blck(count_per,3) = max_dims(2) - f_size(2) + delta_idx(3) + 1
               idx_blck(count_per,4) = max_dims(2)
               delta_idx(3) = f_size(2)
               id_y(i) = count_per
               pos_blck(count_per,3) = 1
               pos_blck(count_per,4) = pos_inbox(3) - 1
            else
               idx_blck(count_per,3) = 1
               idx_blck(count_per,4) = 1 + f_size(2) - delta_idx(4) - 1
               delta_idx(4) = f_size(2)
               id_y(i) = count_per
               pos_blck(count_per,3) = pos_inbox(4) + 1
               pos_blck(count_per,4) = ldata(2)
            end if
         end if
         if (per_z(i)==1) then
            count_per = count_per + 1
            idx_blck(count_per,:) = idx_tmp
            pos_blck(count_per,:) = pos_inbox
            if (i==1) then
               idx_blck(count_per,5) = max_dims(3) - f_size(3) + delta_idx(5) + 1
               idx_blck(count_per,6) = max_dims(3)
               delta_idx(5) = f_size(3)
               id_z(i) = count_per
               pos_blck(count_per,5) = 1
               pos_blck(count_per,6) = pos_inbox(5) - 1
            else
               idx_blck(count_per,5) = 1
               idx_blck(count_per,6) = 1 + f_size(3) - delta_idx(6) - 1
               delta_idx(6) = f_size(3)
               id_z(i) = count_per
               pos_blck(count_per,5) = pos_inbox(6) + 1
               pos_blck(count_per,6) = ldata(3)
            end if
         end if
      end do
      do i = 1, 2
         do j = 1 ,2
            if (per_x(i)*per_y(j)==1) then
               count_per = count_per + 1
               idx_blck(count_per,:) = idx_tmp
               idx_blck(count_per,1:2) = idx_blck(id_x(i),1:2)
               idx_blck(count_per,3:4) = idx_blck(id_y(j),3:4)
               pos_blck(count_per,:) = pos_inbox
               pos_blck(count_per,1:2) = pos_blck(id_x(i),1:2)
               pos_blck(count_per,3:4) = pos_blck(id_y(j),3:4)
            end if
            if (per_y(i)*per_z(j)==1) then
               count_per = count_per + 1
               idx_blck(count_per,:) = idx_tmp
               idx_blck(count_per,3:4) = idx_blck(id_y(i),3:4)
               idx_blck(count_per,5:6) = idx_blck(id_z(j),5:6)
               pos_blck(count_per,:) = pos_inbox
               pos_blck(count_per,3:4) = pos_blck(id_y(i),3:4)
               pos_blck(count_per,5:6) = pos_blck(id_z(j),5:6)
            end if
            if (per_x(i)*per_z(j)==1) then
               count_per = count_per + 1
               idx_blck(count_per,:) = idx_tmp
               idx_blck(count_per,1:2) = idx_blck(id_x(i),1:2)
               idx_blck(count_per,5:6) = idx_blck(id_z(j),5:6)
               pos_blck(count_per,:) = pos_inbox
               pos_blck(count_per,1:2) = pos_blck(id_x(i),1:2)
               pos_blck(count_per,5:6) = pos_blck(id_z(j),5:6)
            end if
         end do
       end do
      do i = 1, 2
         do j = 1, 2
            do k = 1, 2
               if (per_x(i)*per_y(j)*per_z(k)==1) then
                  count_per = count_per + 1
                  idx_blck(count_per,1:2) = idx_blck(id_x(i),1:2)
                  idx_blck(count_per,3:4) = idx_blck(id_y(j),3:4)
                  idx_blck(count_per,5:6) = idx_blck(id_z(k),5:6)
                  pos_blck(count_per,1:2) = pos_blck(id_x(i),1:2)
                  pos_blck(count_per,3:4) = pos_blck(id_y(j),3:4)
                  pos_blck(count_per,5:6) = pos_blck(id_z(k),5:6)
               end if
            end do
         end do
      end do    
   end if
end subroutine find_index_2read

subroutine read_local_coord(index_loc,pos_loc)
   implicit none

   integer, dimension(6)                         :: index_loc
   integer, dimension(6)                         :: pos_loc
   
   xcoord_loc(pos_loc(1):pos_loc(2)) = xcoord(index_loc(1):index_loc(2))
   ycoord_loc(pos_loc(3):pos_loc(4)) = ycoord(index_loc(3):index_loc(4))
   zcoord_loc(pos_loc(5):pos_loc(6)) = zcoord(index_loc(5):index_loc(6))
end subroutine

subroutine compute_delta(f_lx, f_ly, f_lz, f_rx, f_ry, f_rz, delta_loc)
implicit none

integer, intent(in)             :: f_lx, f_ly, f_lz, f_rx, f_ry, f_rz
integer                         :: iloc, step
real(WP)                        :: dx, dy, dz, deltaX, deltaY, deltaZ
real(WP), intent(out)           :: delta_loc
real(WP)                        :: max_dx, max_dy, max_dz

if (geometry) then
   max_dx = abs(xcoord(nx2) - xcoord(1))
   max_dy = abs(ycoord(ny2) - ycoord(1))
   max_dz = abs(zcoord(nz2) - zcoord(1))

   if ((xcoord_loc(f_lx)-xcoord_loc(f_rx))*(f_lx-f_rx) .GE. 0) then
      deltaX = abs(xcoord_loc(f_rx)-xcoord_loc(f_lx))
   else
      step = 1
      deltaX = 0.0
      do iloc = f_lx+step, f_rx, step
         dx = xcoord_loc(iloc - step) - xcoord_loc(iloc)
         if (abs(abs(dx)-max_dx) .LT. 1e-8) then
            if (abs(iloc-f_rx) .GT. abs(iloc-f_lx)) then
               dx = xcoord_loc(iloc)-xcoord_loc(iloc+step)
            else 
               dx = xcoord_loc(iloc-2*step)-xcoord_loc(iloc-step)
            end if
         end if
         deltaX = deltaX + dx
      end do
      deltaX = abs(deltaX)
   end if

   if ((ycoord_loc(f_ly)-ycoord_loc(f_ry))*(f_ly-f_ry) .GE. 0) then
      deltaY = abs(ycoord_loc(f_ry)-ycoord_loc(f_ly))
   else
      step = 1
      deltaY = 0.0
      do iloc = f_ly+step, f_ry, step
         dy = ycoord_loc(iloc - step) - ycoord_loc(iloc)
         if (abs(abs(dy)-max_dy) .LT. 1e-8) then
            if (abs(iloc-f_ry) .GT. abs(iloc-f_ly)) then
               dy = ycoord_loc(iloc)-ycoord_loc(iloc+step)
            else
               dy = ycoord_loc(iloc-2*step)-ycoord_loc(iloc-step)
            end if
         end if
         deltaY = deltaY + dy
      end do
      deltaY  = abs(deltaY)
   end if

   if ((zcoord_loc(f_lz)-zcoord_loc(f_rz))*(f_lz-f_rz) .GE. 0) then
      deltaZ = abs(zcoord_loc(f_rz)-zcoord_loc(f_lz))
   else
      step = 1
      deltaZ = 0.0
      do iloc = f_lz+step, f_rz, step
         dz = zcoord_loc(iloc - step) - zcoord_loc(iloc)
         if (abs(abs(dz)-max_dz) .LT. 1e-8) then
            if (abs(iloc-f_rz) .GT. abs(iloc-f_lz)) then
               dz = zcoord_loc(iloc)-zcoord_loc(iloc+step)
            else
               dz = zcoord_loc(iloc-2*step)-zcoord_loc(iloc-step)
            end if
         end if
         deltaZ = deltaZ + dz
      end do
      deltaZ  = abs(deltaZ)
   end if

   delta_loc = (deltaX*deltaY*deltaZ)**(1.0/3.0)
   
end if
end subroutine compute_delta

subroutine guassian_nondimension(dr, G_loc)
   integer              :: i, j, k
   real(WP), intent(in) :: dr
   real(WP), dimension(:,:,:), intent(out) :: G_loc
   real(WP)             :: pi
   real(WP)             :: dx_tmp, dy_tmp, dz_tmp, r2
   real(WP)             :: deltaX, deltaY, deltaZ, delta
   
   pi = 4*atan(1.0)
   G_loc = 1.0
   deltaX = 2*f_size(1)*dr
   deltaY = 2*f_size(2)*dr
   deltaZ = 2*f_size(3)*dr
   delta = (deltaX*deltaY*deltaZ)**(1.0/3.0)
   if (filter_func .EQ. "Gaussian") then
       print*, "Filtering function is Gaussian"
       do i = -f_size(1), f_size(1)
          do j = -f_size(2), f_size(2)
             do k =  -f_size(3), f_size(3)
                dx_tmp = i*dr
                dy_tmp = j*dr
                dz_tmp = k*dr
                r2 = dx_tmp*dx_tmp + dy_tmp*dy_tmp + dz_tmp*dz_tmp
                G_loc(i+f_size(1)+1,j+f_size(2)+1,k+f_size(3)+1) = sqrt(6/(pi*delta*delta))*exp(-6*Gaussian_coef*r2/(delta*delta))
             end do
          end do
       end do
   end if
!   G = 0.0
!   G(f_size(1)+1,f_size(2)+1,f_size(3)+1)   = 1.0
end subroutine guassian_nondimension

subroutine guassian_dimensional(r_loc, delta_loc, G_n)
   real(WP), intent(in)  :: r_loc, delta_loc
   real(WP), intent(out) :: G_n
   real(WP)              :: pi

   pi = 4*atan(1.0)
   G_n = 1.0
   if (filter_func .EQ. "Gaussian") then
      G_n = sqrt(6/(pi*delta_loc*delta_loc))*exp(-6*Gaussian_coef*r_loc**2/(delta_loc*delta_loc))
   end if
end subroutine guassian_dimensional


subroutine gaussian_new(dr_x, dr_y, dr_z, i , j, k, delta_loc, G_n)
   integer              :: i, j, k
   real(WP), intent(in) :: dr_x, dr_y, dr_z
   real(WP)             :: delta_loc
   real(WP), intent(out) :: G_n
   real(WP)             :: pi
   real(WP)             :: dx_tmp, dy_tmp, dz_tmp, r2
   
   pi = 4*atan(1.0)
   G_n = 1.0
   if (filter_func .EQ. "Gaussian") then  
       dx_tmp = i*dr_x
       dy_tmp = j*dr_y
       dz_tmp = k*dr_z
       r2 = dx_tmp*dx_tmp + dy_tmp*dy_tmp + dz_tmp*dz_tmp
       !delta_loc = (dr_x+dr_y+dr_z)*16!/3??!!!fixed!?
       G_n = sqrt(6/(pi*delta_loc*delta_loc))*exp(-6*Gaussian_coef*r2/(delta_loc*delta_loc))
   end if
end subroutine gaussian_new


subroutine apply_filter(data_in, data_out)
implicit none
integer         :: i, j, k
integer         :: f_lx, f_ly, f_lz, f_rx, f_ry, f_rz
integer         :: g_lx, g_ly, g_lz, g_rx, g_ry, g_rz
real(WP)                                        :: G_tot, f_tmp
real(WP), dimension(:,:,:), intent(in)          :: data_in
real(WP), dimension(:,:,:), intent(out)         :: data_out


if (.NOT. geometry) then
   do k = delta_idx(5)+1, ldata(3)-delta_idx(6)
      do j = delta_idx(3)+1, ldata(2)-delta_idx(4)
         do i = delta_idx(1)+1, ldata(1)-delta_idx(2)
            g_lx = 1
            g_ly = 1
            g_lz = 1
            g_rx = 2*f_size(1) + 1
            g_ry = 2*f_size(2) + 1
            g_rz = 2*f_size(3) + 1
   
            if ((i-f_size(1)).LE. 0) then
               f_lx = 1
               g_lx = f_size(1) - i + 2
            else
               f_lx = i - f_size(1)
            end if
            if ((j-f_size(2)).LE. 0) then
               f_ly = 1
               g_ly = f_size(2) - j + 2
            else
               f_ly = j - f_size(2)
            end if
            if ((k-f_size(3)).LE. 0) then
               f_lz = 1
               g_lz = f_size(3) - k + 2
            else
               f_lz = k - f_size(3)
            end if
   
            if ((i+f_size(1)).GT. ldata(1)) then
               f_rx = ldata(1)
               g_rx = f_size(1) + ldata(1) - i + 1
            else
               f_rx = i + f_size(1)
            end if
            if ((j+f_size(2)).GT. ldata(2)) then
               f_ry = ldata(2)
               g_ry = f_size(2) + ldata(2) - j + 1
            else
               f_ry = j + f_size(2)
            end if
            if ((k+f_size(3)).GT. ldata(3)) then
               f_rz = ldata(3)
               g_rz = f_size(3) + ldata(3) - k + 1
            else
               f_rz = k + f_size(3)
            end if
            if (filter_func .EQ. "Gaussian") then
                f_tmp = sum(data_in(f_lx:f_rx,f_ly:f_ry,f_lz:f_rz)*G(g_lx:g_rx,g_ly:g_ry,g_lz:g_rz))
            else
                f_tmp = sum(data_in(f_lx:f_rx,f_ly:f_ry,f_lz:f_rz))
            end if 
            G_tot = sum(G(g_lx:g_rx,g_ly:g_ry,g_lz:g_rz))
            G_tot = 1/G_tot
            data_out(i-delta_idx(1),j-delta_idx(3),k-delta_idx(5)) = f_tmp*G_tot
         end do
      end do
   end do
else
   print*, "ERROR: Applying non-dimensionalized filtering operation on a geometric files!, Deactivate the geometry in input file"
end if
end subroutine apply_filter

subroutine apply_filter1(data_in, data_out, delta_loc)
implicit none
integer         :: i, j, k, i_f, j_f, k_f
integer         :: x_pos, y_pos, z_pos
integer         :: f_lx, f_ly, f_lz, f_rx, f_ry, f_rz
integer         :: g_x, g_y, g_z, add_x, add_y, add_z
real(WP)         :: dr_x_new, dr_y_new, dr_z_new, delta_loc
real(WP)                                        :: G_tot, f_tmp, G_new
real(WP), dimension(:,:,:), intent(in)          :: data_in
real(WP), dimension(:,:,:), intent(out)         :: data_out


if (geometry) then
   do k = delta_idx(5)+1, ldata(3)-delta_idx(6)
      do j = delta_idx(3)+1, ldata(2)-delta_idx(4)
         do i = delta_idx(1)+1, ldata(1)-delta_idx(2)
            f_tmp = 0.0
            G_tot = 0.0

            if ((i-f_size(1)).LE. 0) then
               f_lx = 1
               add_x = f_size(1)-i+1
            else
               f_lx = i - f_size(1)
               add_x = 0
            end if
            if ((j-f_size(2)).LE. 0) then
               f_ly = 1
               add_y = f_size(2) -j+1
            else
               f_ly = j - f_size(2)
               add_y = 0
            end if
            if ((k-f_size(3)).LE. 0) then
               f_lz = 1
               add_z = f_size(3) - k+1
            else
               f_lz = k - f_size(3)
               add_z = 0
            end if
   
            if ((i+f_size(1)).GT. ldata(1)) then
               f_rx = ldata(1)
            else
               f_rx = i + f_size(1)
            end if
            if ((j+f_size(2)).GT. ldata(2)) then
               f_ry = ldata(2)
            else
               f_ry = j + f_size(2)
            end if
            if ((k+f_size(3)).GT. ldata(3)) then
               f_rz = ldata(3)
            else
               f_rz = k + f_size(3)
            end if

            do k_f = f_lz, f_rz
               do j_f = f_ly, f_ry
                  do i_f = f_lx, f_rx
                     !compute box size with i_f, j_f (z should always be the

                     !can be used instead of xcoord,y_.. for  subdomain
                     !(with some changes)
                     if (.NOT.  subdomain) then !only works when periodic direction has an equal grid
                        x_pos = i_f + b_idx_loc(1) -1 
                        y_pos = j_f + b_idx_loc(3) -1 
                        z_pos = k_f + b_idx_loc(5) -1 

                        if (i_f == 1) then
                           dr_x_new = xcoord(x_pos+1)-xcoord(x_pos)
                        else if (i_f >= nx2) then
                           dr_x_new = xcoord(nx2)-xcoord(nx2-1)
                        else 
                           dr_x_new = (xcoord(x_pos)-xcoord(x_pos-1))/2 + (xcoord(x_pos+1)-xcoord(x_pos))/2
                        end if

                        if (j_f == 1) then
                           dr_y_new = ycoord(y_pos+1)-ycoord(y_pos)
                        else if (j_f >= ny2) then
                           dr_y_new = ycoord(ny2)-ycoord(ny2-1)
                        else 
                           dr_y_new = (ycoord(y_pos)-ycoord(y_pos-1))/2 + (ycoord(y_pos+1)-ycoord(y_pos))/2
                        end if

                        if (k_f == 1) then
                           dr_z_new = zcoord(z_pos+1)-zcoord(z_pos)
                        else if (k_f >= nz2) then
                           dr_z_new = zcoord(nz2)-zcoord(nz2-1)
                        else 
                           dr_z_new = (zcoord(z_pos)-zcoord(z_pos-1))/2 + (zcoord(z_pos+1)-zcoord(z_pos))/2
                        end if
                     end if

                     g_x = i_f-f_lx+add_x+1
                     g_y = j_f-f_ly+add_y+1
                     g_z = k_f-f_lz+add_z+1
                     call gaussian_new(dr_x_new, dr_y_new, dr_z_new, g_x, g_y, g_z, delta_loc, G_new)
                     f_tmp = f_tmp +data_in(i_f,j_f,k_f)*G_new
                     G_tot = G_tot + G_new
                  end do
               end do
            end do
            data_out(i-delta_idx(1),j-delta_idx(3),k-delta_idx(5)) = f_tmp/G_tot
         end do
      end do
   end do
else
   print*, "ERROR: Applying dimensionalized filtering operation on a non-geometric files!, Activate the geometry in input file"
end if
end subroutine apply_filter1


subroutine apply_filter_stretched(data_in, data_out)
implicit none
integer         :: i, j, k, i_f, j_f, k_f
integer         :: f_lx, f_ly, f_lz, f_rx, f_ry, f_rz
integer         :: iloc, jloc, kloc, step
real(WP)        :: rx, ry, rz, max_dx, max_dy, max_dz
real(WP)        :: dx, dy, dz, r_tot, delta
real(WP)                                        :: G_tot, f_tmp, G_loc
real(WP), dimension(:,:,:), intent(in)          :: data_in
real(WP), dimension(:,:,:), intent(out)         :: data_out


if (geometry) then
   max_dx = abs(xcoord(nx2) - xcoord(1))
   max_dy = abs(ycoord(ny2) - ycoord(1))
   max_dz = abs(zcoord(nz2) - zcoord(1))
   !print*, "max_dx", "max_dy", "max_dz"
   !print*, max_dx, max_dy, max_dz
   do k = delta_idx(5)+1, ldata(3)-delta_idx(6)
      do j = delta_idx(3)+1, ldata(2)-delta_idx(4)
         do i = delta_idx(1)+1, ldata(1)-delta_idx(2)
            f_tmp = 0.0
            G_tot = 0.0

            if ((i-f_size(1)).LE. 0) then
               f_lx = 1
            else
               f_lx = i - f_size(1)
            end if
            if ((j-f_size(2)).LE. 0) then
               f_ly = 1
            else
               f_ly = j - f_size(2)
            end if
            if ((k-f_size(3)).LE. 0) then
               f_lz = 1
            else
               f_lz = k - f_size(3)
            end if
   
            if ((i+f_size(1)).GT. ldata(1)) then
               f_rx = ldata(1)
            else
               f_rx = i + f_size(1)
            end if
            if ((j+f_size(2)).GT. ldata(2)) then
               f_ry = ldata(2)
            else
               f_ry = j + f_size(2)
            end if
            if ((k+f_size(3)).GT. ldata(3)) then
               f_rz = ldata(3)
            else
               f_rz = k + f_size(3)
            end if

            call compute_delta(f_lx, f_ly, f_lz, f_rx, f_ry, f_rz, delta)

            do k_f = f_lz, f_rz
               do j_f = f_ly, f_ry
                  do i_f = f_lx, f_rx

                     if ((xcoord_loc(i)-xcoord_loc(i_f))*(i-i_f) .GE. 0) then
                        rx = xcoord_loc(i)-xcoord_loc(i_f)
                     else
                        if (i .GT. i_f) then
                           step = -1
                        else
                           step = 1
                        end if
                        rx = 0.0
                        do iloc = i+step, i_f, step
                           dx = xcoord_loc(iloc - step) - xcoord_loc(iloc)
                           if (abs(abs(dx)-max_dx) .LT. 1e-8) then
                              dx = xcoord_loc(iloc-2*step)-xcoord_loc(iloc-step)
                           end if
                           rx = rx + dx 
                        end do
                     end if 

                     if ((ycoord_loc(j)-ycoord_loc(j_f))*(j-j_f) .GE. 0) then
                        ry = ycoord_loc(j)-ycoord_loc(j_f)
                     else
                        if (j .GT. j_f) then
                           step = -1
                        else
                           step = 1
                        end if
                        ry = 0.0
                        do jloc = j+step, j_f, step
                           dy = ycoord_loc(jloc - step) - ycoord_loc(jloc)
                           if (abs(abs(dy)-max_dy) .LT. 1e-8) then
                              dy = ycoord_loc(jloc-2*step)-ycoord_loc(jloc-step)
                           end if
                           ry = ry + dy
                        end do
                     end if

                     if ((zcoord_loc(k)-zcoord_loc(k_f))*(k-k_f) .GE. 0) then
                        rz = zcoord_loc(k)-zcoord_loc(k_f)
                     else
                        if (k .GT. k_f) then
                           step = -1
                        else
                           step = 1
                        end if
                        rz = 0.0
                        do kloc = k+step, k_f, step
                           dz = zcoord_loc(kloc - step) - zcoord_loc(kloc)
                           if (abs(abs(dz)-max_dz) .LT. 1e-8) then
                              dz = zcoord_loc(kloc-2*step)-zcoord_loc(kloc-step)
                           end if
                           rz = rz + dz
                        end do
                     end if


                     r_tot = sqrt(rx*rx + ry*ry +  rz*rz)                          
                     call guassian_dimensional(r_tot, delta, G_loc)
                     f_tmp = f_tmp +data_in(i_f,j_f,k_f)*G_loc
                     G_tot = G_tot + G_loc
                  end do
               end do
            end do
            data_out(i-delta_idx(1),j-delta_idx(3),k-delta_idx(5)) = f_tmp/G_tot
         end do
      end do
   end do
else
   print*, "ERROR: Applying dimensionalized filtering operation on a non-geometric files!, Activate the geometry in input file"
end if
end subroutine apply_filter_stretched

subroutine extend_nga(data_or, data_ex, idx_per)

implicit none

integer         :: dist_z
integer, dimension(6), intent(out)         :: idx_per
real(WP), dimension(:,:,:), intent(in)          :: data_or
real(WP), dimension(:,:,:), intent(out)          :: data_ex

dist_z = nz_max-nz_min+1 !add to data_in?
idx_per = b_idx_loc
!only works for this specific case (PlanaFlame). Needs to be extended like below for other
!cases
!data_ex(f_size(1)*per_x(1)+1:per_x(1)*f_size(1)+dist_x,...) = data_or  instead
!of data_ex(:,:f_size(3)+1:dist_z+f_size(3)) = data_or
if (f_size(1)+f_size(2)+f_size(3) .GE. 1) then
   if (periodic) then
      !if per_inX then
         !...
      !if per_inY then
         !...
      if (per_inZ) then
         idx_per(5) = b_idx_loc(5)+f_size(3)
         idx_per(6) = b_idx_loc(6)+f_size(3)
         data_ex(:,:,f_size(3)+1:dist_z+f_size(3)) = data_or
         data_ex(:,:,1:f_size(3)) = data_or(:,:,dist_z+1-f_size(3):dist_z)
         data_ex(:,:,dist_z+1+f_size(3):dist_z+2*f_size(3)) = data_or(:,:,1:f_size(3))
      end if
      !if (per_inX and per_inY) then
         !... 
      !if (per_inX and per_inZ) then
         !... 
      !.
      !.
      !.
      !.
   end if
else
   data_ex = data_or
end if

end subroutine extend_nga


end module utilities
