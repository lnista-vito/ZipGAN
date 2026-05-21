module read_box_nga
  use parallel
  use precision
  use fileio
  use parser
  use data_in

  implicit none
  !integer :: nx_min, nx_max, ny_min, ny_max, nz_min, nz_max
  integer :: nvars1, ntime1
  integer, allocatable  :: var_index_nga(:), avalvar_nga(:), avalvar_nga_index(:)
  character(len=str_short), allocatable :: names(:)

contains

subroutine box_nga(filename_loc)
  character(len=str_medium_2) :: filename_loc
  integer :: iunit1, ierr
  integer :: i, j
  real(WP), allocatable :: x1(:), y1(:), z1(:)
  
  !!***** Open the binary files                                                                                                       ! Because NGA - Binary file
  call BINARY_FILE_OPEN(iunit1, trim(filename_loc), "r", ierr)

  !!***** Read data sizes
  call BINARY_FILE_READ(iunit1, ntime1, 1, kind(ntime1), ierr)                                                                        ! reads intial time
  call BINARY_FILE_READ(iunit1, nx1, 1,    kind(nx1), ierr)                                                                           ! no. of points in x y z
  call BINARY_FILE_READ(iunit1, ny1, 1,    kind(ny1), ierr)
  call BINARY_FILE_READ(iunit1, nz1, 1,    kind(nz1), ierr)
  call BINARY_FILE_READ(iunit1, nvars1, 1, kind(nvars1), ierr)                                                                        ! Number of variables

  if(irank == iroot) then
     print '(A,i)', 'ntime :   ', ntime1
     print '(A,i)', 'nx :      ', nx1                                                                                                  ! nx1,ny1,nz1 number of points in the domain in three directions
     print '(A,i)', 'ny :      ', ny1
     print '(A,i)', 'nz :      ', nz1
     print '(A,i)', 'nvars :   ', nvars1
  end if

  !!***** reading the grid coordinates: X, Y, Z!
  if( .NOT. ALLOCATED(x1)) allocate (x1(nx1), y1(ny1), z1(nz1))
  do i = 1, nx1
       call BINARY_FILE_READ(iunit1, x1(i), 1, kind(x1), ierr)
  end do
  do i = 1, ny1
       call BINARY_FILE_READ(iunit1, y1(i), 1, kind(x1), ierr)
  end do
  do i = 1, nz1
       call BINARY_FILE_READ(iunit1, z1(i), 1, kind(x1), ierr)
  end do

  if(irank == iroot) then
  print '(A,f8.6)', "min x-value in domain:  ", minval(x1); print '(A,f8.6)', "max x-value in domain:  ", maxval(x1)
  print '(A,f8.6)', "min y-value in domain:  ", minval(y1); print '(A,f8.6)', "max y-value in domain:  ", maxval(y1)
  print '(A,f8.6)', "min z-value in domain:  ", minval(z1); print '(A,f8.6)', "max z-value in domain:  ", maxval(z1)
  end if

  !!***** Check the subdomain to be in domain!!!
  if (subdomain) then
     if (x_min .lt. minval(X1)) print*, 'WARNING! the x_min inputed for subdomain is out of the domain,we will condsider the domain boundary as x_min=', minval(x1)
     if (x_max .gt. maxval(x1)) print*, 'WARNING! the x_max inputed for subdomain is out of the domain,we will condsider domain boundary as x_max=', maxval(x1)
     if (y_min .lt. minval(Y1)) print*, 'WARNING! the y_min inputed for subdomain is out of the domain,we will condsider domain boundary as y_min=', minval(y1)
     if (y_max .gt. maxval(y1)) print*, 'WARNING! the y_max inputed for subdomain is out of the domain,we will condsider domain boundary as y_max=', maxval(y1)
     if (z_min .lt. minval(Z1)) print*, 'WARNING! the z_min inputed for subdomain is out of the domain,we will condsider domain boundary as z_min=', minval(z1)
     if (z_max .gt. maxval(z1)) print*, 'WARNING! the z_max inputed for subdomain is out of the domain,we will condsider domain boundary as z_max=', maxval(z1)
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

  if(irank == iroot) then
  print *, 'the collected subdomain/domain boundries are:'
  print '(A,f8.6)', 'x_min =  ', x1(nx_min); print '(A,f8.6)', 'x_max =  ', x1(nx_max)
  print '(A,f8.6)', 'y_min =  ', y1(ny_min); print '(A,f8.6)', 'y_max =  ', y1(ny_max)
  print '(A,f8.6)', 'z_min =  ', z1(nz_min); print '(A,f8.6)', 'z_max =  ', z1(nz_max)

  print '(A,i)', 'nx_min =  ', nx_min; print '(A,i)', 'nx_max =  ', nx_max
  print '(A,i)', 'ny_min =  ', ny_min; print '(A,i)', 'ny_max =  ', ny_max
  print '(A,i)', 'nz_min =  ', nz_min; print '(A,i)', 'nz_max =  ', nz_max
  end if

  nx2 = nx_max - nx_min + 1                                                                                                          ! these are the number of points in the subdomain in three directions 
  ny2 = ny_max - ny_min + 1
  nz2 = nz_max - nz_min + 1

  if (.NOT. ALLOCATED(max_dims)) allocate(max_dims(3))
  max_dims(1) = nx2
  max_dims(2) = ny2
  max_dims(3) = nz2

  if(irank == iroot) then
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

!  print*, "coordinates"
!  do i = 1, 5
!     print*, xcoord(i), ycoord(i), zcoord(i)
!  end do

!  print*, "reading subdomian done"

  !!**** Read the variable name and check with the input variable 
  if( .NOT. ALLOCATED(names)) allocate(names(nvars1), avalvar_nga(nvars1))
  if( .NOT. ALLOCATED(var_index_nga)) allocate(var_index_nga(nvar))             ! nvars1 = total number of variables in the NGA file
  if( .NOT. ALLOCATED(avalvar_nga_index)) allocate(avalvar_nga_index(nvars1))
  do i = 1, nvars1                                                              ! nvar = number of variables we want to use
     call BINARY_FILE_READ(iunit1, names(i), str_short, kind(names), ierr)      ! reads the variables in the 'names' string
     avalvar_nga(i)=0
     do j= 1, nvar
        !if (names(i) == var_name((fname_num-1)*nvar+j)) then                                       ! checking with input file, which variables to use 
        if (names(i) == var_name(j)) then                                       ! checking with input file, which variables to use 
           avalvar_nga(i) = 1                                                   ! puts 1 if the input variable is there in NGA file, other variables in NGA will have avalvar_nga = 0
           var_index_nga(j) = i                                                 ! gives index to the variables we want to use
           avalvar_nga_index(i) = j
        end if
     end do
  end do
  call BINARY_FILE_CLOSE(iunit1, ierr)

  lenvar=nx2*ny2*nz2                                                            ! lenvar : total number of points in the subdomain 
  deallocate(x1, y1, z1)

  if (irank == iroot) then
     print*, 'avalvar_nga'
     do i = 1, nvars1
        print*, names(i), avalvar_nga(i)
     end do
     print*, 'avalvar_nga_index'
     do i = 1, nvars1
        print*, avalvar_nga_index(i)
     end do
     print*, 'var_index_nga'
     do i = 1, nvar
        print*, var_index_nga(i)
     end do
     print*, "reading and checking availability of the variables done"
  end if

end subroutine box_nga

  !================================================

subroutine read_nga(filename_loc,nidx, d_out, length)
  character(len=str_medium_2) :: filename_loc
  integer :: nidx
  integer :: iunit1, ierr, dum_int, ldummy, counter
  integer :: i, j, l, m, n, length
  real(WP) :: dum_dp
  character(len=str_short) :: dum_c
  real(WP), allocatable :: Udummy(:,:,:), Udummy1(:,:,:,:)
  real(WP), dimension(:, :, :), intent(out) :: d_out

  !!***** Open the binary files
  !! Because NGA - Binary file
  if (irank==iroot) then
     print*,trim(filename_loc(1:length))
  end if
  call BINARY_FILE_OPEN(iunit1, trim(filename_loc(1:length)), "r", ierr)

  !!***** Read data sizes
  call BINARY_FILE_READ(iunit1, ntime1, 1, kind(ntime1), ierr) ! reads intial time
  call BINARY_FILE_READ(iunit1, nx1, 1, kind(nx1), ierr) ! no. of points in x y z
  call BINARY_FILE_READ(iunit1, ny1, 1, kind(ny1), ierr)
  call BINARY_FILE_READ(iunit1, nz1, 1, kind(nz1), ierr)
  call BINARY_FILE_READ(iunit1, nvars1, 1, kind(nvars1), ierr) ! Number of variables

  !!***** reading the grid coordinates: X, Y, Z!
  do i = 1, nx1+ny1+nz1
     call BINARY_FILE_READ(iunit1, dum_dp, 1, kind(dum_dp), ierr)
  end do
  !!**** Read the variable name and check with the input variable 
  do i = 1, nvars1
     call BINARY_FILE_READ(iunit1, dum_c, str_short, kind(dum_c), ierr)
  end do
  do j = 1, 2
     call BINARY_FILE_READ(iunit1, dum_dp, 1, kind(dum_dp), ierr)
  end do

  if( .NOT. ALLOCATED(Udummy)) allocate(Udummy(nx1,ny1,nz1),Udummy1(nvars1,nx2,ny2,nz2))
!  if( .NOT. ALLOCATED(var_data))  allocate(var_data(nvar*lenvar,2))

  ldummy=nx1*ny1*nz1
  counter=0
  do i = 1, nvars1
     if (avalvar_nga(i)== 0) then
        do j = 1, ldummy
           call BINARY_FILE_READ(iunit1, dum_dp, 1, kind(dum_dp), ierr)
        end do
     else
        counter=counter+1
        call BINARY_FILE_READ(iunit1, Udummy, ldummy, kind(Udummy), ierr)
        !d_out =Udummy(nx_min:nx_max,ny_min:ny_max,nz_min:nz_max)
        Udummy1(i,:,:,:) =Udummy(nx_min:nx_max,ny_min:ny_max,nz_min:nz_max)
        if (counter == nvar) go to 113
!        do n=1, nz2
!           do m=1, ny2
!              do l=1,nx2
!                 !var_data(lenvar*(avalvar_nga_index(i)-1)+(n-1)*nx2*ny2+(m-1)*nx2+l,nidx)=Udummy1(l,m,n)
!              end do
!           end do
!        end do
!        var_data(lenvar*(avalvar_nga_index(i)-1)+1:lenvar*avalvar_nga_index(i),nidx)=var_data(lenvar*(avalvar_nga_index(i)-1)+1:lenvar*avalvar_nga_index(i),nidx)
     end if
  end do

 113 continue
 d_out = Udummy1(var_index_nga(nidx),:,:,:)

 call BINARY_FILE_CLOSE(iunit1, ierr)

 deallocate (Udummy, Udummy1)

end subroutine read_nga

  !================================================

subroutine read_nga_mpi(filename_loc,nidx)                                                                                                
  character(len=str_long) :: filename_loc
  integer :: nidx
  integer :: iunit2, ierr
  integer :: i, j, l, m, n, ldummy
  real(WP), allocatable :: Udummy(:,:,:), Udummy1(:,:,:)
  integer(kind=MPI_Offset_kind) :: disp
  integer(kind=MPI_Offset_kind) :: ndx_MOK, ndy_MOK, ndz_MOK, ii_MOK, ll_MOK
  integer(kind=MPI_Offset_kind) :: WP_MOK, var_MOK, str_MOK
  integer(kind=MPI_Offset_kind) :: NVARS_MOK, NTIME_MOK, idx_MOK, snap_MOK  
  integer, dimension(MPI_STATUS_SIZE) :: status

  write(600+irank,*) irank, filename_loc

!  print*, "read data:"
!  print*, lenvar
!  print*, var_index_nga
  ldummy=nx1*ny1*nz1
!  print*, ldummy
!  print*, 'length of varaible: ', lenvar*nvar

  ! Resize some integers so MPI can write even the biggest files
  WP_MOK    = int(WP,        MPI_Offset_kind)
!  print*, "WP_MOK", WP_MOK
  str_MOK   = int(str_short, MPI_Offset_kind)
!  print*, "str_MOK", str_MOK
  NVARS_MOK = int(nvars1,    MPI_Offset_kind)
!  print*, "NVARS_MOK", NVARS_MOK
!  NTIME_MOK = int(ntime1,    MPI_Offset_kind)
  ndx_MOK   = int(nx1, MPI_Offset_kind)
!  print*, "ndx_MOK", ndx_MOK
  ndy_MOK   = int(ny1, MPI_Offset_kind)
!  print*, "ndy_MOK", ndy_MOK
  ndz_MOK   = int(nz1, MPI_Offset_kind)
!  print*, "ndz_MOK", ndz_MOK

!  if( .NOT. ALLOCATED(var_data))  allocate(var_data(nvar*lenvar,2))                                                                            
  if( .NOT. ALLOCATED(Udummy)) allocate(Udummy(nx1,ny1,nz1),Udummy1(nx2,ny2,nz2))                   
!  if( .NOT. ALLOCATED(Wvar_name))  allocate(Wvar_name(nvar))
 
  write(600+irank,*) "opening", irank, filename_loc 
  call MPI_FILE_OPEN(MPI_COMM_WORLD, trim(filename_loc), MPI_MODE_RDONLY, mpi_info_null, iunit2, ierr)
  write(600+irank,*) "opened", irank, filename_loc

  do i = 1, nvar                                                                                      
     ll_MOK = int(var_index_nga(i)-1, MPI_Offset_kind)
     disp = 5*4 + (ndx_MOK+ndy_MOK+ndz_MOK)*WP_MOK + str_MOK*NVARS_MOK &
            + 2*WP_MOK + ll_MOK*ndx_MOK*ndy_MOK*ndz_MOK*WP_MOK
!     print*, "disp: ", disp

     call MPI_FILE_SET_VIEW(iunit2, disp, MPI_INTEGER, MPI_INTEGER, "native", mpi_info_null, ierr)
     call MPI_FILE_READ(iunit2, Udummy, ldummy, MPI_REAL_WP, status, ierr)                                  ! here reading the entire domain values for one variable into Udummy 

     Udummy1=Udummy(nx_min:nx_max,ny_min:ny_max,nz_min:nz_max)                                              ! here reading the subdomain into Udummy1 

!    Wvar_name(i) = names(i)
!    print*, trim("Reading the Variable:"), trim(Wvar_name(counter+1))

     do n=1, nz2
        do m=1, ny2
           do l=1,nx2
!              var_data(lenvar*(i-1)+(n-1)*nx2*ny2+(m-1)*nx2+l,nidx)=Udummy1(l,m,n)
           end do
        end do
     end do
!     var_data(lenvar*(i-1)+1:lenvar*i,nidx)=var_data(lenvar*(i-1)+1:lenvar*i,nidx)
  end do 
  call MPI_FILE_CLOSE(iunit2, ierr)

  deallocate(Udummy, Udummy1)

!  do i=1, nvar
!     print*, var_name(i)
!     do j=1, 10
!        print*, var_data(lenvar*(i-1)+j,nidx)
!     end do
!     print*, "max: ", maxval(var_data(lenvar*(i-1)+1:lenvar*i,nidx))
!     print*, "min: ", minval(var_data(lenvar*(i-1)+1:lenvar*i,nidx))
!   end do

end subroutine read_nga_mpi

end module read_box_nga

