module read_box_ensight_gold
  use parallel
  use precision
  use fileio
  use parser
  use data_in
  use hdf5

  implicit none
  !integer :: nx_min, nx_max, ny_min, ny_max, nz_min, nz_max
  character(len=str_medium)                     :: geo_file_name = "arts.geometry" 

contains

subroutine box_ensight(foname_loc)
  implicit none

  integer                                       :: error, funit
  integer                                       :: i, nn, nlem
  integer                                       :: dummy_int
  integer, dimension(:,:), allocatable          :: elem
  real*4, dimension(:), allocatable             :: X1, Y1, Z1
  real*4, dimension(:), allocatable             :: dummy_1dReal
  character(len=str_medium_2)                       :: foname_loc
  character(len=str_medium_2)                       :: filename_loc
  character(len=80)                             :: dummy_char
  

  !!***** Create Geometry file name
  filename_loc = trim(foname_loc)//trim(geo_file_name)
  print*, trim(filename_loc)

  !!***** Open an existing geometry file.
  CALL  BINARY_FILE_OPEN(funit,trim(filename_loc),"r",error)
  !===================================================================== 
  !!***** Section: Read Coordinates, x, y, z
  CALL BINARY_FILE_READ(funit, dummy_char, 80, kind(dummy_char), error)         ! C Binary data
  if (dummy_char(1:8) .NE. 'C Binary') ERROR STOP "This code only works for C Binary data"
  CALL BINARY_FILE_READ(funit, dummy_char, 80, kind(dummy_char), error)         ! description line 1
  CALL BINARY_FILE_READ(funit, dummy_char, 80, kind(dummy_char), error)         ! description line 2
  CALL BINARY_FILE_READ(funit, dummy_char, 80, kind(dummy_char), error)         ! node id 
  CALL BINARY_FILE_READ(funit, dummy_char, 80, kind(dummy_char), error)         ! element id
  lenvar = 0
  Do
     CALL BINARY_FILE_READ(funit, dummy_char, 80, kind(dummy_char), error)      ! extents or parts
     if (dummy_char(1:7) .EQ. 'extents') then                                   ! Check for extents
        allocate (dummy_1dReal(6))
        CALL BINARY_FILE_READ(funit, dummy_1dReal, 6, kind(dummy_1dReal), error)! Read extents
        CALL BINARY_FILE_READ(funit, dummy_char, 80, kind(dummy_char), error)   ! Read part   
     end if
     if (dummy_char(1:4) .EQ. 'part') then
        CALL BINARY_FILE_READ(funit, dummy_int, 1, kind(dummy_int), error)      ! part number
        print*, "part number: ", dummy_int
        CALL BINARY_FILE_READ(funit, dummy_char, 80, kind(dummy_char), error)   ! part description 
        CALL BINARY_FILE_READ(funit, dummy_char, 80, kind(dummy_char), error)   ! coordinates
        CALL BINARY_FILE_READ(funit, nn, 1, kind(nn), error)                    ! # of nodes
        print*, "number of nodes: ", nn
        nx1 = nn
        ny1 = nn
        nz1 = nn
        if( .NOT. ALLOCATED(X1)) allocate (X1(nn),Y1(nn),Z1(nn))
        CALL BINARY_FILE_READ(funit, X1, nn, kind(X1), error)                   ! x-coordinates
        CALL BINARY_FILE_READ(funit, Y1, nn, kind(Y1), error)                   ! y-coordinates
        CALL BINARY_FILE_READ(funit, Z1, nn, kind(Z1), error)                   ! z-coordinates
        CALL BINARY_FILE_READ(funit, dummy_char, 80, kind(dummy_char), error)   ! element type
        SELECT CASE (trim(dummy_char))
           CASE ("tetra")
              nlem = 4;
           CASE ("tria3")
              nlem = 3;
           CASE ("penta")
              nlem = 6;
           CASE ("quad4")
              nlem = 4;
           CASE ("hexa8")
              nlem = 8;
           CASE DEFAULT
              ERROR STOP "Unknown element type"
        END SELECT
        CALL BINARY_FILE_READ(funit, ne, 1, kind(ne), error)                      !# of elements
        print*, "number of element: ", ne
        print*, "nlem: ", nlem
   
        if( .NOT. ALLOCATED(elem)) allocate (elem(ne,nlem))
        DO i = 1, ne
           CALL BINARY_FILE_READ(funit, elem(i,1:nlem), nlem, kind(elem), error)  ! # of elements
        END DO
     else 
        EXIT
     end if
     lenvar=lenvar + ne                    ! lenvar : total number of points for variable per element
  END DO
  CALL BINARY_FILE_CLOSE(funit, error) 

  if (.not.subdomain) then
     nx_min = 1
     nx_max = nx1
     ny_min = 1
     ny_max = ny1
     nz_min = 1
     nz_max = nz1
  end if

  nx2 = nx_max - nx_min + 1
  ny2 = ny_max - ny_min + 1
  nz2 = nz_max - nz_min + 1
  
  print*, ""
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

  !print*, xcoord(1:30)
  !print*, ""
  !print*, ycoord(1:30)
  !print*, ""
  !print*, zcoord(1:30)
  !print*, ""

  !
  !print*, xcoord(nx1-30:nx1)
  !print*, ""
  !print*, ycoord(ny1-30:ny1)
  !print*, ""
  !print*, zcoord(nz1-30:nz1)
  !print*, ""
  !print*, "elemnt:"
  !do i = 1,30
  !print*, elem(i,:)
  !print*, ""
  !end do
  !do  i=1,30
  !print*, elem(ne-30+i,:)
  !print*, ""
  !end do
  !print*, ""

  print*, "length of variable: ", lenvar
  deallocate (X1, Y1, Z1, elem)

end subroutine box_ensight

!===================================================================== 

subroutine read_ensight(filename_loc,nidx)
  implicit none

  integer                                       :: funit, error
  integer                                       :: i, j, l, m, n, nidx
  integer                                       :: dummy_int
  real*4, dimension(:), allocatable             :: dummy_1dReal
  character(len=str_long)                       :: filename_loc
  character(len=80)                             :: dummy_char

  
  !!***** Open an existing data file.
  CALL  BINARY_FILE_OPEN(funit,trim(filename_loc),"r",error)
  !print*, "error: ", error
  !===================================================================== 
  CALL BINARY_FILE_READ(funit, dummy_char, 80, kind(dummy_char), error)                 ! description line 1
!  if( .NOT. ALLOCATED(var_data))  allocate(var_data(lenvar*nvar,2))
  Do i = 1, nvar
     Do
        if( .NOT. ALLOCATED(dummy_1dReal)) allocate(dummy_1dReal(ne))
        CALL BINARY_FILE_READ(funit, dummy_char, 80, kind(dummy_char), error)           ! parts
        if (dummy_char(1:4) .EQ. 'part') then
           CALL BINARY_FILE_READ(funit, dummy_int, 1, kind(dummy_int), error)           ! part number
           CALL BINARY_FILE_READ(funit, dummy_char, 80, kind(dummy_char), error)        ! element type
           CALL BINARY_FILE_READ(funit, dummy_1dReal, ne, kind(dummy_1dReal), error)    ! read data per element
        else
           EXIT
        END IF
!        var_data((i-1)*lenvar+1:lenvar*i,nidx) = REAL(dummy_1dReal,WP)
!        var_data((i-1)*lenvar+1:lenvar*i,nidx) = var_data((i-1)*lenvar+1:lenvar*i,nidx)
     END DO
  END DO
  CALL BINARY_FILE_CLOSE(funit, error)  
  
!  print*, var_data(598500:598530,nidx)
!  print*, " "
!  print*, var_data(10713100:10713130,nidx)
!  print*, " "
  deallocate(dummy_1dReal)

end subroutine read_ensight



end module read_box_ensight_gold

