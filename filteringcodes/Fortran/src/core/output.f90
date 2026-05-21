module output
  use parallel
  use precision
  use fileio
  use parser
  use data_in
  implicit none

contains

  subroutine visualize(filename_loc, data_val, varname_loc)


    integer :: i, j, funit = 99, ierr
    integer :: size_var
    character(len=str_medium_2) :: filename_loc
    character(len=str_medium)   :: varname_loc
    real(WP), dimension(:), intent(in)          :: data_val

    size_var = size(data_val)
    print*, '=================VISUALIZE==================='
    OPEN(funit, file=filename_loc, action='write')
    write(funit,'(A)') "# vtk DataFile Version 4.0"
    write(funit,'(A)') "vtk output"
    write(funit,'(A)') "ASCII"
    write(funit,'(A)') "DATASET RECTILINEAR_GRID"
    write(funit,'(A,x,I,x,I,x,I)') "DIMENSIONS", nx2, ny2, nz2

    !!***** Write coordinates in x-direction
    write(funit,'(A,x,I,3x,A)') 'X_COORDINATES', nx2, "double"
    write(funit,*) xcoord
    write(funit,'(A,x,I,3x,A)') 'Y_COORDINATES', ny2, "double"
    write(funit,*) ycoord
    write(funit,'(A,x,I,3x,A)') 'Z_COORDINATES', nz2, "double"
    write(funit,*) zcoord
  
    !!***** Number of nodes and elements
    !*    CELL_DATA: number of elements
    !*    POINT_DATA: number of nodes
    !!*****
    
    SELECT CASE (filetype_in)
       CASE("h5")
          write(funit,'(A,x,I)') "CELL_DATA", (nx2-1)*(ny2-1)*(nz2-1)
       CASE("nga")
          write(funit,'(A,x,I)') "POINT_DATA", nx2*ny2*nz2
       CASE("RenData")
          write(funit,'(A,x,I)') "POINT_DATA", nx2*ny2*nz2
    END SELECT

    !!***** Write 1 fields
    !*    Field 1: phi values
    !!*****
    write(funit, '(A)') "FIELD FieldData 1"
    write(funit,'(A,x,A,x,I,3x,A)') trim(varname_loc)," 1 ", size_var, " double"
    write(funit,*) data_val

    close(funit)
 
  end subroutine visualize


  subroutine matlab_out(filename_loc,data_val)
    integer :: i, j, funit = 99, ierr, ios
    integer :: size_var
    character(len=str_medium_2) :: filename_loc
    CHARACTER(len=str_medium) :: rowfmt
    real(WP), dimension(:), intent(in)          :: data_val


    !WRITE(rowfmt,'(A,ES,A)') '(',ny2,'(1X,ES))'
    OPEN(UNIT=funit, file=filename_loc, ACTION="write", IOSTAT=ios)
    if ( ios /= 0 ) stop "Error opening file for matlab"
    do i = 1, nx2
       do j = 1, ny2
          write(funit,'(ES,X)', advance='no') data_val((i-1)*ny2+j)
       end do
       write(funit,*) ''
    end do

    CLOSE(funit)

  end subroutine matlab_out

  subroutine WriteEnsightScalar(filename_loc,data_val,varname_loc)
     integer :: funit = 99, error
     integer :: dummy_int, size_var
     real(WP), dimension(:), intent(in)         :: data_val
     real*4, dimension(:), allocatable          :: dummy_1dReal
     character(len=str_medium_2) :: filename_loc
     character(len=str_medium)   :: varname_loc
     character(len=80)  ::  dummy_char

     print*, '=================VISUALIZE==================='
     print*, 'writing '//trim(filename_loc)
     size_var = size(data_val)
     if (.NOT. ALLOCATED(dummy_1dReal)) allocate(dummy_1dReal(size_var))

     CALL BINARY_FILE_OPEN(funit,trim(filename_loc),"w",error)
     dummy_char = trim(adjustl(varname_loc))
     print*, "dummy_char: ", dummy_char
     CALL BINARY_FILE_WRITE(funit,dummy_char, 80, kind(dummy_char),error)
     dummy_char = 'part'
     CALL BINARY_FILE_WRITE(funit,dummy_char, 80, kind(dummy_char),error)
     dummy_int = 1
     CALL BINARY_FILE_WRITE(funit,dummy_int, 1, kind(dummy_int),error)
     dummy_char = 'hexa8'
     CALL BINARY_FILE_WRITE(funit,dummy_char, 80, kind(dummy_char),error)
     dummy_1dReal = REAL(data_val,4)
     CALL BINARY_FILE_WRITE(funit,dummy_1dReal, size_var, kind(dummy_1dReal),error)
     
     call BINARY_FILE_CLOSE(funit,error)
   end subroutine WriteEnsightScalar    

end module output


















