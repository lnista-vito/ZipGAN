module read_dim_RenData
  use parallel
  use precision
  use fileio
  use parser
  use data_in
  implicit none
  integer                                       :: num_row_Ren, num_col_Ren


contains

subroutine dims_RenData(filename_loc)
  integer                                       :: file_id=8
  integer                                       :: i, j, ios
  character(len=str_long)                       :: filename_loc
  character(len=str_long)                       :: line
  character(:), allocatable                     :: line1

  !!***** Open the Dat files
  !print*, trim(filename_loc)
  OPEN(UNIT=file_id,file=filename_loc, IOSTAT=ios)
  if ( ios .NE. 0 ) stop "Error opening file data.dat"

  num_row_Ren = 0
  num_col_Ren = 0
  
  !!***** Count the number of rows and columns of data
  do
     read(file_id,'(A)',IOSTAT=ios) line
     line1 = trim(line)
     if (ios .NE. 0) then
        print*, "Error reading data in line: ", num_row_Ren
        exit
     end if
     num_row_Ren = num_row_Ren + 1
     if (num_row_Ren==1) then
        do i = 1, len(line1)
           if (line1(i:i) == ' ' .AND. line1(i+1:i+1) /= ' ') num_col_Ren = num_col_Ren + 1
        end do
        if (line1(1:1) .NE. ' ')  num_col_Ren = num_col_Ren + 1
     end if 
  end do

  CLOSE(file_id)
  
  !!***** we create the general coordinates for this 2D data
  lenvar = num_row_Ren * num_col_Ren
  nx2 = num_row_Ren
  ny2 = num_col_Ren
  nz2 = 1

  print*, 'number of rows: ', num_row_Ren
  print*, 'number of columns: ', num_col_Ren
  print*, 'length of each variable: ', lenvar

  if( .NOT. ALLOCATED(xcoord)) allocate(xcoord(nx2))
  if( .NOT. ALLOCATED(ycoord)) allocate(ycoord(ny2))
  if( .NOT. ALLOCATED(zcoord)) allocate(zcoord(nz2))

  xcoord = (/(((i-1)*0.01),i=1,nx2)/)
  ycoord = (/(((i-1)*0.01),i=1,ny2)/)
  zcoord = 0.0

end subroutine dims_RenData

subroutine read_RenData(filename_loc, nidx)
  integer                                       :: file_id=8
  integer                                       :: i, ios, nidx
  character(len=str_long)                       :: filename_loc

  !!***** Open the Dat files
  !print*, trim(filename_loc)
  OPEN(UNIT=file_id,file=filename_loc, IOSTAT=ios)
  if ( ios .NE. 0 ) stop "Error opening file data.dat"

!  if( .NOT. ALLOCATED(var_data))  allocate(var_data(lenvar*nvar,2))

  rewind(file_id)

  !!***** Read data from files
  do i = 1, num_row_Ren
!     read(file_id,*,IOSTAT=ios) var_data((i-1)*num_col_Ren+1:i*num_col_Ren,nidx)
     if (ios .NE. 0) then
        print*, "Error reading data in line: ", i
        exit
     end if
  end do
  CLOSE(file_id)  
!  var_data(1:lenvar*nvar,nidx) = var_data(1:lenvar*nvar,nidx)
!  do i = 1, num_row_Ren
!     print*, i
!     print*, var_data((i-1)*num_col_Ren+1:i*num_col_Ren,nidx)
!     print*, ""
!  end do

end subroutine read_RenData

end module read_dim_RenData



















