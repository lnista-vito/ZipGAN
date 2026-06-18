module parallel
  use precision
  use string
  implicit none
  
  ! FORTRAN notation (1->nproc)
  integer :: nproc
  integer :: irank,iroot
  integer :: comm
  integer :: MPI_REAL_WP,MPI_REAL_SP
  include 'mpif.h'

  ! MPI Info for panfs
  character(len=str_short) :: mpiiofs
  integer :: mpi_info

contains

  ! MPI KILL
  subroutine parallel_kill(error_text)
    implicit none
    integer :: ierr
    character(len=*), intent(in), optional :: error_text
    
    ! Specify who sends the abort signal and what it means
    if (present(error_text)) then
       write(*,'(a,i3,a,/,a)') '[',irank,'] initiated general abort signal due to the following error:',trim(error_text)
    else
       write(*,'(a,i3,a)') '[',irank,'] initiated general abort signal due to an unknown error'
    end if
    
    ! Call general abort
    call MPI_ABORT(MPI_COMM_WORLD,0,ierr)
    
    return
  end subroutine parallel_kill

end module parallel


subroutine parallel_init
  use parallel
  use parser
  implicit none
  integer :: ierr
  integer :: size_real,size_dp
  
  call MPI_INIT(ierr)
  call MPI_COMM_RANK(MPI_COMM_WORLD,irank,ierr)
  call MPI_COMM_SIZE(MPI_COMM_WORLD,nproc,ierr) 
  irank = irank+1
  iroot = 1
  
  ! Set MPI working precision - WP
  call MPI_TYPE_SIZE(MPI_REAL,size_real,ierr)
  call MPI_TYPE_SIZE(MPI_DOUBLE_PRECISION,size_dp,ierr)
  if (WP .eq. size_real) then
     MPI_REAL_WP = MPI_REAL
  else if (WP .eq. size_dp) then
     MPI_REAL_WP = MPI_DOUBLE_PRECISION
  else
     call parallel_kill('Error in parallel_init: no WP equivalent in MPI')
  end if
  
  ! Set MPI single precision
  call MPI_TYPE_SIZE(MPI_REAL,size_real,ierr)
  call MPI_TYPE_SIZE(MPI_DOUBLE_PRECISION,size_dp,ierr)
  if (SP .eq. size_real) then
     MPI_REAL_SP = MPI_REAL
  else if (SP .eq. size_dp) then
     MPI_REAL_SP = MPI_DOUBLE_PRECISION
  else
     call parallel_kill('Error in parallel_init: no SP equivalent in MPI')
  end if
  
  return
end subroutine parallel_init


subroutine parallel_final
  use parallel
  implicit none
  integer :: ierr

  !Finalize MPI
  call MPI_FINALIZE(ierr)

  return
end subroutine parallel_final


subroutine parallel_get_inputname(input_name)
  use parallel
  use cli_reader
  implicit none
  character(len=str_medium), intent(inout) :: input_name
  integer :: ierr
  
  if (irank.eq.iroot) then
     if (command_argument_count().ge.1) then
        call get_command_argument(1,input_name)
        if (input_name(1:1).eq.'-' .or. len_trim(input_name).eq.0) then
           print*,'No input file name was detected, using "input".'
           input_name='input'
        end if
     else
        print*,'No input file name was detected, using "input".'
        input_name='input'
     end if
  end if
  
  call MPI_BCAST(input_name,str_medium,MPI_CHARACTER,iroot-1,MPI_COMM_WORLD,ierr)
  
  return
end subroutine parallel_get_inputname

