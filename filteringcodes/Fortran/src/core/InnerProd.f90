subroutine Inner_Prod(Y,X,Hval)
  use parallel
  use precision
  use fileio
  use parser
  use data_in
  implicit none
  integer :: i, j
  real(WP) :: X(nvar*lenvar), Y(nvar*lenvar), Hval
  

  Hval=0.0
  do i= 1, lenvar*nvar
        Hval=Hval+X(i)*Y(i)
  end do



End subroutine Inner_Prod







