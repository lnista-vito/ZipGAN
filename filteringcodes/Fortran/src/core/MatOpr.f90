module MatOpr
  use parallel
  use precision
  implicit none

  interface MatMatMulti
    module procedure MatMatMulti_RR
    module procedure MatMatMulti_RC
    module procedure MatMatMulti_CR
    module procedure MatMatMulti_CC
  end interface

  interface MatVec
    module procedure MatVec_RR
    module procedure MatVec_RC
    module procedure MatVec_CR
    module procedure MatVec_CC
  end interface


contains

  subroutine Inner_Prod(X,Y,Hval)
    real(WP), dimension(:), intent(in)          :: X
    real(WP), dimension(:), intent(in)          :: Y
    real(WP), intent(out)                       :: Hval
    integer :: i, n

    n = size(X)
    Hval = 0.0
    do i = 1, n
       Hval = Hval + X(i)*Y(i)
    end do

  end subroutine Inner_Prod

  subroutine MatMatMulti_RR(A,B,C)
    real(WP), dimension(:,:), intent(in)        :: A
    real(WP), dimension(:,:), intent(in)        :: B
    real(WP), dimension(:,:), intent(out)       :: C
    integer :: i, j, k, n, m, p

      m = size(A,1)
      p = size(A,2)
      n = size(B,2)

      do j = 1, n
         do i = 1, m
            C(i,j) = 0.0D0
            do k = 1, p
               C(i,j) = C(i,j) + A(i,k)*B(k,j)
            end do
         end do
      end do
  end subroutine MatMatMulti_RR

  subroutine MatMatMulti_RC(A,B,C)
    real(WP), dimension(:,:), intent(in)        :: A
    complex(WP), dimension(:,:), intent(in)     :: B
    complex(WP), dimension(:,:), intent(out)    :: C
    integer :: i, j, k, n, m, p

      m = size(A,1)
      p = size(A,2)
      n = size(B,2)

      do j = 1, n
         do i = 1, m
            C(i,j) = 0.0D0
            do k = 1, p
               C(i,j) = C(i,j) + A(i,k)*B(k,j)
            end do
         end do
      end do
  end subroutine MatMatMulti_RC

  subroutine MatMatMulti_CR(A,B,C)
    complex(WP), dimension(:,:), intent(in)     :: A
    real(WP), dimension(:,:), intent(in)        :: B
    complex(WP), dimension(:,:), intent(out)    :: C
    integer :: i, j, k, n, m, p

      m = size(A,1)
      p = size(A,2)
      n = size(B,2)

      do j = 1, n
         do i = 1, m
            C(i,j) = 0.0D0
            do k = 1, p
               C(i,j) = C(i,j) + A(i,k)*B(k,j)
            end do
         end do
      end do
  end subroutine MatMatMulti_CR

  subroutine MatMatMulti_CC(A,B,C)
    complex(WP), dimension(:,:), intent(in)     :: A
    complex(WP), dimension(:,:), intent(in)     :: B
    complex(WP), dimension(:,:), intent(out)    :: C
    integer :: i, j, k, n, m, p

      m = size(A,1)
      p = size(A,2)
      n = size(B,2)

      do j = 1, n
         do i = 1, m
            C(i,j) = 0.0D0
            do k = 1, p
               C(i,j) = C(i,j) + A(i,k)*B(k,j)
            end do
         end do
      end do
  end subroutine MatMatMulti_CC

  subroutine MatVec_RR(A,X,Y)
      real(WP), dimension(:,:), intent(in)      :: A
      real(WP), dimension(:), intent(in)        :: X
      real(WP), dimension(:), intent(out)       :: Y
      integer :: i, j, m, n
      
      m = size(A,1)
      n = size(A,2)
      do i = 1, m
         Y(i) = 0.0D0
         do j = 1, n
            Y(i) = Y(i) + A(i,j)*X(j)
         end do
      end do
  end subroutine Matvec_RR

  subroutine MatVec_RC(A,X,Y)
      real(WP), dimension(:,:), intent(in)      :: A
      complex(WP), dimension(:), intent(in)     :: X
      complex(WP), dimension(:), intent(out)    :: Y
      integer :: i, j, m, n

      m = size(A,1)
      n = size(A,2)
      do i = 1, m
         Y(i) = 0.0D0
         do j = 1, n
            Y(i) = Y(i) + A(i,j)*X(j)
         end do
      end do
  end subroutine Matvec_RC

  subroutine MatVec_CR(A,X,Y)
      complex(WP), dimension(:,:), intent(in)   :: A
      real(WP), dimension(:), intent(in)        :: X
      complex(WP), dimension(:), intent(out)    :: Y
      integer :: i, j, m, n

      m = size(A,1)
      n = size(A,2)
      do i = 1, m
         Y(i) = 0.0D0
         do j = 1, n
            Y(i) = Y(i) + A(i,j)*X(j)
         end do
      end do
  end subroutine Matvec_CR

  subroutine MatVec_CC(A,X,Y)
      complex(WP), dimension(:,:), intent(in)   :: A
      complex(WP), dimension(:), intent(in)     :: X
      complex(WP), dimension(:), intent(out)    :: Y
      integer :: i, j, m, n

      m = size(A,1)
      n = size(A,2)
      do i = 1, m
         Y(i) = 0.0D0
         do j = 1, n
            Y(i) = Y(i) + A(i,j)*X(j)
         end do
      end do
  end subroutine Matvec_CC

  subroutine TransReal(A,B)

     integer :: i, j, n, m
     real(WP), dimension(:,:), intent(in)       :: A
     real(WP), dimension(:,:), intent(out)      :: B
     
     m = size(A,1)
     n = size(A,2)
     do i = 1, m
        do j = 1, n
           B(j,i) = A(i,j)
        end do
     end do
  end subroutine TransReal
end module MatOpr





















