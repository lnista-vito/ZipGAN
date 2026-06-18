include ../Makefile.in

	F90FILES = utilities.f90 ReadNGA.f90 ReadRenDat.f90 ReadEnsightGold.f90 Readh5.f90 Writeh5.f90 main_p1.f90 


LIBFILE = libcore.a

OFILES =  $(F90FILES:.f90=.o)
MODFILES = $(F90FILES:.f90=.mod)

.SUFFIXES: .o .f90

$(LIBFILE):$(OFILES) Makefile
	cd $(OBJDIR); $(AR) $(LIBDIR)/$(LIBFILE) $(OFILES); $(RL) $(LIBDIR)/$(LIBFILE)

.f90.o: 
	$(F90) $(F90FLAGS) $(FLAGS) $(INCFLAGS) $($FLAGS_MATH_INCLUDE) -c $*.f90 -static-intel -o $(OBJDIR)/$*.o $(MODFLAGS) $($FLAGS_MATH_LINKER)

clean: 
	rm -f *.o
	rm -f *.mod
