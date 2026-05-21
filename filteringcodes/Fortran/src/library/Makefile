include ../Makefile.in

F90FILES = precision.f90 string.f90 cli_reader.f90 fileio.f90 parser.f90 parallel.f90
F77FILES = fdump.f i1mach.f j4save.f xercnt.f xerhlt.f xermsg.f xerprn.f xersve.f xgetua.f dsort.f

CFILES = fileio_c.c
LIBFILE = liblibrary.a

OFILES = $(F77FILES:.f=.o) $(F90FILES:.f90=.o) $(CFILES:.c=.o)
MODFILES = $(F90FILES:.f90=.mod)

.SUFFIXES: .o .f90 .c .f

$(LIBFILE):$(OFILES) Makefile
	cd $(OBJDIR); $(AR) $(LIBDIR)/$(LIBFILE) $(OFILES); $(RL) $(LIBDIR)/$(LIBFILE)

.f90.o: 
	$(F90) $(F90FLAGS) $(FLAGS) $(INCFLAGS) -c $*.f90 -o $(OBJDIR)/$*.o $(MODFLAGS)

.f.o: 
	$(F90) $(F90FLAGS) $(FLAGS) $(INCFLAGS) -c $*.f -o $(OBJDIR)/$*.o $(MODFLAGS)

.c.o: 
	$(CC) $(CFLAGS) $(INCFLAGS) -c $*.c -o $(OBJDIR)/$*.o

clean: 
	cd $(OBJDIR); rm -f $(OFILES)
	cd $(MODDIR); rm -f $(MODFILES)
	cd $(LIBDIR); rm -f $(LIBFILE)
