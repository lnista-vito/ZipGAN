include Makefile.in

# Files
CODE1 = LES_Filtering
# CODE2 = dmd_p2
MODULES = library dmd_data core
LIBRARIES = core library dmd_data

# Targets

default:Makefile Makefile.in
	mkdir -p $(LIBDIR)
	mkdir -p $(OBJDIR)
	mkdir -p $(MODDIR)
	@make libraries
	mkdir -p $(BINDIR)
	@make $(CODE1)
#	@make $(CODE2)
opt:
	@make "FLAGS = $(OPTFLAGS)"
debug:
	@make "FLAGS = $(DBGFLAGS)"

$(CODE1):$(MODULES:%=$(LIBDIR)/lib%.a)
	$(LD) $(FLAGS) $(OBJDIR)/main_p1.o $(LIBRARIES:%=$(LIBDIR)/lib%.a) $(LAPACK_LIB) $(BLAS_LIB) -o $(BINDIR)/$(CODE1) $(LDFLAGS)

# $(CODE2):$(MODULES:%=$(LIBDIR)/lib%.a)
#	$(LD) $(FLAGS) $(OBJDIR)/main_p2.o $(LIBRARIES:%=$(LIBDIR)/lib%.a) $(LAPACK_LIB) $(BLAS_LIB) -o $(BINDIR)/$(CODE2) $(LDFLAGS)

libraries:
	@for i in $(MODULES); do make -C $$i; done

clean:
	rm -rf $(BINDIR)
	rm -rf $(OBJDIR)
	rm -rf $(MODDIR)
	rm -rf $(LIBDIR)

install:
	$(INSTSCPT)
