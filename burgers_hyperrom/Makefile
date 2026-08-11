FC = gfortran
FFLAGS = -O3 -fPIC -std=f2008 -Wall -Wextra -ffree-line-length-none
LIB = libburgers.so
SRC = fortran/burgers_core.f90 fortran/burgers_api.f90 fortran/periodic_burgers.f90 fortran/periodic_api.f90

all: $(LIB)

$(LIB): $(SRC)
	$(FC) $(FFLAGS) -shared -o $@ $(SRC)

clean:
	rm -f $(LIB) *.mod fortran/*.mod
