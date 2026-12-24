# Define the compiler and the required flags
CC = gcc
CFLAGS = -ansi -Wall -Wextra -Werror -pedantic-errors

# Default target executable
symnmf: symnmf.o
	$(CC) $(CFLAGS) -o symnmf symnmf.o -lm

# Rule to compile the C file into an object file
symnmf.o: symnmf.c symnmf.h
	$(CC) $(CFLAGS) -c symnmf.c

# Remove the executable and the object files
.PHONY: clean
clean:
	rm -f symnmf *.o
