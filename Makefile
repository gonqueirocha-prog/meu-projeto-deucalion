CC = gcc
NCC = nvcc
CFLAGS = -O2 -g -I.
NCCFLAGS = -Wno-deprecated-gpu-targets -arch=sm_80 -O2 -g -std=c++11 -I.
LDFLAGS = -lm -L/usr/local/cuda/lib64 -lcudart

BIN = zpic

C_SOURCES := $(wildcard *.c)
CU_SOURCES := $(wildcard *.cu)
HEADERS := $(wildcard *.h)

C_OBJS := $(patsubst %.c, %.o, $(C_SOURCES))
CU_OBJS := $(patsubst %.cu, %.o, $(CU_SOURCES))

$(BIN) : $(C_OBJS) $(CU_OBJS)
	$(NCC) -o $(BIN) $(CU_OBJS) $(C_OBJS) $(LDFLAGS) -arch=sm_80

%.o: %.c $(HEADERS)
	$(CC) -c $< -o $@ $(CFLAGS)

%.o: %.cu $(HEADERS)
	$(NCC) -c $< -o $@ $(NCCFLAGS)

run: $(BIN)
	sbatch job.sh

clean:
	rm -f $(BIN) *.o
