CFLAGS = -Drestrict=__restrict__ -O3 -DGRAPH_GENERATOR_MPI -DREUSE_CSR_FOR_VALIDATION -I../aml -DPROCS_PER_NODE_NOT_POWER_OF_TWO
LDFLAGS = -lpthread
MPICC = mpicc

all: graph500_reference_bfs_sssp graph500_reference_bfs graph500_nvshmem_custom_bfs graph500_nvshmem_custom_bfs_sssp

GENERATOR_SOURCES = ../generator/graph_generator.c ../generator/make_graph.c ../generator/splittable_mrg.c ../generator/utils.c
SOURCES = main.c utils.c validate.c ../aml/aml.c
HEADERS = common.h csr_reference.h bitmap_reference.h

graph500_reference_bfs_sssp: bfs_reference.c $(SOURCES) $(HEADERS) $(GENERATOR_SOURCES) csr_reference.c sssp_reference.c
	$(MPICC) $(CFLAGS) -DSSSP $(LDFLAGS) -o graph500_reference_bfs_sssp bfs_reference.c sssp_reference.c csr_reference.c $(SOURCES) $(GENERATOR_SOURCES) -lm

graph500_reference_bfs: bfs_reference.c $(SOURCES) $(HEADERS) $(GENERATOR_SOURCES) csr_reference.c
	$(MPICC) $(CFLAGS) $(LDFLAGS) -o graph500_reference_bfs bfs_reference.c csr_reference.c $(SOURCES) $(GENERATOR_SOURCES) -lm

graph500_custom_bfs: bfs_custom.c $(SOURCES) $(HEADERS) $(GENERATOR_SOURCES) csr_reference.c
	$(MPICC) $(CFLAGS) $(LDFLAGS) -o graph500_custom_bfs bfs_custom.c csr_reference.c $(SOURCES) $(GENERATOR_SOURCES) -lm

graph500_custom_bfs_sssp: bfs_custom.c sssp_custom.c $(SOURCES) $(HEADERS) $(GENERATOR_SOURCES) csr_reference.c
	$(MPICC) $(CFLAGS) $(LDFLAGS) -o graph500_custom_bfs_sssp bfs_custom.c sssp_custom.c csr_reference.c $(SOURCES) $(GENERATOR_SOURCES) -lm

CUDA_HOME    ?= /usr/local/cuda
NVSHMEM_HOME ?= /opt/nvshmem
MPI_HOME ?=  /usr/lib/x86_64-linux-gnu/openmpi
NVCC    = $(CUDA_HOME)/bin/nvcc
NVSHMEM_GENERATOR_SOURCES = ../generator/graph_generator.cu ../generator/make_graph.c ../generator/splittable_mrg.c ../generator/utils.c
graph500_nvshmem_custom_bfs: bfs_nvshmem_custom.cu $(SOURCES) $(HEADERS) $(NVSHMEM_GENERATOR_SOURCES) csr_reference.c
	$(NVCC) $(CFLAGS) -rdc=true \
	-I$(NVSHMEM_HOME)/include -I$(MPI_HOME)/include \
	-o graph500_nvshmem_custom_bfs \
	bfs_nvshmem_custom.cu csr_reference.c $(SOURCES) $(NVSHMEM_GENERATOR_SOURCES) \
	$(LDFLAGS) -L$(NVSHMEM_HOME)/lib -L$(MPI_HOME)/lib -lnvshmem_host -lnvshmem_device -lmpi -lm

graph500_nvshmem_custom_bfs_sssp: bfs_nvshmem_custom.cu sssp_nvshmem_custom.cu $(SOURCES) $(HEADERS) $(NVSHMEM_GENERATOR_SOURCES) csr_reference.c
	$(NVCC) $(CFLAGS) -DSSSP -rdc=true \
	-I$(NVSHMEM_HOME)/include -I$(MPI_HOME)/include \
	-o graph500_nvshmem_custom_bfs_sssp \
	bfs_nvshmem_custom.cu sssp_nvshmem_custom.cu csr_reference.c $(SOURCES) $(NVSHMEM_GENERATOR_SOURCES) \
	$(LDFLAGS) -L$(NVSHMEM_HOME)/lib -L$(MPI_HOME)/lib -lnvshmem_host -lnvshmem_device -lmpi -lm

clean:
	-rm -f graph500_*
