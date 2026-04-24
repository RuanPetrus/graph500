//Stub for custom BFS implementations

#include "common.h"
#include "aml.h"
#ifdef __cplusplus
extern "C" {
#endif
#include "csr_reference.h"
#ifdef __cplusplus
}
#endif
#include "bitmap_reference.h"
#include <stdint.h>
#include <inttypes.h>
#include <stdlib.h>
#include <stddef.h>
#include <string.h>
#include <limits.h>
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <cuda_runtime.h>
#include <nvshmem.h>
#include <nvshmemx.h>

//VISITED bitmap parameters
unsigned long *visited;
int64_t visited_size;

int64_t *pred_glob;
extern int64_t *column;
unsigned int *rowstarts;
oned_csr_graph g;

static unsigned int *nvshmem_rowstarts;
static char *nvshmem_column;
static size_t max_nvshmem_rowstarts_count;
static size_t max_nvshmem_column_bytes;
static int nvshmem_ready;

#define CHECK_CUDA(call) do { \
	cudaError_t err_ = (call); \
	if (err_ != cudaSuccess) { \
		fprintf(stderr, "Rank %d: %s:%d: %s failed: %s\n", rank, __FILE__, __LINE__, #call, cudaGetErrorString(err_)); \
		MPI_Abort(MPI_COMM_WORLD, 1); \
	} \
} while (0)

#define NVSHMEM_MALLOC_OR_ABORT(ptr, bytes) do { \
	(ptr) = (decltype(ptr))nvshmem_malloc(bytes); \
	if ((bytes) != 0 && (ptr) == NULL) { \
		fprintf(stderr, "Rank %d: %s:%d: nvshmem_malloc failed for %s (%zu bytes)\n", rank, __FILE__, __LINE__, #ptr, (size_t)(bytes)); \
		MPI_Abort(MPI_COMM_WORLD, 1); \
	} \
} while (0)

static void init_cuda_device(void) {
	int device_count = 0;
	CHECK_CUDA(cudaGetDeviceCount(&device_count));
	if (device_count <= 0) {
		fprintf(stderr, "Rank %d: no CUDA devices available\n", rank);
		MPI_Abort(MPI_COMM_WORLD, 1);
	}

	CHECK_CUDA(cudaSetDevice(rank % device_count));
}

static void init_nvshmem(void) {
	if (nvshmem_ready) return;

	init_cuda_device();

	nvshmemx_init_attr_t attr;
	memset(&attr, 0, sizeof(attr));
	MPI_Comm mpi_comm = MPI_COMM_WORLD;
	attr.mpi_comm = &mpi_comm;
	nvshmemx_init_attr(NVSHMEMX_INIT_WITH_MPI_COMM, &attr);
	nvshmem_ready = 1;
}

//user should provide this function which would be called once to do kernel 1: graph convert
void make_graph_data_structure(const tuple_graph* const tg) {
	//graph conversion, can be changed by user by replacing oned_csr.{c,h} with new graph format 
	convert_graph_to_oned_csr(tg, &g);

	column=g.column;
	rowstarts=g.rowstarts;
	visited_size = (g.nlocalverts + ulong_bits - 1) / ulong_bits;
	visited = (unsigned long*) xmalloc(visited_size*sizeof(unsigned long));

	init_nvshmem();

	size_t local_rowstarts_count = g.nlocalverts + 1;
	size_t local_column_bytes = BYTES_PER_VERTEX * g.nlocaledges;
	MPI_Allreduce(&local_rowstarts_count, &max_nvshmem_rowstarts_count, 1, MPI_UNSIGNED_LONG, MPI_MAX, MPI_COMM_WORLD);
	MPI_Allreduce(&local_column_bytes, &max_nvshmem_column_bytes, 1, MPI_UNSIGNED_LONG, MPI_MAX, MPI_COMM_WORLD);

	NVSHMEM_MALLOC_OR_ABORT(nvshmem_rowstarts, max_nvshmem_rowstarts_count * sizeof(unsigned int));
	NVSHMEM_MALLOC_OR_ABORT(nvshmem_column, max_nvshmem_column_bytes);

	CHECK_CUDA(cudaMemset(nvshmem_rowstarts, 0, max_nvshmem_rowstarts_count * sizeof(unsigned int)));
	CHECK_CUDA(cudaMemset(nvshmem_column, 0, max_nvshmem_column_bytes));
	CHECK_CUDA(cudaMemcpy(nvshmem_rowstarts, g.rowstarts, local_rowstarts_count * sizeof(unsigned int), cudaMemcpyHostToDevice));
	CHECK_CUDA(cudaMemcpy(nvshmem_column, g.column, local_column_bytes, cudaMemcpyHostToDevice));
	CHECK_CUDA(cudaDeviceSynchronize());
	nvshmem_barrier_all();
}

//user should provide this function which would be called several times to do kernel 2: breadth first search
//pred[] should be root for root, -1 for unrechable vertices
//prior to calling run_bfs pred is set to -1 by calling clean_pred
void run_bfs(int64_t root, int64_t* pred) {
	pred_glob=pred;
	//user code to do bfs
}

//we need edge count to calculate teps. Validation will check if this count is correct
//user should change this function if another format (not standart CRS) used
void get_edge_count_for_teps(int64_t* edge_visit_count) {
	long i,j;
	long edge_count=0;
	for(i=0;i<g.nlocalverts;i++)
		if(pred_glob[i]!=-1) {
			for(j=g.rowstarts[i];j<g.rowstarts[i+1];j++)
				if(COLUMN(j)<=VERTEX_TO_GLOBAL(my_pe(),i))
					edge_count++;
		}
	aml_long_allsum(&edge_count);
	*edge_visit_count=edge_count;
}

//user provided function to initialize predecessor array to whatevere value user needs
void clean_pred(int64_t* pred) {
	int i;
	for(i=0;i<g.nlocalverts;i++) pred[i]=-1;
}

//user provided function to be called once graph is no longer needed
void free_graph_data_structure(void) {
	if (nvshmem_ready) {
		nvshmem_barrier_all();
		if (nvshmem_column != NULL) {
			nvshmem_free(nvshmem_column);
			nvshmem_column = NULL;
		}
		if (nvshmem_rowstarts != NULL) {
			nvshmem_free(nvshmem_rowstarts);
			nvshmem_rowstarts = NULL;
		}
		nvshmem_finalize();
		nvshmem_ready = 0;
	}
	free_oned_csr_graph(&g);
	free(visited);
}

//user should change is function if distribution(and counts) of vertices is changed
size_t get_nlocalverts_for_pred(void) {
	return g.nlocalverts;
}
