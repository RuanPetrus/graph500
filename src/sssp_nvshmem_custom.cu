// NVSHMEM delta-stepping SSSP implementation

#include "aml.h"
#include "common.h"
#ifdef __cplusplus
extern "C" {
#endif
#include "csr_reference.h"
#ifdef __cplusplus
}
#endif
#include "bitmap_reference.h"
#include <cuda_runtime.h>
#include <nvshmem.h>
#include <nvshmemx.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

extern oned_csr_graph g;
extern int64_t* column,*pred_glob,visited_size;
extern unsigned long * visited;
extern unsigned int *nvshmem_rowstarts;
extern char *nvshmem_column;
extern int64_t *nvshmem_pred;
extern float *nvshmem_weights;
extern unsigned int *nvshmem_dist_bits;
extern int *nvshmem_sssp_frontier[2];
extern int *nvshmem_sssp_frontier_count[2];
extern int *nvshmem_sssp_visited;
extern int *nvshmem_sssp_pred_lock;

#ifdef SSSP

#define CHECK_CUDA(call) do { \
	cudaError_t err_ = (call); \
	if (err_ != cudaSuccess) { \
		fprintf(stderr, "Rank %d: %s:%d: %s failed: %s\n", rank, __FILE__, __LINE__, #call, cudaGetErrorString(err_)); \
		MPI_Abort(MPI_COMM_WORLD, 1); \
	} \
} while (0)

#define CHECK_NVSHMEM_LAUNCH(call) do { \
	int err_ = (call); \
	if (err_ != 0) { \
		fprintf(stderr, "Rank %d: %s:%d: %s failed with error %d\n", rank, __FILE__, __LINE__, #call, err_); \
		MPI_Abort(MPI_COMM_WORLD, 1); \
	} \
} while (0)

static const unsigned int SSSP_INF_BITS = 0x7f800000U;

__device__ static int vertex_owner_device(int64_t v, int npes, int lg_npes) {
#ifdef SIZE_MUST_BE_A_POWER_OF_TWO
	return (int)(v & ((1 << lg_npes) - 1));
#else
	return (int)(v % npes);
#endif
}

__device__ static int vertex_local_device(int64_t v, int npes, int lg_npes) {
#ifdef SIZE_MUST_BE_A_POWER_OF_TWO
	return (int)(v >> lg_npes);
#else
	return (int)(v / npes);
#endif
}

__device__ static int64_t vertex_to_global_device(int pe, int local, int npes, int lg_npes) {
#ifdef SIZE_MUST_BE_A_POWER_OF_TWO
	return ((int64_t)local << lg_npes) + pe;
#else
	return ((int64_t)local * npes) + pe;
#endif
}

__device__ static int64_t get_column_device(const char *column_data, size_t edge_idx) {
	uint64_t value = 0;
	const unsigned char *src = (const unsigned char*)column_data + BYTES_PER_VERTEX * edge_idx;
	for (int i = 0; i < BYTES_PER_VERTEX; ++i) value |= ((uint64_t)src[i]) << (8 * i);
	return (int64_t)value;
}

__device__ static void sssp_relax(unsigned int *dist_bits, int64_t *pred,
		int *next_frontier, int *next_frontier_count, int *visited_flags,
		int *pred_lock,
		int64_t dst_global, float candidate_dist, int src_local,
		float bucket_max, int light_phase, int npes, int lg_npes) {
	int my_pe = nvshmem_my_pe();
	int dst_pe = vertex_owner_device(dst_global, npes, lg_npes);
	int dst_local = vertex_local_device(dst_global, npes, lg_npes);
	int64_t src_global = vertex_to_global_device(my_pe, src_local, npes, lg_npes);
	unsigned int candidate_bits = __float_as_uint(candidate_dist);
	unsigned int old_bits = nvshmem_uint_g(&dist_bits[dst_local], dst_pe);

	while (candidate_bits < old_bits) {
		unsigned int prev = nvshmem_uint_atomic_compare_swap(&dist_bits[dst_local], old_bits, candidate_bits, dst_pe);
		if (prev == old_bits) {
			while (nvshmem_int_atomic_compare_swap(&pred_lock[dst_local], 0, 1, dst_pe) != 0) {}
			if (nvshmem_uint_g(&dist_bits[dst_local], dst_pe) == candidate_bits) {
				nvshmem_int64_p(&pred[dst_local], src_global, dst_pe);
			}
			nvshmem_int_p(&pred_lock[dst_local], 0, dst_pe);
			if (light_phase && candidate_dist < bucket_max) {
				int was_seen = nvshmem_int_atomic_compare_swap(&visited_flags[dst_local], 0, 1, dst_pe);
				if (was_seen == 0) {
					int pos = nvshmem_int_atomic_fetch_add(next_frontier_count, 1, dst_pe);
					nvshmem_int_p(&next_frontier[pos], dst_local, dst_pe);
				}
			}
			break;
		}
		old_bits = prev;
	}
}

__global__ static void sssp_clean_dist_kernel(unsigned int *dist_bits, size_t nlocalverts) {
	int tid = blockIdx.x * blockDim.x + threadIdx.x;
	int stride = blockDim.x * gridDim.x;
	for (size_t i = tid; i < nlocalverts; i += stride) dist_bits[i] = SSSP_INF_BITS;
}

__global__ static void sssp_root_init_kernel(int64_t root, unsigned int *dist_bits, int64_t *pred,
		int *frontier, int *frontier_count, int *next_frontier_count, int npes, int lg_npes) {
	if (blockIdx.x != 0 || threadIdx.x != 0) return;
	*frontier_count = 0;
	*next_frontier_count = 0;
	int my_pe = nvshmem_my_pe();
	if (vertex_owner_device(root, npes, lg_npes) == my_pe) {
		int root_local = vertex_local_device(root, npes, lg_npes);
		dist_bits[root_local] = __float_as_uint(0.0f);
		pred[root_local] = root;
		frontier[0] = root_local;
		*frontier_count = 1;
	}
}

__global__ static void sssp_clear_light_kernel(int *visited_flags, int *next_frontier_count, size_t nlocalverts) {
	int tid = blockIdx.x * blockDim.x + threadIdx.x;
	int stride = blockDim.x * gridDim.x;
	if (tid == 0) *next_frontier_count = 0;
	for (size_t i = tid; i < nlocalverts; i += stride) visited_flags[i] = 0;
}

__global__ static void sssp_light_relax_kernel(const unsigned int *rowstarts, const char *column_data,
		const float *weights, unsigned int *dist_bits, int64_t *pred,
		const int *frontier, int *next_frontier, const int *frontier_count,
		int *next_frontier_count, int *visited_flags, int *pred_lock, float delta, float bucket_max,
		int npes, int lg_npes) {
	int tid = blockIdx.x * blockDim.x + threadIdx.x;
	int stride = blockDim.x * gridDim.x;
	int count = *frontier_count;
	for (int idx = tid; idx < count; idx += stride) {
		int src_local = frontier[idx];
		float src_dist = __uint_as_float(dist_bits[src_local]);
		for (unsigned int edge = rowstarts[src_local]; edge < rowstarts[src_local + 1]; ++edge) {
			float edge_weight = weights[edge];
			if (edge_weight < delta) {
				sssp_relax(dist_bits, pred, next_frontier, next_frontier_count, visited_flags,
					pred_lock,
					get_column_device(column_data, edge), src_dist + edge_weight, src_local,
					bucket_max, 1, npes, lg_npes);
			}
		}
	}
	nvshmem_quiet();
}

__global__ static void sssp_heavy_relax_kernel(const unsigned int *rowstarts, const char *column_data,
		const float *weights, unsigned int *dist_bits, int64_t *pred,
		int *pred_lock, float delta, float bucket_min, float bucket_max, size_t nlocalverts, int npes, int lg_npes) {
	int tid = blockIdx.x * blockDim.x + threadIdx.x;
	int stride = blockDim.x * gridDim.x;
	for (size_t src_local = tid; src_local < nlocalverts; src_local += stride) {
		float src_dist = __uint_as_float(dist_bits[src_local]);
		if (src_dist >= bucket_min && src_dist < bucket_max) {
			for (unsigned int edge = rowstarts[src_local]; edge < rowstarts[src_local + 1]; ++edge) {
				float edge_weight = weights[edge];
				if (edge_weight >= delta) {
					sssp_relax(dist_bits, pred, NULL, NULL, NULL, pred_lock, get_column_device(column_data, edge),
						src_dist + edge_weight, (int)src_local, bucket_max, 0, npes, lg_npes);
				}
			}
		}
	}
	nvshmem_quiet();
}

__global__ static void sssp_bucket_scan_kernel(const unsigned int *dist_bits, int *frontier,
		int *frontier_count, unsigned long long *pending_count, float bucket_min,
		float bucket_max, size_t nlocalverts) {
	int tid = blockIdx.x * blockDim.x + threadIdx.x;
	int stride = blockDim.x * gridDim.x;
	for (size_t i = tid; i < nlocalverts; i += stride) {
		if (dist_bits[i] == SSSP_INF_BITS) continue;
		float d = __uint_as_float(dist_bits[i]);
		if (d >= bucket_min) {
			atomicAdd(pending_count, 1ULL);
			if (d < bucket_max) {
				int pos = atomicAdd(frontier_count, 1);
				frontier[pos] = (int)i;
			}
		}
	}
}

__global__ static void sssp_export_dist_kernel(const unsigned int *dist_bits, float *dist, size_t nlocalverts) {
	int tid = blockIdx.x * blockDim.x + threadIdx.x;
	int stride = blockDim.x * gridDim.x;
	for (size_t i = tid; i < nlocalverts; i += stride) {
		unsigned int bits = dist_bits[i];
		dist[i] = (bits == SSSP_INF_BITS) ? -1.0f : __uint_as_float(bits);
	}
}

static unsigned long long *get_pending_counter(void) {
	static unsigned long long *counter = NULL;
	if (counter == NULL) CHECK_CUDA(cudaMalloc(&counter, sizeof(unsigned long long)));
	return counter;
}

void run_sssp(int64_t root,int64_t* pred,float *dist) {
	pred_glob=pred;
	float delta = 0.1f;
	float bucket_min = 0.0f;
	float bucket_max = delta;
	int current = 0;
	int next = 1;
	int npes = size;
	int lg_npes = 0;
#ifdef SIZE_MUST_BE_A_POWER_OF_TWO
	lg_npes = lgsize;
#endif
	dim3 block(256);
	dim3 grid(128);
	unsigned long long *pending_counter = get_pending_counter();

	void *init_args[] = {&root, &nvshmem_dist_bits, &nvshmem_pred,
		&nvshmem_sssp_frontier[current], &nvshmem_sssp_frontier_count[current],
		&nvshmem_sssp_frontier_count[next], &npes, &lg_npes};
	CHECK_NVSHMEM_LAUNCH(nvshmemx_collective_launch((const void*)sssp_root_init_kernel,
		dim3(1), dim3(1), init_args, 0, 0));
	CHECK_CUDA(cudaDeviceSynchronize());
	nvshmem_barrier_all();

	int local_count = 0;
	int64_t local_count_64 = 0;
	int64_t global_count = 1;
	while (global_count != 0) {
		CHECK_CUDA(cudaMemcpy(&local_count, nvshmem_sssp_frontier_count[current], sizeof(int), cudaMemcpyDeviceToHost));
		local_count_64 = local_count;
		MPI_Allreduce(&local_count_64, &global_count, 1, MPI_INT64_T, MPI_SUM, MPI_COMM_WORLD);

		while (global_count != 0) {
			void *clear_args[] = {&nvshmem_sssp_visited, &nvshmem_sssp_frontier_count[next], &g.nlocalverts};
			CHECK_NVSHMEM_LAUNCH(nvshmemx_collective_launch((const void*)sssp_clear_light_kernel,
				grid, block, clear_args, 0, 0));
			CHECK_CUDA(cudaDeviceSynchronize());
			nvshmem_barrier_all();

			void *light_args[] = {&nvshmem_rowstarts, &nvshmem_column, &nvshmem_weights,
				&nvshmem_dist_bits, &nvshmem_pred, &nvshmem_sssp_frontier[current],
				&nvshmem_sssp_frontier[next], &nvshmem_sssp_frontier_count[current],
				&nvshmem_sssp_frontier_count[next], &nvshmem_sssp_visited, &nvshmem_sssp_pred_lock, &delta,
				&bucket_max, &npes, &lg_npes};
			CHECK_NVSHMEM_LAUNCH(nvshmemx_collective_launch((const void*)sssp_light_relax_kernel,
				grid, block, light_args, 0, 0));
			CHECK_CUDA(cudaDeviceSynchronize());
			nvshmem_barrier_all();

			int tmp = current;
			current = next;
			next = tmp;
			CHECK_CUDA(cudaMemcpy(&local_count, nvshmem_sssp_frontier_count[current], sizeof(int), cudaMemcpyDeviceToHost));
			local_count_64 = local_count;
			MPI_Allreduce(&local_count_64, &global_count, 1, MPI_INT64_T, MPI_SUM, MPI_COMM_WORLD);
		}

		void *heavy_args[] = {&nvshmem_rowstarts, &nvshmem_column, &nvshmem_weights,
			&nvshmem_dist_bits, &nvshmem_pred, &nvshmem_sssp_pred_lock, &delta, &bucket_min, &bucket_max,
			&g.nlocalverts, &npes, &lg_npes};
		CHECK_NVSHMEM_LAUNCH(nvshmemx_collective_launch((const void*)sssp_heavy_relax_kernel,
			grid, block, heavy_args, 0, 0));
		CHECK_CUDA(cudaDeviceSynchronize());
		nvshmem_barrier_all();

		bucket_min = bucket_max;
		bucket_max += delta;
		CHECK_CUDA(cudaMemset(nvshmem_sssp_frontier_count[current], 0, sizeof(int)));
		CHECK_CUDA(cudaMemset(pending_counter, 0, sizeof(unsigned long long)));
		CHECK_CUDA(cudaDeviceSynchronize());
		void *scan_args[] = {&nvshmem_dist_bits, &nvshmem_sssp_frontier[current],
			&nvshmem_sssp_frontier_count[current], &pending_counter, &bucket_min,
			&bucket_max, &g.nlocalverts};
		CHECK_NVSHMEM_LAUNCH(nvshmemx_collective_launch((const void*)sssp_bucket_scan_kernel,
			grid, block, scan_args, 0, 0));
		CHECK_CUDA(cudaDeviceSynchronize());
		nvshmem_barrier_all();

		unsigned long long local_pending = 0;
		CHECK_CUDA(cudaMemcpy(&local_pending, pending_counter, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
		local_count_64 = (int64_t)local_pending;
		MPI_Allreduce(&local_count_64, &global_count, 1, MPI_INT64_T, MPI_SUM, MPI_COMM_WORLD);
	}

	float *device_export = NULL;
	CHECK_CUDA(cudaMalloc(&device_export, g.nlocalverts * sizeof(float)));
	void *export_args[] = {&nvshmem_dist_bits, &device_export, &g.nlocalverts};
	CHECK_NVSHMEM_LAUNCH(nvshmemx_collective_launch((const void*)sssp_export_dist_kernel,
		grid, block, export_args, 0, 0));
	CHECK_CUDA(cudaDeviceSynchronize());
	CHECK_CUDA(cudaMemcpy(dist, device_export, g.nlocalverts * sizeof(float), cudaMemcpyDeviceToHost));
	CHECK_CUDA(cudaMemcpy(pred, nvshmem_pred, g.nlocalverts * sizeof(int64_t), cudaMemcpyDeviceToHost));
	CHECK_CUDA(cudaFree(device_export));
}

void clean_shortest(float* dist) {
	int i;
	for(i=0;i<g.nlocalverts;i++) dist[i]=-1.0;
	if (nvshmem_dist_bits != NULL) {
		CHECK_CUDA(cudaMemset(nvshmem_sssp_pred_lock, 0, g.nlocalverts * sizeof(int)));
		void *args[] = {&nvshmem_dist_bits, &g.nlocalverts};
		CHECK_NVSHMEM_LAUNCH(nvshmemx_collective_launch((const void*)sssp_clean_dist_kernel,
			dim3(128), dim3(256), args, 0, 0));
		CHECK_CUDA(cudaDeviceSynchronize());
		nvshmem_barrier_all();
	}
}
#endif
