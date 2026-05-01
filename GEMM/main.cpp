#include <mpi.h>
#include <hip/hip_runtime.h>
#include <stdio.h>
#include <stdlib.h>


#define DATA_TYPE float
#define BLOCK_SIZE 16


__global__ void gemm_kernel(int ni, int nj, int nk, DATA_TYPE alpha, DATA_TYPE beta, DATA_TYPE *a, DATA_TYPE *b, DATA_TYPE *c)
{
	int j = blockIdx.x * blockDim.x + threadIdx.x;
	int i = blockIdx.y * blockDim.y + threadIdx.y;

	if ((i < ni) && (j < nj))
	{	
		c[i * nj + j] *= beta;
		int k;
		for(k=0; k < nk; k++)
		{
			c[i * nj + j] += alpha * a[i * nk + k] * b[k * nj +j];
		}
	}
}


int main(int argc, char** argv)
{
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int num_devices;
    hipGetDeviceCount(&num_devices);
    hipSetDevice(rank % num_devices);

    int M = atoi(argv[1]);
    int N = atoi(argv[2]);
    int K = atoi(argv[3]);

    int rows_per_proc = (M + size - 1) / size; // ceil
    int start_row = rank * rows_per_proc;
    int end_row = (start_row + rows_per_proc) > M ? M : (start_row + rows_per_proc);
    int local_M = end_row - start_row;

    DATA_TYPE *A_local = (DATA_TYPE*)malloc(sizeof(DATA_TYPE) * local_M * K);
    DATA_TYPE *C_local = (DATA_TYPE*)malloc(sizeof(DATA_TYPE) * local_M * N);
    DATA_TYPE *B = (DATA_TYPE*)malloc(sizeof(DATA_TYPE) * K * N);

    for(int i=0;i<local_M*K;i++) A_local[i]=1.0;
    for(int i=0;i<K*N;i++) B[i]=1.0;
    for(int i=0;i<local_M*N;i++) C_local[i]=0.0;

    DATA_TYPE *dA, *dB, *dC;
    hipMalloc(&dA, sizeof(DATA_TYPE)*local_M*K);
    hipMalloc(&dB, sizeof(DATA_TYPE)*K*N);
    hipMalloc(&dC, sizeof(DATA_TYPE)*local_M*N);

    hipMemcpy(dA, A_local, sizeof(DATA_TYPE)*local_M*K, hipMemcpyHostToDevice);
    hipMemcpy(dB, B, sizeof(DATA_TYPE)*K*N, hipMemcpyHostToDevice);
    hipMemcpy(dC, C_local, sizeof(DATA_TYPE)*local_M*N, hipMemcpyHostToDevice);

    dim3 block(BLOCK_SIZE, BLOCK_SIZE);
    dim3 grid((N + BLOCK_SIZE - 1)/BLOCK_SIZE, (local_M + BLOCK_SIZE - 1)/BLOCK_SIZE);

    gemm_kernel<<<grid, block>>>(local_M, N, K, 1.0f, 0.0f, dA, dB, dC);
    hipDeviceSynchronize();

    hipMemcpy(C_local, dC, sizeof(DATA_TYPE)*local_M*N, hipMemcpyDeviceToHost);

    free(A_local);
    free(B);
    free(C_local);
    hipFree(dA);
    hipFree(dB);
    hipFree(dC);

    MPI_Finalize();
    return 0;
}
