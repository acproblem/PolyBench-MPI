#include <mpi.h>
#include <hip/hip_runtime.h>
#include <stdio.h>
#include <stdlib.h>


#define DATA_TYPE float
#define BLOCK_SIZE 16


__global__ void runJacobiCUDA_kernel1(int m, int n, DATA_TYPE* A, DATA_TYPE* B)
{
	int i = blockIdx.y * blockDim.y + threadIdx.y;
	int j = blockIdx.x * blockDim.x + threadIdx.x;

	if ((i >= 1) && (i < (m-1)) && (j >= 1) && (j < (n-1)))
	{
		B[i*n + j] = 0.2f * (A[i*n + j] + A[i*n + (j-1)] + A[i*n + (1 + j)] + A[(1 + i)*n + j] + A[(i-1)*n + j]);	
	}
}


__global__ void runJacobiCUDA_kernel2(int m, int n, DATA_TYPE* A, DATA_TYPE* B)
{
	int i = blockIdx.y * blockDim.y + threadIdx.y;
	int j = blockIdx.x * blockDim.x + threadIdx.x;
	
	if ((i >= 1) && (i < (m-1)) && (j >= 1) && (j < (n-1)))
	{
		A[i*n + j] = B[i*n + j];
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

    int m = atoi(argv[1]);
    int n = atoi(argv[2]);

    int rows_per_proc = (m - 2 + size - 1) / size; // ceil
    int start_row = rank * rows_per_proc;
    int end_row = (start_row + rows_per_proc) > m - 2 ? m - 2 : (start_row + rows_per_proc);
    int local_m = end_row - start_row + 2;

    DATA_TYPE *A_local = (DATA_TYPE*)malloc(sizeof(DATA_TYPE) * local_m * n);
    DATA_TYPE *B_local = (DATA_TYPE*)malloc(sizeof(DATA_TYPE) * local_m * n);

    for(int i=0;i<local_m * n;i++) A_local[i]=1.0;
    for(int i=0;i<local_m * n;i++) B_local[i]=0.0;

    DATA_TYPE *dA, *dB;
    hipMalloc(&dA, sizeof(DATA_TYPE)*local_m * n);
    hipMalloc(&dB, sizeof(DATA_TYPE)*local_m * n);

    hipMemcpy(dA, A_local, sizeof(DATA_TYPE)*local_m * n, hipMemcpyHostToDevice);
    hipMemcpy(dB, B_local, sizeof(DATA_TYPE)*local_m * n, hipMemcpyHostToDevice);

    dim3 block(BLOCK_SIZE, BLOCK_SIZE);
    dim3 grid((n + BLOCK_SIZE - 1)/BLOCK_SIZE, (local_m + BLOCK_SIZE - 1)/BLOCK_SIZE);


    for (int i = 0; i < 20; i++) {
        runJacobiCUDA_kernel1 <<< grid, block >>> (local_m, n, dA, dB);
        hipDeviceSynchronize();

		runJacobiCUDA_kernel2 <<< grid, block>>> (local_m, n, dA, dB);
        hipDeviceSynchronize();
    }


    free(A_local);
    free(B_local);

    hipFree(dA); hipFree(dB);

    MPI_Finalize();
    return 0;
}
