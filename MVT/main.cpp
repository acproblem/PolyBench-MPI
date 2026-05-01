#include <mpi.h>
#include <hip/hip_runtime.h>
#include <stdio.h>
#include <stdlib.h>


#define DATA_TYPE float


__global__ void mvt_kernel1(int m, int n, DATA_TYPE *a, DATA_TYPE *x1, DATA_TYPE *y_1)
{
	int i = blockIdx.x * blockDim.x + threadIdx.x;

	if (i < m)
	{
		int j;
		for(j=0; j < n; j++)
		{
			x1[i] += a[i * n + j] * y_1[j];
		}
	}
}


__global__ void mvt_kernel2(int m, int n, DATA_TYPE *a, DATA_TYPE *x2, DATA_TYPE *y_2)
{
	int i = blockIdx.x * blockDim.x + threadIdx.x;

	if (i < n)
	{
		int j;
		for(j=0; j < m; j++)
		{
			x2[i] += a[j * n + i] * y_2[j];	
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

    int rows_per_proc = (M + size - 1) / size; // ceil
    int start_row = rank * rows_per_proc;
    int end_row = (start_row + rows_per_proc) > M ? M : (start_row + rows_per_proc);
    int local_M = end_row - start_row;

    DATA_TYPE *A_local = (DATA_TYPE*)malloc(sizeof(DATA_TYPE) * local_M * N);
    DATA_TYPE *x1_local = (DATA_TYPE*)malloc(sizeof(DATA_TYPE) * local_M);
    DATA_TYPE *y1_local = (DATA_TYPE*)malloc(sizeof(DATA_TYPE) * local_M);
    DATA_TYPE *x2 = (DATA_TYPE*)malloc(sizeof(DATA_TYPE) * N);
    DATA_TYPE *y2 = (DATA_TYPE*)malloc(sizeof(DATA_TYPE) * N);

    for(int i=0;i<local_M * N;i++) A_local[i]=1.0;
    for(int i=0;i<local_M;i++) x1_local[i]=1.0;
    for(int i=0;i<local_M;i++) y1_local[i]=1.0;
    for(int i=0;i<N;i++) x2[i]=1.0;
    for(int i=0;i<N;i++) y2[i]=1.0;

    DATA_TYPE *dA, *dx1, *dy1, *dx2, *dy2;
    hipMalloc(&dA, sizeof(DATA_TYPE)*local_M*N);
    hipMalloc(&dx1, sizeof(DATA_TYPE)*local_M);
    hipMalloc(&dy1, sizeof(DATA_TYPE)*local_M);
    hipMalloc(&dx2, sizeof(DATA_TYPE)*N);
    hipMalloc(&dy2, sizeof(DATA_TYPE)*N);

    hipMemcpy(dA, A_local, sizeof(DATA_TYPE)*local_M*N, hipMemcpyHostToDevice);
    hipMemcpy(dx1, x1_local, sizeof(DATA_TYPE)*local_M, hipMemcpyHostToDevice);
    hipMemcpy(dy1, y1_local, sizeof(DATA_TYPE)*local_M, hipMemcpyHostToDevice);
    hipMemcpy(dx2, x2, sizeof(DATA_TYPE)*N, hipMemcpyHostToDevice);
    hipMemcpy(dy2, y2, sizeof(DATA_TYPE)*N, hipMemcpyHostToDevice);

    for (int i = 0; i < 20; i++) {
        dim3 block1(64, 1);
        dim3 grid1((M + 64 - 1)/64, 16);
        mvt_kernel1<<<grid1, block1>>>(local_M, N, dA, dx1, dy1);
        dim3 block2(64, 1);
        dim3 grid2((N + 64 - 1)/64, 1);
        mvt_kernel2<<<grid2, block2>>>(local_M, N, dA, dx2, dy2);
    }
    hipDeviceSynchronize();

    hipMemcpy(x1_local, dx1, sizeof(DATA_TYPE)*local_M, hipMemcpyDeviceToHost);
    hipMemcpy(x2, dx2, sizeof(DATA_TYPE)*N, hipMemcpyDeviceToHost);

    free(A_local);
    free(x1_local);
    free(y1_local);
    free(x2);
    free(y2);
    hipFree(dA);
    hipFree(dx1);
    hipFree(dx2);
    hipFree(dy1);
    hipFree(dy2);

    MPI_Finalize();
    return 0;
}
