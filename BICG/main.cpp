#include <mpi.h>
#include <hip/hip_runtime.h>
#include <stdio.h>
#include <stdlib.h>


#define DATA_TYPE float
#define BLOCK_SIZE 256


__global__ void bicg_kernel(int nx, int ny, DATA_TYPE *A, DATA_TYPE *p, DATA_TYPE *q)
{
	int i = blockIdx.x * blockDim.x + threadIdx.x;
	
	if (i < nx)
	{
		q[i] = 0.0f;

		int j;
		for(j=0; j < ny; j++)
		{
			q[i] += A[i * ny + j] * p[j];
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

    int nx = atoi(argv[1]);
    int ny = atoi(argv[2]);

    int rows_per_proc = (nx + size - 1) / size; // ceil
    int start_row = rank * rows_per_proc;
    int end_row = (start_row + rows_per_proc) > nx ? nx : (start_row + rows_per_proc);
    int local_nx = end_row - start_row;

    DATA_TYPE *A_local = (DATA_TYPE*)malloc(sizeof(DATA_TYPE) * local_nx * ny);
    DATA_TYPE *q_local = (DATA_TYPE*)malloc(sizeof(DATA_TYPE) * local_nx);
    DATA_TYPE *p = (DATA_TYPE*)malloc(sizeof(DATA_TYPE) * ny);

    for(int i=0;i<local_nx * ny;i++) A_local[i]=1.0;
    for(int i=0;i<local_nx;i++) q_local[i]=0.0;
    for(int i=0;i<ny;i++) p[i]=1.0;

    DATA_TYPE *dA, *dq, *dp;
    hipMalloc(&dA, sizeof(DATA_TYPE)*local_nx * ny);
    hipMalloc(&dq, sizeof(DATA_TYPE)*local_nx);
    hipMalloc(&dp, sizeof(DATA_TYPE)*ny);

    hipMemcpy(dA, A_local, sizeof(DATA_TYPE)*local_nx * ny, hipMemcpyHostToDevice);
    hipMemcpy(dq, q_local, sizeof(DATA_TYPE)*local_nx, hipMemcpyHostToDevice);
    hipMemcpy(dp, p, sizeof(DATA_TYPE)*ny, hipMemcpyHostToDevice);

    dim3 block(BLOCK_SIZE, 1);
    dim3 grid((local_nx + BLOCK_SIZE - 1)/BLOCK_SIZE, 1);

    for (int i = 0; i < 10; i++)
        bicg_kernel<<<grid, block>>>(local_nx, ny, dA, dp, dq);
    hipDeviceSynchronize();

    hipMemcpy(q_local, dq, sizeof(DATA_TYPE)*local_nx, hipMemcpyDeviceToHost);

    free(A_local);
    free(p);
    free(q_local);

    hipFree(dA); hipFree(dp); hipFree(dq);

    MPI_Finalize();
    return 0;
}
