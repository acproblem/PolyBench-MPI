#include <mpi.h>
#include <hip/hip_runtime.h>
#include <stdio.h>
#include <stdlib.h>


#define DATA_TYPE float
#define BLOCK_SIZE 16


__global__ void convolution2D_kernel(int ni, int nj, DATA_TYPE *A, DATA_TYPE *B)
{
	int j = blockIdx.x * blockDim.x + threadIdx.x;
	int i = blockIdx.y * blockDim.y + threadIdx.y;

	DATA_TYPE c11, c12, c13, c21, c22, c23, c31, c32, c33;

	c11 = +0.2;  c21 = +0.5;  c31 = -0.8;
	c12 = -0.3;  c22 = +0.6;  c32 = -0.9;
	c13 = +0.4;  c23 = +0.7;  c33 = +0.10;

	if ((i < ni-1) && (j < nj-1) && (i > 0) && (j > 0))
	{
		B[i * nj + j] =  c11 * A[(i - 1) * nj + (j - 1)]  + c21 * A[(i - 1) * nj + (j + 0)] + c31 * A[(i - 1) * nj + (j + 1)] 
			+ c12 * A[(i + 0) * nj + (j - 1)]  + c22 * A[(i + 0) * nj + (j + 0)] +  c32 * A[(i + 0) * nj + (j + 1)]
			+ c13 * A[(i + 1) * nj + (j - 1)]  + c23 * A[(i + 1) * nj + (j + 0)] +  c33 * A[(i + 1) * nj + (j + 1)];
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

    int ni = atoi(argv[1]);
    int nj = atoi(argv[2]);

    int rows_per_proc = (ni - 2 + size - 1) / size; // ceil
    int start_row = rank * rows_per_proc;
    int end_row = (start_row + rows_per_proc) > ni - 2 ? ni - 2 : (start_row + rows_per_proc);
    int local_ni = end_row - start_row + 2;

    DATA_TYPE *A_local = (DATA_TYPE*)malloc(sizeof(DATA_TYPE) * local_ni * nj);
    DATA_TYPE *B_local = (DATA_TYPE*)malloc(sizeof(DATA_TYPE) * local_ni * nj);

    for(int i=0;i<local_ni * nj;i++) A_local[i]=1.0;
    for(int i=0;i<local_ni * nj;i++) B_local[i]=0.0;

    DATA_TYPE *dA, *dB;
    hipMalloc(&dA, sizeof(DATA_TYPE)*local_ni * nj);
    hipMalloc(&dB, sizeof(DATA_TYPE)*local_ni * nj);

    hipMemcpy(dA, A_local, sizeof(DATA_TYPE)*local_ni * nj, hipMemcpyHostToDevice);

    dim3 block(BLOCK_SIZE, BLOCK_SIZE);
    dim3 grid((nj + BLOCK_SIZE - 1)/BLOCK_SIZE, (local_ni + BLOCK_SIZE - 1)/BLOCK_SIZE);

    for (int i = 0; i < 50; i++)
        convolution2D_kernel<<<grid, block>>>(local_ni, nj, dA, dB);
    hipDeviceSynchronize();

    hipMemcpy(B_local, dB, sizeof(DATA_TYPE)*local_ni * nj, hipMemcpyDeviceToHost);


    free(A_local);
    free(B_local);

    hipFree(dA); hipFree(dB);

    MPI_Finalize();
    return 0;
}
