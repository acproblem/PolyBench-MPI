#include <mpi.h>
#include <hip/hip_runtime.h>
#include <stdio.h>
#include <stdlib.h>


#define DATA_TYPE float


__global__ void gramschmidt_kernel1(int m, int n, DATA_TYPE *a, DATA_TYPE *r, DATA_TYPE *q, int *pk)
{
	int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int k = pk[0];

	if(tid==0)
	{
		DATA_TYPE nrm = 0.0;
		int i;
		for (i = 0; i < m; i++)
		{
			nrm += a[i * n + k] * a[i * n + k];
		}
      		r[k * n + k] = sqrt(nrm);
	}
}


__global__ void gramschmidt_kernel2(int m, int n, DATA_TYPE *a, DATA_TYPE *r, DATA_TYPE *q, int *pk)
{
	int i = blockIdx.x * blockDim.x + threadIdx.x;
    int k = pk[0];
	
	if (i < m)
	{	
		q[i * n + k] = a[i * n + k] / r[k * n + k];
	}
}


__global__ void gramschmidt_kernel3(int m, int n, DATA_TYPE *a, DATA_TYPE *r, DATA_TYPE *q, int *pk)
{
	int j = blockIdx.x * blockDim.x + threadIdx.x;
    int k = pk[0];

	if (j < n)
	{
		r[k*n + j] = 0.0;

		int i;
		for (i = 0; i < m; i++)
		{
			r[k*n + j] += q[i*n + k] * a[i*n + j];
		}
		
		for (i = 0; i < m; i++)
		{
			a[i*n + j] -= q[i*n + k] * r[k*n + j];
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
    DATA_TYPE *Q_local = (DATA_TYPE*)malloc(sizeof(DATA_TYPE) * local_M * N);
    DATA_TYPE *R = (DATA_TYPE*)malloc(sizeof(DATA_TYPE) * N * N);

    for(int i=0;i<local_M * N;i++) A_local[i]=1.0;
    for(int i=0;i<local_M * N;i++) Q_local[i]=1.0;
    for(int i=0;i<N * N;i++) R[i]=1.0;

    DATA_TYPE *dA, *dQ, *dR;
    int *dpk;
    hipMalloc(&dA, sizeof(DATA_TYPE)*local_M*N);
    hipMalloc(&dQ, sizeof(DATA_TYPE)*local_M*N);
    hipMalloc(&dR, sizeof(DATA_TYPE)*N*N);
    hipMalloc(&dpk, sizeof(int));

    hipMemcpy(dA, A_local, sizeof(DATA_TYPE)*local_M*N, hipMemcpyHostToDevice);
    hipMemcpy(dQ, Q_local, sizeof(DATA_TYPE)*local_M*N, hipMemcpyHostToDevice);
    hipMemcpy(dR, R, sizeof(DATA_TYPE)*N*N, hipMemcpyHostToDevice);

    for (int k = 0; k < N; k++)
	{
        hipMemcpy(dpk, &k, sizeof(int), hipMemcpyHostToDevice);
		gramschmidt_kernel1<<<1,64>>>(local_M, N, dA, dR, dQ, dpk);
		gramschmidt_kernel2<<<(local_M + 64 - 1) / 64,64>>>(local_M, N, dA, dR, dQ, dpk);
		gramschmidt_kernel3<<<(N + 64 - 1) / 64,64>>>(local_M, N, dA, dR, dQ, dpk);
	}
    hipDeviceSynchronize();

    hipMemcpy(Q_local, dQ, sizeof(DATA_TYPE)*local_M*N, hipMemcpyDeviceToHost);
    hipMemcpy(R, dR, sizeof(DATA_TYPE)*N*N, hipMemcpyDeviceToHost);

    free(A_local);
    free(Q_local);
    free(R);
    hipFree(dA);
    hipFree(dQ);
    hipFree(dR);
    hipFree(dpk);

    MPI_Finalize();
    return 0;
}
