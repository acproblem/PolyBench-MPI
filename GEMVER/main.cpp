#include <mpi.h>
#include <hip/hip_runtime.h>
#include <stdio.h>
#include <stdlib.h>


#define DATA_TYPE float


__global__ void gemver_kernel1(int m, int n, DATA_TYPE alpha, DATA_TYPE beta, DATA_TYPE *a, DATA_TYPE *v1, DATA_TYPE *v2, DATA_TYPE *u1, DATA_TYPE *u2)
{
	int j = blockIdx.x * blockDim.x + threadIdx.x;
	int i = blockIdx.y * blockDim.y + threadIdx.y;

	if ((i < m) && (j < n))
	{
		a[i * n + j] += u1[i] * v1[j] + u2[i] * v2[j];
	}
}


__global__ void gemver_kernel2(int m, int n, DATA_TYPE alpha, DATA_TYPE beta, DATA_TYPE *a, DATA_TYPE *x, DATA_TYPE *y, DATA_TYPE *z)
{
	int i = blockIdx.x * blockDim.x + threadIdx.x;

	if (i < n)
	{
		int j;
		for(j = 0; j < m; j++) 
		{
			x[i] += beta * a[j * n + i] * y[j];
		}
		x[i] += z[i];
	}
}


__global__ void gemver_kernel3(int m, int n, DATA_TYPE alpha, DATA_TYPE beta, DATA_TYPE *a, DATA_TYPE *x, DATA_TYPE *w)
{
	int i = blockIdx.x * blockDim.x + threadIdx.x;
	
	if ((i >= 0) && (i < m))
	{
		int j;
		for(j = 0; j < n; j++)
		{ 
			w[i] += alpha * a[i*n + j] * x[j];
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
    DATA_TYPE *u1_local = (DATA_TYPE*)malloc(sizeof(DATA_TYPE) * local_M);
    DATA_TYPE *u2_local = (DATA_TYPE*)malloc(sizeof(DATA_TYPE) * local_M);
    DATA_TYPE *y_local = (DATA_TYPE*)malloc(sizeof(DATA_TYPE) * local_M);
    DATA_TYPE *w_local = (DATA_TYPE*)malloc(sizeof(DATA_TYPE) * local_M);
    DATA_TYPE *v1 = (DATA_TYPE*)malloc(sizeof(DATA_TYPE) * N);
    DATA_TYPE *v2 = (DATA_TYPE*)malloc(sizeof(DATA_TYPE) * N);
    DATA_TYPE *z = (DATA_TYPE*)malloc(sizeof(DATA_TYPE) * N);
    DATA_TYPE *x = (DATA_TYPE*)malloc(sizeof(DATA_TYPE) * N);

    for(int i=0;i<local_M * N;i++) A_local[i]=1.0;
    for(int i=0;i<local_M;i++) u1_local[i]=1.0;
    for(int i=0;i<local_M;i++) u2_local[i]=1.0;
    for(int i=0;i<local_M;i++) y_local[i]=1.0;
    for(int i=0;i<local_M;i++) w_local[i]=1.0;
    for(int i=0;i<N;i++) v1[i]=1.0;
    for(int i=0;i<N;i++) v2[i]=1.0;
    for(int i=0;i<N;i++) z[i]=1.0;
    for(int i=0;i<N;i++) x[i]=1.0;

    DATA_TYPE *dA, *du1, *du2, *dy, *dw, *dv1, *dv2, *dz, *dx;
    hipMalloc(&dA, sizeof(DATA_TYPE)*local_M*N);
    hipMalloc(&du1, sizeof(DATA_TYPE)*local_M);
    hipMalloc(&du2, sizeof(DATA_TYPE)*local_M);
    hipMalloc(&dy, sizeof(DATA_TYPE)*local_M);
    hipMalloc(&dw, sizeof(DATA_TYPE)*local_M);
    hipMalloc(&dv1, sizeof(DATA_TYPE)*N);
    hipMalloc(&dv2, sizeof(DATA_TYPE)*N);
    hipMalloc(&dz, sizeof(DATA_TYPE)*N);
    hipMalloc(&dx, sizeof(DATA_TYPE)*N);

    hipMemcpy(dA, A_local, sizeof(DATA_TYPE)*local_M*N, hipMemcpyHostToDevice);
    hipMemcpy(du1, u1_local, sizeof(DATA_TYPE)*local_M, hipMemcpyHostToDevice);
    hipMemcpy(du2, u2_local, sizeof(DATA_TYPE)*local_M, hipMemcpyHostToDevice);
    hipMemcpy(dy, y_local, sizeof(DATA_TYPE)*local_M, hipMemcpyHostToDevice);
    hipMemcpy(dw, w_local, sizeof(DATA_TYPE)*local_M, hipMemcpyHostToDevice);
    hipMemcpy(dv1, v1, sizeof(DATA_TYPE)*N, hipMemcpyHostToDevice);
    hipMemcpy(dv2, v2, sizeof(DATA_TYPE)*N, hipMemcpyHostToDevice);
    hipMemcpy(dz, z, sizeof(DATA_TYPE)*N, hipMemcpyHostToDevice);
    hipMemcpy(dx, x, sizeof(DATA_TYPE)*N, hipMemcpyHostToDevice);

    DATA_TYPE alpha = 1.0, beta = 1.0;

    for (int i = 0; i < 100; i++) {
        dim3 block1(16, 16);
        dim3 grid1((N + 16 - 1)/16, (local_M + 16 - 1)/16);
        gemver_kernel1<<<grid1, block1>>>(local_M, N, alpha, beta, dA, dv1, dv2, du1, du2);
        dim3 block2(64, 1);
        dim3 grid2((N + 64 - 1)/64, 1);
        gemver_kernel2<<<grid2, block2>>>(local_M, N, alpha, beta, dA, dx, dy, dz);
        dim3 block3(64, 1);
        dim3 grid3((local_M + 64 - 1)/64, 1);
        gemver_kernel3<<<grid3, block3>>>(local_M, N, alpha, beta, dA, dx, dw);
    }
    hipDeviceSynchronize();

    hipMemcpy(A_local, dA, sizeof(DATA_TYPE)*local_M*N, hipMemcpyDeviceToHost);
    hipMemcpy(x, dx, sizeof(DATA_TYPE)*N, hipMemcpyDeviceToHost);
    hipMemcpy(w_local, dw, sizeof(DATA_TYPE)*local_M, hipMemcpyDeviceToHost);

    free(A_local);
    free(u1_local);
    free(u2_local);
    free(v1);
    free(v2);
    free(x);
    free(y_local);
    free(z);
    free(w_local);
    hipFree(dA);
    hipFree(du1);
    hipFree(du2);
    hipFree(dv1);
    hipFree(dv2);
    hipFree(dx);
    hipFree(dy);
    hipFree(dz);
    hipFree(dw);

    MPI_Finalize();
    return 0;
}
