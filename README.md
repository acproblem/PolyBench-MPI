# PolyBench-MPI

PolyBench-MPI extends the [PolyBench](https://web.cse.ohio-state.edu/~pouchet.2/software/polybench/) benchmark suite to multi-accelerator execution using MPI+HIP. Each MPI rank is assigned to one accelerator, and the input data is partitioned across ranks via MPI. This suite is designed for performance modeling and extrapolation research on heterogeneous parallel systems.

## Benchmarks

| Benchmark | Description |
|-----------|-------------|
| GEMM | General Matrix Multiply |
| 2DCONV | 2D Convolution |
| JACOBI2D | 2D Jacobi Stencil |
| BICG | Biconjugate Gradient |
| GEMVER | Vector Multiplication and Matrix Addition |
| GRAMSCHM | Gram-Schmidt Decomposition |
| MVT | Matrix Vector Product and Transpose |

## Compilation

```bash
hipcc main.cpp -o main -lmpi
```

## Usage

Each benchmark is run with `mpirun`, where `<num_processes>` corresponds to the number of accelerators:

- **GEMM**

  ```bash
  mpirun -n <num_processes> ./main <M> <N> <K>
  # Example: mpirun -n 4 ./main 1024 1024 1024
  ```

- **2DCONV**

  ```bash
  mpirun -n <num_processes> ./main <ni> <nj>
  # Example: mpirun -n 4 ./main 1024 1024
  ```

- **JACOBI2D**

  ```bash
  mpirun -n <num_processes> ./main <m> <n>
  # Example: mpirun -n 4 ./main 1024 1024
  ```

- **BICG**

  ```bash
  mpirun -n <num_processes> ./main <nx> <ny>
  # Example: mpirun -n 4 ./main 1024 1024
  ```

- **GEMVER**

  ```bash
  mpirun -n <num_processes> ./main <M> <N>
  # Example: mpirun -n 4 ./main 1024 1024
  ```

- **GRAMSCHM**

  ```bash
  mpirun -n <num_processes> ./main <M> <N>
  # Example: mpirun -n 4 ./main 1024 1024
  ```

- **MVT**

  ```bash
  mpirun -n <num_processes> ./main <M> <N>
  # Example: mpirun -n 4 ./main 1024 1024
  ```
