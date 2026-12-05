# Parallel K-Shortest Paths with MPI and OpenMP

A parallel C program that finds the **K shortest paths** between nodes in a weighted graph. It uses **MPI** to distribute work across processes and **OpenMP** for multi-threading inside each process.

Built for the Parallel and Distributed Computing (PDC) course at FAST-NUCES Islamabad, Spring 2024.

## Features

- Reads a weighted, directed graph from a CSV edge list
- Finds the K shortest paths between 10 randomly selected node pairs
- **Hybrid parallelism:** MPI (distributed memory) combined with OpenMP (shared memory)
- Configurable number of processes, source nodes (`NUM_RANDOM_NODES`) and paths (`K`)

## Tech stack

C · MPI · OpenMP

## Requirements

- A C compiler with OpenMP support (e.g. GCC)
- An MPI implementation, e.g. [Open MPI](https://www.open-mpi.org/) or [MPICH](https://www.mpich.org/)

On Ubuntu:
```bash
sudo apt install build-essential openmpi-bin libopenmpi-dev
```

## Build

```bash
mpicc -fopenmp -o k_shortest_paths k_shortest_paths.c
```

## Run

```bash
mpiexec -n <num_processes> ./k_shortest_paths <graph_file>.csv
```

Example with 4 MPI processes:
```bash
mpiexec -n 4 ./k_shortest_paths graph.csv
```

## Input format

Each line of the input file is one directed edge: `source, destination, weight`

```
node1,node2,1
node2,node1,3
node3,node1,4
node4,node5,6
```

## Configuration

Edit these constants in `k_shortest_paths.c` before compiling:

| Constant | Meaning |
|---|---|
| `NUM_RANDOM_NODES` | Number of randomly selected nodes to compute paths for |
| `K` | Number of shortest paths to find per node pair |

## Team

- Alishba Nadeem
- [Teammate name]
