# Compilar y ejecutar los benchmarks

Requisitos: `g++` con soporte para C++17 y pthreads.

Desde la raíz de este repositorio:

```bash
g++ -std=c++17 -O2 -pthread -Ithird_party/usearch/include main.cpp -o usearch_bench
./usearch_bench

g++ -std=c++17 -O2 -pthread -Ithird_party/usearch/include Vamana/compare_sift.cpp -o vamana_bench
./vamana_bench 1500 100 10 both
```

En Windows con MinGW, ejecuta los archivos `.exe` generados. Los programas usan el dataset `siftsmall/` incluido en el repositorio. `Vamana/compare_sift.cpp` compara HNSW y Vamana; acepta puntos, consultas, k y motor (`both`, `hnsw` o `vamana`) como argumentos.
