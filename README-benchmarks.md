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

## SIFT completo de 1M (dataset local)

Los archivos completos se guardan localmente en `Vamana/sift/`: `sift_base.fvecs`, `sift_query.fvecs` y `sift_groundtruth.ivecs`. La base de 516 MB no se sube a GitHub; copia los tres archivos por USB a esa carpeta en cada PC.

Desde la raíz del repo, compila y ejecuta el comparador con un millón de vectores y 100 consultas:

```bash
g++ -std=c++17 -O2 -pthread -Ithird_party/usearch/include Vamana/compare_sift.cpp -o vamana_bench
./vamana_bench 1000000 100 10 both Vamana/sift/sift_base.fvecs Vamana/sift/sift_query.fvecs Vamana/sift/sift_groundtruth.ivecs
```

El ground truth oficial evita calcular vecinos exactos contra el millón completo. Cambia `both` por `hnsw` o `vamana` para ejecutar un solo motor. La prueba de 1M requiere bastante memoria y tiempo de CPU.
En Windows con MinGW, usa este comando desde PowerShell para el dataset completo:

```powershell
g++ -std=c++17 -O2 -pthread -Ithird_party/usearch/include Vamana/compare_sift.cpp -o vamana_bench.exe
.\vamana_bench.exe 1000000 100 10 both Vamana/sift/sift_base.fvecs Vamana/sift/sift_query.fvecs Vamana/sift/sift_groundtruth.ivecs
```
