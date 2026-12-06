// Recall@K de HNSW (USearch) sobre SIFT (siftsmall o sift 1M)
//
// Compilar (desde la carpeta del proyecto):
//   g++ -std=c++17 -O2 -pthread -Ithird_party/usearch/include main.cpp -o main
//
// Ejecutar:
//   .\main.exe
//   .\main.exe ruta\base.fvecs ruta\query.fvecs ruta\groundtruth.ivecs

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

#include <usearch/index_dense.hpp>

using namespace unum::usearch;

// Lee un .fvecs (T = float) o un .ivecs (T = int32_t).
// Formato: por cada vector -> [int32 dim][dim valores de tipo T].
// Devuelve todo en un solo vector plano; n = cantidad de vectores, dim = dimensión.
template <typename T>
std::vector<T> leer_vecs(const std::string& ruta, std::size_t& n, std::size_t& dim) {
    std::ifstream f(ruta, std::ios::binary);
    if (!f) throw std::runtime_error("No pude abrir: " + ruta);

    std::vector<T> datos;
    n = 0;
    dim = 0;
    std::int32_t d = 0;

    while (f.read(reinterpret_cast<char*>(&d), sizeof(d))) {
        if (d <= 0) throw std::runtime_error("Dimensión inválida en " + ruta);
        if (n == 0)
            dim = static_cast<std::size_t>(d);
        else if (static_cast<std::size_t>(d) != dim)
            throw std::runtime_error("Dimensiones distintas dentro de " + ruta);

        std::size_t viejo = datos.size();
        datos.resize(viejo + dim);
        if (!f.read(reinterpret_cast<char*>(datos.data() + viejo), dim * sizeof(T)))
            throw std::runtime_error("Archivo truncado: " + ruta);
        ++n;
    }
    return datos;
}

int main(int argc, char** argv) {
    std::string ruta_base = "siftsmall/siftsmall_base.fvecs";
    std::string ruta_query = "siftsmall/siftsmall_query.fvecs";
    std::string ruta_gt = "siftsmall/siftsmall_groundtruth.ivecs";
    if (argc == 4) {
        ruta_base = argv[1];
        ruta_query = argv[2];
        ruta_gt = argv[3];
    }
    const std::size_t K = 10;

    try {
        // 1) Leer datos
        std::size_t n_base, dim_base, n_query, dim_query, n_gt, k_gt;
        auto base = leer_vecs<float>(ruta_base, n_base, dim_base);
        auto query = leer_vecs<float>(ruta_query, n_query, dim_query);
        auto gt = leer_vecs<std::int32_t>(ruta_gt, n_gt, k_gt);

        std::cout << "Base:        " << n_base << " vectores, dim " << dim_base << "\n";
        std::cout << "Consultas:   " << n_query << ", dim " << dim_query << "\n";
        std::cout << "Groundtruth: " << n_gt << " filas, " << k_gt << " vecinos por consulta\n";

        if (dim_base != dim_query) throw std::runtime_error("base y query tienen distinta dimensión");
        if (n_gt != n_query) throw std::runtime_error("groundtruth y query no coinciden en cantidad");
        if (k_gt < K) throw std::runtime_error("el groundtruth trae menos de K vecinos");

        // 2) Crear el índice HNSW (SIFT usa distancia euclidiana)
        metric_punned_t metrica(dim_base, metric_kind_t::l2sq_k, scalar_kind_t::f32_k);
        index_dense_t index = index_dense_t::make(metrica);
        // Usamos varios hilos para construir (con 1M de vectores un solo hilo tarda mucho)
        const std::size_t hilos = std::max<std::size_t>(1, std::thread::hardware_concurrency());
        index.reserve(index_limits_t(n_base, hilos));

        // 3) Agregar la base: la clave es la posición del vector (0, 1, 2...)
        std::cout << "Construyendo con " << hilos << " hilos...\n";
        auto t0 = std::chrono::steady_clock::now();
        std::atomic<std::size_t> siguiente{0};
        std::atomic<bool> fallo{false};
        std::vector<std::thread> pool;
        for (std::size_t h = 0; h < hilos; ++h) {
            pool.emplace_back([&]() {
                while (!fallo) {
                    std::size_t i = siguiente.fetch_add(1);
                    if (i >= n_base) break;
                    auto r = index.add(static_cast<default_key_t>(i), base.data() + i * dim_base);
                    if (!r) { fallo = true; break; }
                    if (i % 100000 == 0) std::cout << "  " << i << " / " << n_base << std::endl;
                }
            });
        }
        for (auto& t : pool) t.join();
        if (fallo) throw std::runtime_error("add falló en algún hilo");
        auto t1 = std::chrono::steady_clock::now();
        std::cout << "Índice construido: " << index.size() << " vectores en "
                  << std::chrono::duration<double>(t1 - t0).count() << " s\n\n";

        // 4) Buscar y calcular recall@K, probando varios valores de expansion_search (ef)
        std::cout << "ef_search\trecall@" << K << "\tus/consulta\n";
        for (std::size_t ef : {10, 20, 40, 80, 160}) {
            index.change_expansion_search(ef);

            std::size_t aciertos = 0;
            std::vector<default_key_t> claves(K);
            std::vector<float> distancias(K);

            auto ta = std::chrono::steady_clock::now();
            for (std::size_t q = 0; q < n_query; ++q) {
                auto res = index.search(query.data() + q * dim_query, K);
                if (!res) throw std::runtime_error(std::string("search falló: ") + res.error.release());
                std::size_t encontrados = res.dump_to(claves.data(), distancias.data());

                // Primeros K vecinos reales de esta consulta
                std::unordered_set<std::int32_t> reales(gt.begin() + q * k_gt,
                                                        gt.begin() + q * k_gt + K);
                for (std::size_t j = 0; j < encontrados; ++j)
                    if (reales.count(static_cast<std::int32_t>(claves[j]))) ++aciertos;
            }
            auto tb = std::chrono::steady_clock::now();

            double recall = static_cast<double>(aciertos) / (static_cast<double>(n_query) * K);
            double us = std::chrono::duration<double, std::micro>(tb - ta).count() / n_query;
            std::cout << ef << "\t\t" << recall << "\t\t" << us << "\n";
        }
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}