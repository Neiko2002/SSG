#include "util.h"

#include <malloc.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <random>

namespace efanna2e {

void GenRandom(std::mt19937& rng, unsigned* addr, unsigned size, unsigned N) {
    for (unsigned i = 0; i < size; ++i) {
        addr[i] = rng() % (N - size);
    }
    std::sort(addr, addr + size);
    for (unsigned i = 1; i < size; ++i) {
        if (addr[i] <= addr[i - 1]) {
            addr[i] = addr[i - 1] + 1;
        }
    }
    unsigned off = rng() % N;
    for (unsigned i = 0; i < size; ++i) {
        addr[i] = (addr[i] + off) % N;
    }
}

float* load_data(const char* filename, unsigned& num, unsigned& dim) {
    std::ifstream in(filename, std::ios::binary);
    if (!in.is_open()) {
        std::cerr << "Open file error" << std::endl;
        exit(-1);
    }

    in.read((char*)&dim, 4);

    in.seekg(0, std::ios::end);
    std::ios::pos_type ss = in.tellg();
    size_t fsize = (size_t)ss;
    num = (unsigned)(fsize / (dim + 1) / 4);

    float* data = new float[(size_t)num * (size_t)dim];

    in.seekg(0, std::ios::beg);
    for (size_t i = 0; i < num; i++) {
        in.seekg(4, std::ios::cur);
        in.read((char*)(data + i * dim), dim * sizeof(float));
    }
    in.close();

    return data;
}

float* data_align(float* data_ori, unsigned point_num, unsigned& dim) {
#ifdef __AVX__
    #define DATA_ALIGN_FACTOR 8
#else
    #ifdef __SSE2__
        #define DATA_ALIGN_FACTOR 4
    #else
        #define DATA_ALIGN_FACTOR 1
    #endif
#endif

    unsigned new_dim = (dim + DATA_ALIGN_FACTOR - 1) / DATA_ALIGN_FACTOR * DATA_ALIGN_FACTOR;

    // Aligned struct to force the allocator to provide correctly aligned memory.
    // 32-byte alignment for AVX (8 * 4), 16-byte for SSE (4 * 4).
    struct alignas(DATA_ALIGN_FACTOR * sizeof(float)) AlignedBlock {
        char padding;
    };

    // Use size_t to prevent overflow for large datasets (e.g. Deep1B).
    size_t total_bytes = (size_t)point_num * (size_t)new_dim * sizeof(float);
    size_t num_blocks = (total_bytes + sizeof(AlignedBlock) - 1) / sizeof(AlignedBlock);

    float* data_new = (float*)new AlignedBlock[num_blocks];

    for (size_t i = 0; i < (size_t)point_num; i++) {
        memcpy(data_new + i * new_dim, data_ori + i * dim, dim * sizeof(float));
        memset(data_new + i * new_dim + dim, 0, (new_dim - dim) * sizeof(float));
    }

    dim = new_dim;
    delete[] data_ori;
    return data_new;
}

}  // namespace efanna2e
