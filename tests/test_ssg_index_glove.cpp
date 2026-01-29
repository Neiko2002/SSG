//
// Created by 付聪 on 2017/6/21.
//

#include <chrono>

#include "index_random.h"
#include "index_ssg.h"
#include "util.h"

#ifdef _OPENMP
    #include <omp.h>
#endif

static void load_data(const char* filename, float*& data, unsigned& num, unsigned& dim) {  // load data with sift10K pattern
    std::ifstream in(filename, std::ios::binary);
    if (!in.is_open()) {
        std::cout << "open file error" << std::endl;
        exit(-1);
    }
    in.read((char*)&dim, 4);
    in.seekg(0, std::ios::end);
    std::ios::pos_type ss = in.tellg();
    size_t fsize = (size_t)ss;
    num = (unsigned)(fsize / (dim + 1) / 4);
    data = new float[(size_t)num * (size_t)dim];

    in.seekg(0, std::ios::beg);
    for (size_t i = 0; i < num; i++) {
        in.seekg(4, std::ios::cur);
        in.read((char*)(data + i * dim), dim * 4);
    }
    in.close();
}

int main(int argc, char** argv) {
#if defined(__AVX__)
    std::cout << "use AVX2  ..." << std::endl;
#elif defined(__SSE2__)
    std::cout << "use SSE  ..." << std::endl;
#else
    std::cout << "use arch  ..." << std::endl;
#endif
    std::cout << "DATA_ALIGN_FACTOR " << DATA_ALIGN_FACTOR << std::endl;

#ifdef _OPENMP
    omp_set_dynamic(0);      // Explicitly disable dynamic teams
    omp_set_num_threads(1);  // Use 1 threads for all consecutive parallel regions

    std::cout << "_OPENMP " << omp_get_num_threads() << " threads" << std::endl;
#endif

    auto object_file = R"(e:/Data/Feature/GloVe/glove-100/glove-100_base.fvecs)";
    auto ssg_file = R"(e:/Data/Feature/GloVe/ssg/glove-100_L500_R50_Angle60_efaK400_L420_It12_S15_R200.ssg)";
    auto efanna_file = R"(e:/Data/Feature/GloVe/efanna/glove-100_K400_L420_It12_S15_R200.efa)";

    // https://github.com/Neiko2002/SSG
    unsigned L = 500;
    unsigned R = 50;
    unsigned A = 60;
    unsigned seed = 7;

    // load feature vectors
    std::cout << "Load Data and Align" << std::endl;
    float* data_load = NULL;
    unsigned points_num, dim;
    load_data(object_file, data_load, points_num, dim);
    data_load = efanna2e::data_align(data_load, points_num, dim);  // align the data before build
    std::cout << "Actual memory usage: " << getCurrentRSS() / 1000000 << " Mb, Max memory usage: " << getPeakRSS() / 1000000
              << " Mb after loading data and align" << std::endl;

    // create the index
    std::cout << "Create index" << std::endl;
    efanna2e::IndexSSG index(dim, points_num, efanna2e::L2, nullptr);

    srand(seed);
    efanna2e::Parameters paras;
    paras.Set<unsigned>("L", L);
    paras.Set<unsigned>("R", R);
    paras.Set<unsigned>("A", A);
    paras.Set<unsigned>("n_try", 10);
    paras.Set<std::string>("nn_graph_path", efanna_file);
    std::cout << "Actual memory usage: " << getCurrentRSS() / 1000000 << " Mb, Max memory usage: " << getPeakRSS() / 1000000
              << " Mb after creating index" << std::endl;

    std::cout << "Build index" << std::endl;
    auto s = std::chrono::high_resolution_clock::now();
    index.Build(points_num, data_load, paras);
    auto e = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> diff = e - s;
    std::cout << "indexing time: " << diff.count() << "\n";
    std::cout << "Actual memory usage: " << getCurrentRSS() / 1000000 << " Mb, Max memory usage: " << getPeakRSS() / 1000000
              << " Mb after building index" << std::endl;

    index.Save(ssg_file);

    return 0;
}
