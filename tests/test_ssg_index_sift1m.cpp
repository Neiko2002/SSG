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

    // --------------------------- SIFT1M -------------------------------------
    // auto object_file      = R"(e:/Data/Feature/SIFT1M/SIFT1M/sift_base.fvecs)";
    // auto ssg_file         = R"(e:/Data/Feature/SIFT1M/ssg/sift_L100_R50_A60_efaK200_L200_It12_S10_R100.ssg)";
    // auto efanna_file      = R"(e:/Data/Feature/SIFT1M/efanna/efanna_K200_L200_It12_S10_R100.efa)"; //  no spaces

    // // https://github.com/Neiko2002/SSG
    // unsigned L = 100;
    // unsigned R = 50;
    // unsigned A = 60;
    // unsigned seed = 7;

    // // WEAVES
    // // https://github.com/Lsyhprum/WEAVESS/tree/dev/parameters
    // // unsigned L = 50;
    // // unsigned R = 20;
    // // unsigned A = 60;
    // // unsigned seed = 7;

    // --------------------------- Enron -------------------------------------
    // auto object_file      = R"(e:/Data/Feature/Enron/enron/enron_base.fvecs)";
    // auto ssg_file         = R"(e:/Data/Feature/Enron/ssg/L300_R30_A60_efaK100_L110_It7_S20_R300.ssg)";
    // auto efanna_file      = R"(e:/Data/Feature/Enron/efanna/K100_L110_It7_S20_R300.efa)"; //  no spaces

    // // WEAVES
    // // https://github.com/Lsyhprum/WEAVESS/tree/dev/parameters
    // unsigned L = 300;
    // unsigned R = 30;
    // unsigned A = 60;
    // unsigned seed = 7;

    // // --------------------------- Audio -------------------------------------
    // auto efanna_file      = R"(e:/Data/Feature/Audio/efanna/K400_L400_It5_S25_R200_(nTrees0_mLevel0).efa)"; //  no spaces
    // auto ssg_file         = R"(e:/Data/Feature/Audio/ssg/L50_R20_A60_efaK400_L400_It5_S25_R200.ssg)";
    // auto object_file      = R"(e:/Data/Feature/Audio/audio/audio_base.fvecs)";

    // // WEAVES
    // // https://github.com/Lsyhprum/WEAVESS/tree/dev/parameters
    // unsigned L = 50;
    // unsigned R = 20;
    // unsigned A = 60;
    // unsigned seed = 7;

    // // --------------------------- ImageNet1K -------------------------------------
    // auto efanna_file      = R"(e:/Data/Feature/ImageNet1k/efanna/K200_L200_It12_S10_R100_(nTrees0_mLevel0).efa)"; //  no spaces
    // auto ssg_file         = R"(e:/Data/Feature/ImageNet1k/ssg/L50_R20_A60_efaK200_L200_It12_S10_R100.ssg)";
    // auto object_file      = R"(e:/Data/Feature/ImageNet1k/ImageNet1k/clip_base.fvecs)";

    // // WEAVES
    // // https://github.com/Lsyhprum/WEAVESS/tree/dev/parameters
    // unsigned L = 50;
    // unsigned R = 20;
    // unsigned A = 60;
    // unsigned seed = 7;

    // --------------------------- Deep1M -------------------------------------
    auto object_file = R"(e:/Data/Feature/Deep1M/deep1m/deep1m_base.fvecs)";
    auto ssg_file = R"(e:/Data/Feature/Deep1M/ssg/L100_R50_A60_efaK200_L200_It12_S10_R100_again.ssg)";
    auto efanna_file = R"(e:/Data/Feature/Deep1M/efanna/K200_L200_It12_S10_R100_(nTrees0_mLevel0).efa)";  //  no spaces

    // SIFT1M params
    unsigned L = 100;
    unsigned R = 50;
    unsigned A = 60;
    unsigned seed = 7;

    // ---------------------------------------------------------------------------
    // -------------------------------- SSG --------------------------------------
    // ---------------------------------------------------------------------------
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
    std::cout << "Actual memory usage: " << getCurrentRSS() / 1000000 << " Mb, Max memory usage: " << getPeakRSS() / 1000000
              << " Mb after creating index" << std::endl;

    srand(seed);
    efanna2e::Parameters paras;
    paras.Set<unsigned>("L", L);
    paras.Set<unsigned>("R", R);
    paras.Set<unsigned>("A", A);
    paras.Set<unsigned>("n_try", 10);
    paras.Set<std::string>("nn_graph_path", efanna_file);

    std::cout << "Build index using " << efanna_file << std::endl;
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
