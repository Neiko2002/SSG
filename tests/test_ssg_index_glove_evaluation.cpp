//
// Created by 付聪 on 2017/6/21.
//

#include <chrono>
#include <unordered_set>
#include <vector>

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

static std::vector<std::unordered_set<uint32_t>> get_ground_truth(const uint32_t* ground_truth,
                                                                  const size_t ground_truth_size,
                                                                  const uint32_t ground_truth_dims,
                                                                  const size_t k) {
    auto answers = std::vector<std::unordered_set<uint32_t>>(ground_truth_size);
    answers.reserve(ground_truth_size);
    for (int i = 0; i < ground_truth_size; i++) {
        auto& gt = answers[i];
        gt.reserve(k);
        for (size_t j = 0; j < k; j++) gt.insert(ground_truth[ground_truth_dims * i + j]);
    }

    return answers;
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
    auto query_file = R"(e:/Data/Feature/GloVe/glove-100/glove-100_query.fvecs)";
    auto groundtruth_file = R"(e:/Data/Feature/GloVe/glove-100/glove-100_groundtruth.ivecs)";
    auto ssg_file = R"(e:/Data/Feature/GloVe/ssg/glove-100_L500_R50_Angle60_efaK400_L420_It12_S20_R200.ssg)";
    bool optimize_graph = false;  // uses normalized distances and InnerProduct
    unsigned K = 100;
    unsigned seed = 161803398;
    srand(seed);

    // load feature vectors
    std::cout << "Load basedata and align" << std::endl;
    float* data_load = NULL;
    unsigned points_num, dim;
    load_data(object_file, data_load, points_num, dim);
    data_load = efanna2e::data_align(data_load, points_num, dim);  // align the data before build
    std::cout << "Actual memory usage: " << getCurrentRSS() / 1000000 << " Mb, Max memory usage: " << getPeakRSS() / 1000000
              << " Mb after loading base data and align" << std::endl;

    // create the index
    std::cout << "Load graph" << std::endl;
    auto distanceMetric = (optimize_graph) ? efanna2e::FAST_L2 : efanna2e::L2;
    efanna2e::IndexSSG index(dim, points_num, distanceMetric, nullptr);
    index.Load(ssg_file);
    if (optimize_graph) index.OptimizeGraph(data_load);
    std::cout << "Actual memory usage: " << getCurrentRSS() / 1000000 << " Mb, Max memory usage: " << getPeakRSS() / 1000000
              << " Mb after loading graph" << std::endl;

    // query data
    float* query_data = NULL;
    unsigned query_num, query_dim;
    load_data(query_file, query_data, query_num, query_dim);

    // query ground truth
    float* groundtruth_f = NULL;
    unsigned groundtruth_num, groundtruth_dim;
    load_data(groundtruth_file, groundtruth_f, groundtruth_num, groundtruth_dim);
    const auto ground_truth = (uint32_t*)groundtruth_f;  // not very clean, works as long as sizeof(int) == sizeof(float)
    const auto answers = get_ground_truth(ground_truth, groundtruth_num, groundtruth_dim, K);

    std::cout << "Evaluate graph (optimized=" << optimize_graph << ")" << std::endl;
    std::vector<unsigned> L_search_parameter = {750, 1500, 3000, 6000, 12000, 24000};  // GloVe
    for (unsigned L_search : L_search_parameter) {
        if (L_search < K) {
            std::cout << "search_L cannot be smaller than search_K!" << std::endl;
            exit(-1);
        }

        efanna2e::Parameters paras;
        paras.Set<unsigned>("L_search", L_search);

        auto time_begin = std::chrono::steady_clock::now();

        size_t correct = 0;
        for (unsigned i = 0; i < query_num; i++) {
            std::vector<unsigned> tmp(K);
            if (optimize_graph)
                index.SearchWithOptGraph(query_data + i * query_dim, K, paras, tmp.data());
            else
                index.Search(query_data + i * query_dim, data_load, K, paras, tmp.data());

            // compare answer with ann
            auto answer = answers[i];
            for (size_t r = 0; r < K; r++)
                if (answer.find(tmp[r]) != answer.end()) correct++;
        }

        auto time_end = std::chrono::steady_clock::now();
        auto time_us_per_query = (std::chrono::duration_cast<std::chrono::microseconds>(time_end - time_begin).count()) / query_num;
        auto recall = 1.0f * correct / (query_num * K);
        std::cout << "L_search " << L_search << ", recall " << recall << ", time_us_per_query " << time_us_per_query << std::endl;
        if (recall > 1.0) break;
    }

    return 0;
}
