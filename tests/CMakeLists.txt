add_executable(test_ssg_index test_ssg_index.cpp)
target_link_libraries(test_ssg_index PRIVATE ${PROJECT_NAME})

add_executable(test_ssg_optimized_search test_ssg_optimized_search.cpp)
target_link_libraries(test_ssg_optimized_search PRIVATE ${PROJECT_NAME})

add_executable(test_ssg_index_sift1m test_ssg_index_sift1m.cpp)
target_link_libraries(test_ssg_index_sift1m PRIVATE ${PROJECT_NAME})

add_executable(test_ssg_index_sift1m_evaluation test_ssg_index_sift1m_evaluation.cpp)
target_link_libraries(test_ssg_index_sift1m_evaluation PRIVATE ${PROJECT_NAME})

add_executable(test_ssg_explore test_ssg_explore.cpp)
target_link_libraries(test_ssg_explore PRIVATE ${PROJECT_NAME})

add_executable(test_ssg_stats test_ssg_stats.cpp)
target_link_libraries(test_ssg_stats PRIVATE ${PROJECT_NAME})



add_executable(test_ssg_index_glove test_ssg_index_glove.cpp)
target_link_libraries(test_ssg_index_glove PRIVATE ${PROJECT_NAME})

add_executable(test_ssg_index_glove_evaluation test_ssg_index_glove_evaluation.cpp)
target_link_libraries(test_ssg_index_glove_evaluation PRIVATE ${PROJECT_NAME})