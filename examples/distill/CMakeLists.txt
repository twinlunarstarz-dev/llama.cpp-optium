set(TARGET llama-distill)
add_executable(${TARGET} distill.cpp)
install(TARGETS ${TARGET} RUNTIME)
target_link_libraries(${TARGET} PRIVATE llama-common llama ${CMAKE_THREAD_LIBS_INIT})
# the driver owns the training loop and calls llama_context's opt_* hooks directly
target_include_directories(${TARGET} PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_compile_features(${TARGET} PRIVATE cxx_std_17)
add_executable(llama-fd-probe fd_probe.cpp)
target_link_libraries(llama-fd-probe PRIVATE llama-common llama ${CMAKE_THREAD_LIBS_INIT})
target_include_directories(llama-fd-probe PRIVATE ${PROJECT_SOURCE_DIR}/src)
add_executable(llama-vocab-probe vocab_probe.cpp)
target_link_libraries(llama-vocab-probe PRIVATE llama-common llama ${CMAKE_THREAD_LIBS_INIT})
add_executable(llama-distill-next distill_next.cpp)
target_link_libraries(llama-distill-next PRIVATE llama-common llama ${CMAKE_THREAD_LIBS_INIT})
target_include_directories(llama-distill-next PRIVATE ${PROJECT_SOURCE_DIR}/src)
# the synthetic gradient tests are registered as test-nqp-* in tests/CMakeLists.txt so that
# ctest -R nqp runs them
