add_library(mistral5_experts STATIC src/models/mistral5/experts.cu)
target_link_libraries(mistral5_experts PUBLIC ${_gpu_runtime_target})
if(PEER_AMPERE)
  set_property(TARGET mistral5_experts APPEND PROPERTY CUDA_ARCHITECTURES 86-real 80-real)
endif()
add_library(model_mistral5 STATIC src/models/mistral5/adapter.cpp src/models/mistral5/engine.cpp
            src/models/mistral5/session.cpp src/models/mistral5/cpu_experts.cpp src/models/mistral5/tekken.cpp
            src/models/mistral5/ops.cu src/models/mistral5/vision.cpp src/models/mistral5/vision.cu)
set_source_files_properties(src/models/mistral5/cpu_experts.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx2_flags}")
target_include_directories(model_mistral5 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/program/tokenizer)
target_link_libraries(model_mistral5 PUBLIC model tokenizer engine_session session_core kernels kernels_cpu core
                      mistral5_experts cublas_library ${_gpu_runtime_target})
