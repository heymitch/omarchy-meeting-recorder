# whisper-rs-sys 0.15.0 builds a private copy of whisper.cpp in OUT_DIR.
# set_rows includes rte.glsl twice. SPIRV-Tools 1.4.370 rejects the duplicate
# RoundingModeRTE, leaving ggml-vulkan without the generated shader symbols.
if(GGML_VULKAN AND CMAKE_PROJECT_NAME STREQUAL "whisper.cpp" AND CMAKE_PROJECT_VERSION VERSION_EQUAL "1.8.3")
    set(rte "${CMAKE_CURRENT_SOURCE_DIR}/src/ggml-vulkan/vulkan-shaders/rte.glsl")
    file(READ "${rte}" shader)
    if(NOT shader MATCHES "GGML_RTE_GLSL")
        file(WRITE "${rte}" "#ifndef GGML_RTE_GLSL\n#define GGML_RTE_GLSL\n${shader}\n#endif\n")
    endif()
endif()
