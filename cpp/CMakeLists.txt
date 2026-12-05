cmake_minimum_required(VERSION 3.20)
project(image_to_mesh_onnx CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ONNX Runtime with its CUDA provider (MIT), from Microsoft's NuGet package: downloaded once, checked.
set(ORT_VERSION 1.32.0)
set(ORT_SHA256 485c1af4e5719d7336c2f1cdf6d3342a3fcec88d3bad9621e33a283fff77c4c7)
set(ORT_DIR ${CMAKE_BINARY_DIR}/onnxruntime-${ORT_VERSION})
if(NOT EXISTS ${ORT_DIR}/runtimes/win-x64/native/onnxruntime.dll)
    set(ORT_PKG ${CMAKE_BINARY_DIR}/onnxruntime-gpu-${ORT_VERSION}.nupkg)
    message(STATUS "Downloading ONNX Runtime ${ORT_VERSION} (CUDA), about 150 MB")
    file(DOWNLOAD
        https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime.gpu.windows/${ORT_VERSION}/microsoft.ml.onnxruntime.gpu.windows.${ORT_VERSION}.nupkg
        ${ORT_PKG} EXPECTED_HASH SHA256=${ORT_SHA256} SHOW_PROGRESS)
    file(ARCHIVE_EXTRACT INPUT ${ORT_PKG} DESTINATION ${ORT_DIR}
         PATTERNS buildTransitive/native/include/* runtimes/win-x64/native/* LICENSE ThirdPartyNotices.txt)
endif()

set(ORT_NATIVE ${ORT_DIR}/runtimes/win-x64/native)
add_library(onnxruntime SHARED IMPORTED)
set_target_properties(onnxruntime PROPERTIES
    IMPORTED_LOCATION ${ORT_NATIVE}/onnxruntime.dll
    IMPORTED_IMPLIB ${ORT_NATIVE}/onnxruntime.lib
    INTERFACE_INCLUDE_DIRECTORIES ${ORT_DIR}/buildTransitive/native/include)

add_executable(image_to_mesh_onnx src/image_to_mesh_onnx.cpp)
target_link_libraries(image_to_mesh_onnx PRIVATE onnxruntime)
if(MSVC)
    target_compile_options(image_to_mesh_onnx PRIVATE /W4 /permissive-)
endif()

# ONNX Runtime's DLLs next to the program. Windows 11 has an older onnxruntime.dll of its own in
# System32, which it would otherwise load in preference to anything on PATH.
add_custom_command(TARGET image_to_mesh_onnx POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        ${ORT_NATIVE}/onnxruntime.dll
        ${ORT_NATIVE}/onnxruntime_providers_shared.dll
        ${ORT_NATIVE}/onnxruntime_providers_cuda.dll
        $<TARGET_FILE_DIR:image_to_mesh_onnx>)
