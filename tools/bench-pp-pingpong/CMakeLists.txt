set(TARGET llama-bench-pp-pingpong)

add_executable(${TARGET} bench-pp-pingpong.cpp)
target_link_libraries(${TARGET} PRIVATE llama-common llama ${CMAKE_THREAD_LIBS_INIT})
target_compile_features(${TARGET} PRIVATE cxx_std_17)

if (MSVC)
    target_link_options(${TARGET} PRIVATE /STACK:8388608)
endif()

if (LLAMA_TOOLS_INSTALL)
    install(TARGETS ${TARGET} RUNTIME)
endif()
