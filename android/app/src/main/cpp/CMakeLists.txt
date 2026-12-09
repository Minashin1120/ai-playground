cmake_minimum_required(VERSION 3.18.1)
project(waifu2x_ncnn LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Fetch and verify the official Tencent/ncnn Android Vulkan prebuilt SDK (BSD-3-Clause).
set(NCNN_TAG "20261020")
set(NCNN_ARCHIVE_NAME "ncnn-${NCNN_TAG}-android-vulkan.zip")
set(NCNN_URL "https://github.com/Tencent/ncnn/releases/download/${NCNN_TAG}/${NCNN_ARCHIVE_NAME}")
set(NCNN_SHA256 "6e0c5f9b397faf32b923de2ef6210af9bf375851869dceff06a8005331981086")

set(NCNN_CACHE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../../../.cxx/ncnn-sdk-${NCNN_TAG}")
set(NCNN_ZIP_PATH "${NCNN_CACHE_DIR}/${NCNN_ARCHIVE_NAME}")
set(NCNN_ROOT "${NCNN_CACHE_DIR}/ncnn-${NCNN_TAG}-android-vulkan")
set(NCNN_READY_STAMP "${NCNN_CACHE_DIR}/.ready")

file(MAKE_DIRECTORY "${NCNN_CACHE_DIR}")
file(LOCK "${NCNN_CACHE_DIR}/ncnn.lock" TIMEOUT 300)

if(NOT EXISTS "${NCNN_READY_STAMP}" OR NOT EXISTS "${NCNN_ROOT}/${ANDROID_ABI}/lib/cmake/ncnn/ncnnConfig.cmake")
    message(STATUS "Downloading official ncnn Android Vulkan SDK ${NCNN_TAG}...")
    file(DOWNLOAD
        "${NCNN_URL}"
        "${NCNN_ZIP_PATH}"
        EXPECTED_HASH "SHA256=${NCNN_SHA256}"
        STATUS DOWNLOAD_STATUS
        TLS_VERIFY ON
    )
    list(GET DOWNLOAD_STATUS 0 DOWNLOAD_ERR)
    if(NOT DOWNLOAD_ERR EQUAL 0)
        list(GET DOWNLOAD_STATUS 1 DOWNLOAD_MSG)
        file(REMOVE "${NCNN_ZIP_PATH}")
        file(LOCK "${NCNN_CACHE_DIR}/ncnn.lock" RELEASE)
        message(FATAL_ERROR "Failed to download ncnn SDK: ${DOWNLOAD_MSG}")
    endif()
    file(ARCHIVE_EXTRACT INPUT "${NCNN_ZIP_PATH}" DESTINATION "${NCNN_CACHE_DIR}")
    file(WRITE "${NCNN_READY_STAMP}" "ok\n")
endif()

file(LOCK "${NCNN_CACHE_DIR}/ncnn.lock" RELEASE)

set(ncnn_DIR "${NCNN_ROOT}/${ANDROID_ABI}/lib/cmake/ncnn")
find_package(ncnn REQUIRED)

add_library(waifu2x_ncnn SHARED waifu2x_ncnn_jni.cpp)

target_compile_options(waifu2x_ncnn PRIVATE
    -O3
    -fno-exceptions
    -fno-rtti
    -fvisibility=hidden
    -fvisibility-inlines-hidden
    -ffunction-sections
    -fdata-sections
)

# 16 KB page-size alignment for Android 15+ devices + dead-code/symbol stripping.
target_link_options(waifu2x_ncnn PRIVATE
    "-Wl,-z,max-page-size=16384"
    "-Wl,--gc-sections"
    "-Wl,--exclude-libs,ALL"
)

target_link_libraries(waifu2x_ncnn PRIVATE ncnn log)
