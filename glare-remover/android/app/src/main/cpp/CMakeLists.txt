cmake_minimum_required(VERSION 3.22.1)

project("glare_native")

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# OpenCV Android SDK (Prefab-package) — поставляется внутри Maven-артефакта
# org.opencv:opencv:4.9.0 при включённом android.buildFeatures.prefab=true.
find_package(OpenCV REQUIRED CONFIG)

add_library(glare_native SHARED
        glare_native.cpp)

target_link_libraries(glare_native
        PRIVATE
        OpenCV::opencv_core
        OpenCV::opencv_imgproc
        log
        android)
