if(NOT TARGET OpenCV::opencv_java4)
add_library(OpenCV::opencv_java4 SHARED IMPORTED)
set_target_properties(OpenCV::opencv_java4 PROPERTIES
    IMPORTED_LOCATION "C:/Users/User/.gradle/caches/9.0-milestone-1/transforms/48c31693e49f8e31b39a8539655d913a/transformed/jetified-opencv-4.9.0/prefab/modules/opencv_java4/libs/android.arm64-v8a/libopencv_java4.so"
    INTERFACE_INCLUDE_DIRECTORIES "C:/Users/User/.gradle/caches/9.0-milestone-1/transforms/48c31693e49f8e31b39a8539655d913a/transformed/jetified-opencv-4.9.0/prefab/modules/opencv_java4/include"
    INTERFACE_LINK_LIBRARIES ""
)
endif()

