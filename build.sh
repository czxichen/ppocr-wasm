#!/bin/bash

$EMSDK/emsdk activate && source "$EMSDK/emsdk_env.sh"

em++ \
    src/ppocr.cpp \
    -o js/ppocr_sdk.js \
    -std=c++11 \
    -s WASM=1 \
    -s MODULARIZE=1 \
    -s "EXPORTED_FUNCTIONS=['_malloc', '_free', '_ppocr_create' ,'_ppocr_destroy' , '_ppocr_detect', '_ppocr_detect_free']" \
    -s "EXPORTED_RUNTIME_METHODS=['cwrap', 'UTF8ToString']" \
    -s ALLOW_MEMORY_GROWTH=1 \
    -s ABORTING_MALLOC=0 \
    -I src \
    -I ncnn/simd-threads/include \
    -I opencv/include/opencv4 \
    -L opencv/lib \
    -L ncnn/simd-threads/lib \
    -lopencv_core \
    -lopencv_imgproc \
    -lncnn \
    -O3

# opencv build wasm
# emcmake cmake .. \
#     -DCMAKE_INSTALL_PREFIX=install \
#     -DCMAKE_BUILD_TYPE=Release \
#     -DBUILD_SHARED_LIBS=OFF \
#     -DBUILD_opencv_apps=OFF \
#     -DBUILD_opencv_calib3d=OFF \
#     -DBUILD_opencv_dnn=OFF \
#     -DBUILD_opencv_features2d=OFF \
#     -DBUILD_opencv_flann=OFF \
#     -DBUILD_opencv_highgui=OFF \
#     -DBUILD_opencv_imgcodecs=OFF \
#     -DBUILD_opencv_ml=OFF \
#     -DBUILD_opencv_objdetect=OFF \
#     -DBUILD_opencv_photo=OFF \
#     -DBUILD_opencv_stitching=OFF \
#     -DBUILD_opencv_video=OFF \
#     -DBUILD_opencv_videoio=OFF \
#     -DBUILD_TESTS=OFF \
#     -DBUILD_PERF_TESTS=OFF \
#     -DBUILD_EXAMPLES=OFF \
#     -DCV_ENABLE_INTRINSICS=OFF \
#     -DWITH_IPP=OFF \
#     -DBUILD_IPP_IW=OFF \
#     -DWITH_ITT=OFF \
#     -DBUILD_LIST=core,imgproc

# emmake make -j12 