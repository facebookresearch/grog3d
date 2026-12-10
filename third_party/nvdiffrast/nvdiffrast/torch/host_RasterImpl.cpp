// Copyright (c) Meta Platforms, Inc. and affiliates.
// Compiles ../common/cudaraster/impl/RasterImpl.cpp under another object name: setuptools names objects after the source
// basename, and RasterImpl.cu would produce the same RasterImpl.o (nvdiffrast's own JIT build avoids this).
#include "../common/cudaraster/impl/RasterImpl.cpp"
