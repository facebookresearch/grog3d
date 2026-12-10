// Copyright (c) Meta Platforms, Inc. and affiliates.
// Compiles ../common/texture.cpp under another object name: setuptools names objects after the source
// basename, and texture.cu would produce the same texture.o (nvdiffrast's own JIT build avoids this).
#include "../common/texture.cpp"
