CUDA_PATH ?= /usr/local/cuda
NVCC      := $(CUDA_PATH)/bin/nvcc
CXX       := g++

BUILD_DIR := build
TARGET    := $(BUILD_DIR)/squidDGX
TEST_BIN  := $(BUILD_DIR)/test_unit
TEST_BINS := $(TEST_BIN) $(BUILD_DIR)/test_json_schema $(BUILD_DIR)/test_tokenizer_unicode $(BUILD_DIR)/test_io $(BUILD_DIR)/test_server
TEST_CUDA := $(BUILD_DIR)/test_cuda

# GPU targets (space-separated SM numbers; an "a" suffix selects the arch-specific
# target needed for hardware FP4 conversion). Defaults cover:
#   86   A10G, RTX A-series          89   L4, L40S, RTX 6000 Ada
#   90   H100, H200                  120a RTX PRO 4500/6000 Blackwell, RTX 50xx
#   121a DGX Spark (GB10)
# Build only what you need for faster compiles, e.g. `make CUDA_ARCHS=89`.
CUDA_ARCHS ?= 86 89 90 120a 121a
GENCODE   := $(foreach a,$(CUDA_ARCHS),-gencode arch=compute_$(a),code=sm_$(a))

# Host CPU flags: native on ARM64 (Spark builds in place), portable AVX2 baseline on x86-64
# so an image built on one cloud host runs on another. Override with HOST_ARCH_FLAGS=...
UNAME_M   := $(shell uname -m)
ifeq ($(UNAME_M),aarch64)
HOST_ARCH_FLAGS ?= -mcpu=native
else
HOST_ARCH_FLAGS ?= -march=x86-64-v3
endif

CXXFLAGS  := -O3 -std=c++20 $(HOST_ARCH_FLAGS) -Icuda -Isrc -Ithird_party -I$(CUDA_PATH)/include \
             -Wall -Wextra -Wno-unused-parameter -fno-exceptions -fno-rtti
NVCCFLAGS := -O3 --use_fast_math -std=c++20 $(GENCODE) --threads 0 \
             --expt-relaxed-constexpr -Icuda
LDFLAGS   := -L$(CUDA_PATH)/lib64 -lcudart -lcublas -lwebp -lcurl -lpthread -lm

# Every header is a dependency of every object: slower than strictly needed, never stale.
CUDA_HDRS := $(wildcard cuda/*.hpp cuda/*.cuh)
CUDA_SRCS := cuda/kernels_gemv.cu cuda/kernels_inkling.cu cuda/kernels_dspark.cu \
             cuda/kernels_prefill.cu cuda/kernels_vision.cu cuda/kernels_utils.cu \
             cuda/kernels_lora.cu
CUDA_OBJS := $(patsubst cuda/%.cu,$(BUILD_DIR)/cu_%.o,$(CUDA_SRCS))

CPP_HDRS  := $(wildcard src/*.hpp src/*.inc third_party/*.h)
CPP_SRCS  := src/safetensors.cpp src/weights.cpp src/tokenizer.cpp src/json_constraint.cpp \
             src/vision.cpp src/lora.cpp src/direct_io_uring.cpp src/kv_pager.cpp src/engine.cpp src/server.cpp src/main.cpp
CPP_OBJS  := $(patsubst src/%.cpp,$(BUILD_DIR)/cpp_%.o,$(CPP_SRCS))

# test_vision needs the libcurl and libwebp headers, as the server does; without them it is skipped.
IMAGE_LIBS := $(shell printf '\043include <curl/curl.h>\n\043include <webp/decode.h>\n' | $(CXX) $(CXXFLAGS) -E -x c++ - >/dev/null 2>&1 && echo yes)
ifeq ($(IMAGE_LIBS),yes)
TEST_BINS += $(BUILD_DIR)/test_vision
endif

.PHONY: all test test_cuda clean FORCE

all: $(TARGET)

$(BUILD_DIR):
	@mkdir -p $(BUILD_DIR)

# Rewritten only when the command lines change (CUDA_ARCHS, HOST_ARCH_FLAGS, CUDA_PATH, ...), which rebuilds what used them.
$(BUILD_DIR)/cxx.flags: FORCE | $(BUILD_DIR)
	@echo '$(CXX) $(CXXFLAGS)' | cmp -s - $@ || echo '$(CXX) $(CXXFLAGS)' > $@

$(BUILD_DIR)/nvcc.flags: FORCE | $(BUILD_DIR)
	@echo '$(NVCC) $(NVCCFLAGS)' | cmp -s - $@ || echo '$(NVCC) $(NVCCFLAGS)' > $@

$(BUILD_DIR)/cu_%.o: cuda/%.cu $(CUDA_HDRS) $(BUILD_DIR)/nvcc.flags | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(BUILD_DIR)/cpp_%.o: src/%.cpp $(CPP_HDRS) $(CUDA_HDRS) $(BUILD_DIR)/cxx.flags | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(TARGET): $(CUDA_OBJS) $(CPP_OBJS)
	$(CXX) $(CXXFLAGS) $^ -o $@ $(LDFLAGS)

# Tests link the same objects as the server.
$(BUILD_DIR)/test_%.o: tests/test_%.cpp $(CPP_HDRS) $(CUDA_HDRS) $(BUILD_DIR)/cxx.flags | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/test_unit.o: src/lora.cpp

$(BUILD_DIR)/test_unit: $(BUILD_DIR)/cpp_safetensors.o $(BUILD_DIR)/cpp_tokenizer.o $(BUILD_DIR)/cpp_json_constraint.o $(BUILD_DIR)/cpp_direct_io_uring.o $(BUILD_DIR)/cpp_kv_pager.o
$(BUILD_DIR)/test_json_schema: $(BUILD_DIR)/cpp_json_constraint.o
$(BUILD_DIR)/test_tokenizer_unicode: $(BUILD_DIR)/cpp_tokenizer.o
$(BUILD_DIR)/test_io: $(BUILD_DIR)/cpp_direct_io_uring.o
$(BUILD_DIR)/test_vision: $(BUILD_DIR)/cpp_vision.o
$(BUILD_DIR)/test_server: $(BUILD_DIR)/test_engine_stub.o $(BUILD_DIR)/cpp_server.o $(BUILD_DIR)/cpp_tokenizer.o $(BUILD_DIR)/cpp_json_constraint.o $(BUILD_DIR)/cpp_direct_io_uring.o $(BUILD_DIR)/cpp_kv_pager.o
$(BUILD_DIR)/test_vision: TEST_LIBS := -lwebp -lcurl

$(BUILD_DIR)/test_server.o $(BUILD_DIR)/test_engine_stub.o: $(wildcard tests/server_stub/*.hpp)
$(BUILD_DIR)/test_engine_stub.o: tests/server_stub/engine_stub.cpp $(CPP_HDRS) $(CUDA_HDRS) $(BUILD_DIR)/cxx.flags | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -Itests -c $< -o $@

$(BUILD_DIR)/test_unit $(BUILD_DIR)/test_json_schema $(BUILD_DIR)/test_tokenizer_unicode $(BUILD_DIR)/test_io $(BUILD_DIR)/test_vision $(BUILD_DIR)/test_server: $(BUILD_DIR)/%: $(BUILD_DIR)/%.o
	$(CXX) $(CXXFLAGS) $^ -o $@ $(TEST_LIBS) -lpthread -lm

RUN_TESTS := $(TEST_BINS:$(BUILD_DIR)/%=run_%)
.PHONY: $(RUN_TESTS)
$(RUN_TESTS): run_%: $(BUILD_DIR)/%
	$(abspath $<)

test: $(RUN_TESTS)
ifneq ($(IMAGE_LIBS),yes)
	@echo 'test_vision skipped: no libcurl/libwebp headers'
endif

TEST_CUDA_OBJS := $(CUDA_OBJS)
$(TEST_CUDA): tests/test_cuda_kernels.cu $(CUDA_HDRS) $(TEST_CUDA_OBJS) $(BUILD_DIR)/nvcc.flags | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) tests/test_cuda_kernels.cu $(TEST_CUDA_OBJS) -o $@ -L$(CUDA_PATH)/lib64 -lcudart -lcublas -lm

test_cuda: $(TEST_CUDA)
	$(abspath $(TEST_CUDA))

clean:
	rm -rf $(BUILD_DIR)
