CC := clang
CFLAGS := -O2 -Wall -Wextra -Werror -fobjc-arc -Iinclude
FRAMEWORKS := -framework Foundation -framework Metal

.PHONY: all test clean

all: build/libmetal_mfg.dylib build/test_mfg_gpu

build:
	mkdir -p build

build/libmetal_mfg.dylib: src/metal_mfg.m include/metal_mfg.h shaders/mfg_interpolate.metal | build
	$(CC) $(CFLAGS) -dynamiclib src/metal_mfg.m $(FRAMEWORKS) -o $@

build/test_mfg_gpu: tests/test_mfg_gpu.m build/libmetal_mfg.dylib | build
	$(CC) $(CFLAGS) tests/test_mfg_gpu.m -Lbuild -lmetal_mfg -Wl,-rpath,@executable_path $(FRAMEWORKS) -o $@

test: build/test_mfg_gpu
	./build/test_mfg_gpu

clean:
	rm -rf build
