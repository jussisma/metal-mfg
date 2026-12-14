CC := clang
CFLAGS := -O2 -Wall -Wextra -Werror -fobjc-arc -Iinclude
FRAMEWORKS := -framework Foundation -framework Metal

.PHONY: all test clean

all: build/libmetal_mfg.dylib build/test_mfg_gpu

build:
	mkdir -p build

build/mfg_shader_embed.h: shaders/mfg_interpolate.metal | build
	python3 -c 'import pathlib; s=pathlib.Path("shaders/mfg_interpolate.metal").read_text(); esc="".join(f"\\x{b:02x}" for b in s.encode("utf-8")); pathlib.Path("build/mfg_shader_embed.h").write_text(f"static const char MFG_SHADER_EMBED[] = \"{esc}\";\n")'

build/libmetal_mfg.dylib: src/metal_mfg.m include/metal_mfg.h build/mfg_shader_embed.h | build
	$(CC) $(CFLAGS) -arch arm64 -arch x86_64 -Ibuild -dynamiclib -install_name @rpath/libmetal_mfg.dylib src/metal_mfg.m $(FRAMEWORKS) -o $@

build/test_mfg_gpu: tests/test_mfg_gpu.m build/libmetal_mfg.dylib | build
	$(CC) $(CFLAGS) tests/test_mfg_gpu.m -Lbuild -lmetal_mfg -Wl,-rpath,@executable_path $(FRAMEWORKS) -o $@

test: build/test_mfg_gpu
	./build/test_mfg_gpu

clean:
	rm -rf build
