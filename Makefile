CC := clang
CFLAGS := -O2 -Wall -Wextra -Werror -fobjc-arc -Iinclude
FRAMEWORKS := -framework Foundation -framework Metal -framework QuartzCore -weak_framework MetalFX
VIEWER_FRAMEWORKS := -framework AppKit -framework CoreGraphics -framework CoreText

.PHONY: all test viewer bench clean

all: build/libmetal_mfg.dylib build/test_mfg_gpu

build:
	mkdir -p build

build/mfg_shader_embed.h: shaders/mfg_interpolate.metal | build
	python3 -c 'import pathlib; s=pathlib.Path("shaders/mfg_interpolate.metal").read_text(); esc="".join(f"\\x{b:02x}" for b in s.encode("utf-8")); pathlib.Path("build/mfg_shader_embed.h").write_text(f"static const char MFG_SHADER_EMBED[] = \"{esc}\";\n")'

build/libmetal_mfg.dylib: src/metal_mfg.m src/mfg_presenter.m include/metal_mfg.h include/metal_mfg_presenter.h build/mfg_shader_embed.h | build
	$(CC) $(CFLAGS) -arch arm64 -arch x86_64 -Ibuild -dynamiclib -install_name @rpath/libmetal_mfg.dylib src/metal_mfg.m src/mfg_presenter.m $(FRAMEWORKS) -o $@

build/test_mfg_gpu: tests/test_mfg_gpu.m include/metal_mfg.h include/metal_mfg_presenter.h build/libmetal_mfg.dylib | build
	$(CC) $(CFLAGS) tests/test_mfg_gpu.m -Lbuild -lmetal_mfg -Wl,-rpath,@executable_path $(FRAMEWORKS) -o $@

build/mfg_viewer: tools/mfg_viewer.m build/libmetal_mfg.dylib | build
	$(CC) $(CFLAGS) tools/mfg_viewer.m -Lbuild -lmetal_mfg -Wl,-rpath,@executable_path $(FRAMEWORKS) $(VIEWER_FRAMEWORKS) -o $@

build/mfg_bench: tools/mfg_bench.m include/metal_mfg.h build/libmetal_mfg.dylib | build
	$(CC) $(CFLAGS) tools/mfg_bench.m -Lbuild -lmetal_mfg -Wl,-rpath,@executable_path $(FRAMEWORKS) -o $@

test: build/test_mfg_gpu
	./build/test_mfg_gpu

viewer: build/mfg_viewer
	@echo "Built build/mfg_viewer — run ./build/mfg_viewer (keys 1-6 switch x1..x6)"

bench: build/mfg_bench
	./build/mfg_bench

clean:
	rm -rf build
