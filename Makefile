BUILD_DIR ?= build
CC := clang
CFLAGS := -O2 -Wall -Wextra -Werror -fobjc-arc -Iinclude
FRAMEWORKS := -framework Foundation -framework Metal -framework QuartzCore -weak_framework MetalFX
VIEWER_FRAMEWORKS := -framework AppKit -framework CoreGraphics -framework CoreText

.PHONY: all test viewer bench clean

all: $(BUILD_DIR)/libmetal_mfg.dylib $(BUILD_DIR)/test_mfg_gpu

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/mfg_shader_embed.h: shaders/mfg_interpolate.metal | $(BUILD_DIR)
	python3 -c 'import pathlib; s=pathlib.Path("shaders/mfg_interpolate.metal").read_text(); esc="".join(f"\\x{b:02x}" for b in s.encode("utf-8")); pathlib.Path("$(BUILD_DIR)/mfg_shader_embed.h").write_text(f"static const char MFG_SHADER_EMBED[] = \"{esc}\";\n")'

$(BUILD_DIR)/libmetal_mfg.dylib: src/metal_mfg.m src/mfg_presenter.m include/metal_mfg.h include/metal_mfg_presenter.h $(BUILD_DIR)/mfg_shader_embed.h | $(BUILD_DIR)
	$(CC) $(CFLAGS) -arch arm64 -arch x86_64 -I$(BUILD_DIR) -dynamiclib -install_name @rpath/libmetal_mfg.dylib src/metal_mfg.m src/mfg_presenter.m $(FRAMEWORKS) -o $@

$(BUILD_DIR)/test_mfg_gpu: tests/test_mfg_gpu.m include/metal_mfg.h include/metal_mfg_presenter.h $(BUILD_DIR)/libmetal_mfg.dylib | $(BUILD_DIR)
	$(CC) $(CFLAGS) tests/test_mfg_gpu.m -L$(BUILD_DIR) -lmetal_mfg -Wl,-rpath,@executable_path $(FRAMEWORKS) -o $@

$(BUILD_DIR)/mfg_viewer: tools/mfg_viewer.m $(BUILD_DIR)/libmetal_mfg.dylib | $(BUILD_DIR)
	$(CC) $(CFLAGS) tools/mfg_viewer.m -L$(BUILD_DIR) -lmetal_mfg -Wl,-rpath,@executable_path $(FRAMEWORKS) $(VIEWER_FRAMEWORKS) -o $@

$(BUILD_DIR)/mfg_bench: tools/mfg_bench.m include/metal_mfg.h $(BUILD_DIR)/libmetal_mfg.dylib | $(BUILD_DIR)
	$(CC) $(CFLAGS) tools/mfg_bench.m -L$(BUILD_DIR) -lmetal_mfg -Wl,-rpath,@executable_path $(FRAMEWORKS) -o $@

test: $(BUILD_DIR)/test_mfg_gpu
	./$(BUILD_DIR)/test_mfg_gpu

viewer: $(BUILD_DIR)/mfg_viewer
	@echo "Built $(BUILD_DIR)/mfg_viewer — run ./$(BUILD_DIR)/mfg_viewer (keys 1-6 switch x1..x6)"

bench: $(BUILD_DIR)/mfg_bench
	./$(BUILD_DIR)/mfg_bench

clean:
	rm -rf $(BUILD_DIR)
