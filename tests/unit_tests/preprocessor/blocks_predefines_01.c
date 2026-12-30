// RUN: %cxx --target=arm64-apple-macosx -E %s | %filecheck %s --check-prefix=ON
// RUN: %cxx --target=x86_64-apple-macosx -x c++ -E %s | %filecheck %s --check-prefix=ON
// RUN: %cxx --target=aarch64-linux-gnu -E %s | %filecheck %s --check-prefix=OFF
// RUN: %cxx --target=aarch64-linux-gnu -fblocks -E %s | %filecheck %s --check-prefix=ON
// RUN: %cxx --target=wasm32-unknown-wasi -fblocks -E %s | %filecheck %s --check-prefix=ON
// RUN: %cxx --target=arm64-apple-macosx -fno-blocks -E %s | %filecheck %s --check-prefix=OFF
// RUN: %cxx --target=aarch64-linux-gnu -fblocks -fno-blocks -E %s | %filecheck %s --check-prefix=OFF

// ON: blocks_macro = 1
// ON: block_keyword = __attribute__((__blocks__(byref)))
// ON: has_feature = 1
// ON: has_extension = 1
// OFF: blocks_macro = __BLOCKS__
// OFF: block_keyword = __block
// OFF: has_feature = 0
// OFF: has_extension = 0
// ON: has_attribute = 1 1 1
// OFF: has_attribute = 1 1 1

blocks_macro = __BLOCKS__
block_keyword = __block
has_feature = __has_feature(blocks)
has_extension = __has_extension(blocks)
has_attribute = __has_attribute(blocks) __has_attribute(__blocks__) __has_attribute(noescape)
