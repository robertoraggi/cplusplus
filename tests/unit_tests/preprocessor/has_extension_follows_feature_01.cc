// RUN: %cxx --target=arm64-apple-macosx -E %s | %filecheck %s
// RUN: %cxx --target=x86_64-linux-gnu -E %s | %filecheck %s

// CHECK: extension_follows_feature = 1 1 1
extension_follows_feature = __has_extension(cxx_rvalue_references) __has_extension(cxx_nullptr) __has_extension(cxx_variadic_templates)
