// RUN: %cxx -E %s | %filecheck %s
// RUN: %cxx -xc -E %s | %filecheck %s

// CHECK: deprecated = 1 1
deprecated = __has_attribute(deprecated) __has_attribute(__deprecated__)
