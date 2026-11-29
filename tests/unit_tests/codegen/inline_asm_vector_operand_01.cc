// RUN: %cxx --target=aarch64-apple-macosx -emit-llvm %s -o - | %filecheck %s --check-prefix=ARM64
// RUN: %cxx --target=x86_64-linux-gnu -emit-llvm %s -o - | %filecheck %s --check-prefix=X86

#if defined(__aarch64__)
typedef unsigned long long uint64x2_t __attribute__((vector_size(16)));
typedef unsigned int uint32x4_t __attribute__((vector_size(16)));

uint64x2_t guard(uint64x2_t a) {
  __asm__("" : "+w"(a));
  return a;
}

uint32x4_t add_vec(uint32x4_t a, uint32x4_t b) {
  uint32x4_t out;
  __asm__("add %0.4s, %1.4s, %2.4s" : "=w"(out) : "w"(a), "w"(b));
  return out;
}
#else
typedef int v4i32 __attribute__((vector_size(16)));

v4i32 guard(v4i32 a) {
  __asm__("" : "+x"(a));
  return a;
}
#endif

// ARM64-LABEL: define <4 x i32> @_Z7add_vec
// ARM64: call <4 x i32> asm "add $0.4s, $1.4s, $2.4s", "=w,w,w"(<4 x i32> %{{[0-9]+}}, <4 x i32> %{{[0-9]+}})
// ARM64-LABEL: define <2 x i64> @_Z5guard
// ARM64: call <2 x i64> asm "", "=w,0"(<2 x i64> %{{[0-9]+}})

// X86-LABEL: define dso_local <4 x i32> @_Z5guard
// X86: call <4 x i32> asm "", "=x,0,~{dirflag},~{fpsr},~{flags}"(<4 x i32> %{{[0-9]+}})
