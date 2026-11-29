// RUN: %cxx --target=arm64-apple-macosx -emit-llvm %s -o - | %filecheck %s --check-prefix=ARM64
// RUN: %cxx --target=x86_64-apple-macosx -emit-llvm %s -o - | %filecheck %s --check-prefix=X86

typedef union {
  unsigned all;
  struct {
    unsigned short lo, hi;
  } halves;
} Word;

typedef struct {
  unsigned a, b;
} Pair;

typedef struct {
  unsigned char a, b, c;
} Triple;

void inputs(Word word, Pair pair, Triple triple) {
  __asm("" : : "r"(word));
  __asm("" : : "r"(pair));
  __asm("" : : "r"(triple));
}

Pair outputs(Pair pair) {
  __asm("" : "+r"(pair));
  return pair;
}

// ARM64-DAG: call void asm sideeffect "", "r"(i32
// ARM64-DAG: call void asm sideeffect "", "r"(i64
// ARM64-DAG: call void asm sideeffect "", "*r"(ptr elementtype(%Triple)
// ARM64-DAG: call i64 asm "", "=r,0"(i64

// X86-DAG: call void asm sideeffect "", "r,~{dirflag},~{fpsr},~{flags}"(i32
// X86-DAG: call void asm sideeffect "", "r,~{dirflag},~{fpsr},~{flags}"(i64
// X86-DAG: call void asm sideeffect "", "*r,~{dirflag},~{fpsr},~{flags}"(ptr elementtype(%Triple)
// X86-DAG: call i64 asm "", "=r,0,~{dirflag},~{fpsr},~{flags}"(i64
