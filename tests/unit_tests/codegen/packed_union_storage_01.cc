// RUN: %cxx -toolchain macos -std=c++26 -emit-llvm %s -o - | %filecheck %s

#pragma pack(push, 1)
union Bytes {
  double d;
  char bytes[9];
};
#pragma pack(pop)
union __attribute__((packed)) Bits {
  long long value : 30;
};
union __attribute__((packed)) WideBits {
  long long value : 36;
  short s;
};
union __attribute__((packed)) Halves {
  double d;
  short s[5];
};
struct Holder {
  char c;
  Bits bits;
  char d;
};

static_assert(sizeof(Bytes) == 9);
static_assert(sizeof(Bits) == 4);
static_assert(sizeof(WideBits) == 5);
static_assert(sizeof(Halves) == 10);
static_assert(sizeof(Holder) == 6);

// CHECK-DAG: %union.Bytes = type { [9 x i8] }
// CHECK-DAG: %union.Bits = type { i32 }
// CHECK-DAG: %union.WideBits = type { [5 x i8] }
// CHECK-DAG: %union.Halves = type { [5 x i16] }
// CHECK-DAG: %Holder = type <{ i8, %union.Bits, i8 }>
// CHECK-DAG: @bytes = global {{.*}}<{ double 1.000000e+00, [1 x i8] zeroinitializer }>, %union.Bytes { [9 x i8] c"\01\02\00\00\00\00\00\00\00" } }, align 1
// CHECK-DAG: @bits = global %union.Bits { i32 19088743 }, align 1
// CHECK-DAG: @wide = global [2 x %union.WideBits] [%union.WideBits { [5 x i8] c"\89gE#\01" }, %union.WideBits { [5 x i8] c"\FE\FF\FF\FF\0F" }], align 1
// CHECK-DAG: @holder = global %Holder <{ i8 1, %union.Bits { i32 54880137 }, i8 2 }>, align 1
extern "C" {
Bytes bytes[2] = {{1.0}, {.bytes = {1, 2}}};
Bits bits = {0x1234567};
WideBits wide[2] = {{0x123456789}, {-2}};
Holder holder = {1, {0x3456789}, 2};
Halves* next(Halves* p) { return p + 1; }
}
