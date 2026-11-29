// RUN: %cxx -std=c++20 --target=x86_64-linux-gnu -emit-llvm -O0 %s -o %t
// RUN: %filecheck %s < %t
// RUN: %filecheck --check-prefix=ROWS %s < %t
// RUN: %filecheck --check-prefix=WORD %s < %t
// RUN: %filecheck --check-prefix=NOZERO %s < %t

int read(int (&&)[]);
int read(int (&)[2]);
int read(const int (&)[][2]);
int read(const unsigned char (&)[]);

int test() { return read({7, 9}); }

// CHECK-LABEL: define{{.*}} @_Z4testv(
// CHECK: [[TEMP:%.*]] = alloca [2 x i32]
// CHECK: store i32 7,
// CHECK: store i32 9,
// CHECK: call i32 @_Z4readOA_i(ptr [[TEMP]])

int testRows() { return read({{1, 2}, {3, 4}}); }

// ROWS-LABEL: define{{.*}} @_Z8testRowsv(
// ROWS: [[ROWS:%.*]] = alloca [2 x [2 x i32]]
// ROWS: store i32 4,
// ROWS: call i32 @_Z4readRA_A2_Ki(ptr [[ROWS]])

int testWord() { return read({"cxx"}); }

// WORD-LABEL: define{{.*}} @_Z8testWordv(
// WORD: [[WORD:%.*]] = alloca [4 x i8]
// WORD: call void @llvm.memcpy{{.*}}(ptr [[WORD]], ptr {{.*}}, i64 4,
// WORD: call i32 @_Z4readRA_Kh(ptr [[WORD]])

// NOZERO-NOT: alloca [0 x
