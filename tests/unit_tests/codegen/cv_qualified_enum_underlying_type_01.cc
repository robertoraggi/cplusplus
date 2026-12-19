// RUN: %cxx -std=c++17 -g -fverify-ir -emit-llvm %s -o - | %filecheck %s
// RUN: %cxx -std=c++26 -g -fverify-ir -emit-llvm %s -o - | %filecheck %s

enum class Scoped : unsigned char { value = 1 };
enum Unscoped : short { value = 2 };

template <class T>
using Underlying = __underlying_type(T);

static_assert(__is_same(Underlying<const Scoped>, unsigned char));
static_assert(__is_same(Underlying<const volatile Unscoped>, short));

template <class T>
Underlying<T> read(T& value) {
  Underlying<T> result = static_cast<Underlying<T>>(value);
  return result;
}

template <class T>
Underlying<T> readQualified(T& value) {
  return read(value);
}

// CHECK-DAG: define {{.*}} i8 @_Z10readScopedRK6Scoped(
// CHECK-DAG: call {{.*}} i8 @_Z13readQualifiedIK6ScopedEu17__underlying_typeIT_ERS2_(
// CHECK-DAG: call {{.*}} i8 @_Z4readIK6ScopedEu17__underlying_typeIT_ERS2_(
// CHECK-DAG: define {{.*}} i8 @_Z4readIK6ScopedEu17__underlying_typeIT_ERS2_(
unsigned char readScoped(const Scoped& value) { return readQualified(value); }
