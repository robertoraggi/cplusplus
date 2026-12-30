// RUN: %cxx -std=c++26 --target=arm64-apple-macosx -emit-llvm %s -o - | %filecheck %s

template <class T, class U = T, class V = U>
concept Defaulted = true;
template <class T, class... U>
concept Variadic = true;
template <class T, unsigned long N, bool B = true>
concept Sized = N > 0;

template <class T>
struct Identity {
  using type = T;
};

template <class A, Defaulted<A> B>
void oneArgument(A, B) {}
template <class A, Defaulted<typename Identity<A>::type> B>
void dependentName(A, B) {}
template <class A>
void abbreviated(A, Defaulted<A> auto) {}
template <class A, Defaulted<int, long> B>
void twoArguments(A, B) {}
template <class A, Variadic<int, long> B>
void pack(A, B) {}
template <class A, Variadic B>
void emptyPack(A, B) {}
template <class A, Sized<1> B>
void constant(A, B) {}

void use() {
  oneArgument(1, 2);
  dependentName(1, 2);
  abbreviated(1, 2);
  twoArguments(1, 2);
  pack(1, 2);
  emptyPack(1, 2);
  constant(1, 2);
}

// CHECK-DAG: define {{.*}}void @_Z11abbreviatedIiTk9DefaultedIT_EiEvS1_T0_(
// CHECK-DAG: define {{.*}}void @_Z11oneArgumentIiTk9DefaultedIT_EiEvS1_T0_(
// CHECK-DAG: define {{.*}}void @_Z12twoArgumentsIiTk9DefaultedIilEiEvT_T0_(
// CHECK-DAG: define {{.*}}void @_Z13dependentNameIiTk9DefaultedIN8IdentityIT_E4typeEEiEvS2_T0_(
// CHECK-DAG: define {{.*}}void @_Z4packIiTk8VariadicIilEiEvT_T0_(
// CHECK-DAG: define {{.*}}void @_Z8constantIiTk5SizedILi1EEiEvT_T0_(
// CHECK-DAG: define {{.*}}void @_Z9emptyPackIiTk8VariadiciEvT_T0_(
