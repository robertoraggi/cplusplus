// RUN: %cxx -verify -fsyntax-only %s
// expected-no-diagnostics

namespace explicit_specialization_bound {
template <class T>
struct A {
  static int i[];
};
template <class T>
int A<T>::i[4];
template <>
int A<int>::i[] = {1};
static_assert(sizeof(A<char>::i) == 4 * sizeof(int));
static_assert(sizeof(A<int>::i) == sizeof(int));
}  // namespace explicit_specialization_bound

namespace definition_not_instantiated_with_class {
template <class T>
struct B {
  static int a[];
};
template <class T>
int B<T>::a[] = {T::error};
B<int>* p;
}  // namespace definition_not_instantiated_with_class

namespace type_dependent_in_template {
template <class T>
struct S {
  static int a[];
  static constexpr unsigned long size() { return sizeof(a); }
};
template <class T>
int S<T>::a[] = {1, 2, 3};
template <>
int S<int>::a[] = {1};
static_assert(S<char>::size() == 3 * sizeof(int));
static_assert(S<int>::size() == sizeof(int));
template <class T>
constexpr unsigned long through(T) {
  return sizeof(S<char>::a);
}
static_assert(through(0) == 3 * sizeof(int));
}  // namespace type_dependent_in_template

namespace in_class_initializer_completes_instance {
template <class T>
struct X {
  static inline int arr[] = {1, 2, T::error};
};
X<int>* p;
template <class T>
struct Y {
  static inline int arr[] = {1, 2, 3};
  static constexpr unsigned long n = sizeof(arr);
};
static_assert(sizeof(Y<int>::arr) == 3 * sizeof(int));
static_assert(Y<char>::n == 3 * sizeof(int));
decltype(Y<long>::arr) copy = {4, 5, 6};
static_assert(sizeof(copy) == 3 * sizeof(int));
}  // namespace in_class_initializer_completes_instance

namespace constexpr_in_class_initializer {
consteval bool query() { return false; }
template <class T>
struct Static {
  static constexpr bool array[]{query(), query()};
};
static_assert(!Static<int>::array[0] && !Static<int>::array[1]);
static_assert(sizeof(Static<int>::array) == 2);
template <class T>
struct Dependent {
  static constexpr int array[]{int(sizeof(T)), 2};
};
static_assert(Dependent<short>::array[0] == sizeof(short));
static_assert(sizeof(Dependent<char>::array) == 2 * sizeof(int));
template <class T>
struct Unused {
  static constexpr int a[] = {1, 2};
  static_assert(sizeof(a) == 4);
};
}  // namespace constexpr_in_class_initializer

namespace member_class_template {
template <class B>
struct F {
  template <class T>
  struct R {
    static int a[];
  };
};
template <class B>
template <class T>
int F<B>::R<T>::a[] = {int(sizeof(B)), int(sizeof(T)), 3};
static_assert(sizeof(F<char>::R<int>::a) == 3 * sizeof(int));
}  // namespace member_class_template
