// RUN: %cxx -verify -fsyntax-only %s
// expected-no-diagnostics

namespace nested_member_class {
template <class T>
struct A {
  struct M {
    struct I;
  };
};
template <class T>
struct A<T>::M::I {
  static constexpr T get() { return T(3); }
};
static_assert(A<int>::M::I::get() == 3);
}  // namespace nested_member_class

namespace nested_member_class_template {
template <class T>
struct A {
  struct M {
    template <class U>
    struct I;
  };
};
template <class T>
template <class U>
struct A<T>::M::I {
  static constexpr T get() { return T(sizeof(U)); }
};
static_assert(A<int>::M::I<long>::get() == sizeof(long));
using X = A<char>::M;
static_assert(X::I<short>::get() == sizeof(short));
constexpr A<char>::M m{};
static_assert(A<char>::M::I<int>::get() == sizeof(int));
}  // namespace nested_member_class_template

namespace explicit_specialization_of_member_class {
template <class T>
struct A {
  struct B;
};
template <class T>
struct A<T>::B {
  int v = 1;
};
template <>
struct A<int>::B {
  int v = 7;
};
static_assert(A<int>::B{}.v == 7);
static_assert(A<char>::B{}.v == 1);
}  // namespace explicit_specialization_of_member_class

namespace members_of_explicit_specialization {
template <class T>
struct E;
template <>
struct E<int> {
  template <class U>
  struct C;
  struct B;
};
template <class U>
struct E<int>::C {
  static constexpr int get() { return sizeof(U); }
};
struct E<int>::B {
  static constexpr int get() { return 3; }
};
static_assert(E<int>::C<long>::get() == sizeof(long));
static_assert(E<int>::C<char>::get() == 1);
static_assert(E<int>::B::get() == 3);
}  // namespace members_of_explicit_specialization
