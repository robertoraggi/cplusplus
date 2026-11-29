// RUN: %cxx -verify -fsyntax-only %s
// expected-no-diagnostics

namespace member_class_of_class_template {
template <class T>
struct A {
  struct B {
    static constexpr int get();
  };
};
class C {
  static constexpr int secret = 7;
  template <class T>
  friend struct A<T>::B;
};
template <class T>
constexpr int A<T>::B::get() {
  return C::secret;
}
static_assert(A<int>::B::get() + A<char>::B::get() == 14);
}  // namespace member_class_of_class_template

namespace class_template {
template <class T>
class X;
class Y {
  static constexpr int s = 1;
  template <class T>
  friend class X;
};
template <class T>
class X {
 public:
  static constexpr int get() { return Y::s; }
};
static_assert(X<int>::get() == 1);
}  // namespace class_template

namespace member_class_template {
struct Outer {
  template <class U>
  struct Inner {
    static constexpr int get();
  };
};
class Y {
  static constexpr int s = 2;
  template <class U>
  friend struct Outer::Inner;
};
template <class U>
constexpr int Outer::Inner<U>::get() {
  return Y::s;
}
static_assert(Outer::Inner<int>::get() == 2);
}  // namespace member_class_template

namespace uninstantiated_friend_then_class {
template <class T>
struct S {
  template <class U>
  friend class Z;
};
class Z {};
Z z;
}  // namespace uninstantiated_friend_then_class
