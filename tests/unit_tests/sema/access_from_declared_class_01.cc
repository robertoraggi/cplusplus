// RUN: %cxx -std=c++20 -verify -fsyntax-only %s

class A {
  typedef int I;
  template <int>
  struct Q;
  template <int>
  friend struct R;
  enum E : int;
  enum class F : int;
  class O {
    struct S;
    enum G : int;
  };

 protected:
  struct B {};
};

template <A::I>
struct A::Q {};
template <A::I>
struct R;
template <A::I>
struct R {};
struct D : A::B, A {};
enum A::E : A::I {};
enum class A::F : A::I {};
struct A::O::S {};
enum A::O::G : int {};

template <class T>
class W {
  typedef int I;
  struct Empty;
  class O {
    enum E : int;
    template <class U>
    struct M;
  };
};
template <class T>
struct W<T>::Empty {};
template <class T>
enum W<T>::O::E : int {};
template <class T>
template <class U>
struct W<T>::O::M {};

// expected-error@+1 {{'I' is a private member of 'A'}}
enum Unscoped : A::I {};
// expected-error@+1 {{'I' is a private member of 'A'}}
enum class Opaque : A::I;
// expected-error@+1 {{'I' is a private member of 'A'}}
template <A::I>
struct Unrelated;
// expected-error@+1 {{'I' is a private member of 'A'}}
template <A::I>
struct Defined {};
// expected-error@+1 {{'Empty' is a private member of 'W<int>'}}
W<int>::Empty* pointer;
