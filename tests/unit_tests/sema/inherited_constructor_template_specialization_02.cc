// RUN: %cxx -std=c++26 -verify -fsyntax-only %s

#include <type_traits>

struct BaseObj {};
struct DerivedObj : BaseObj {};

struct DirectTarget {
  template <typename T,
            std::enable_if_t<std::is_same_v<T, BaseObj*>>* = nullptr>
  DirectTarget(T) {}
};

struct InheritedTarget : DirectTarget {
  using DirectTarget::DirectTarget;
};

struct ExactIntConv {
  template <typename T, std::enable_if_t<std::is_same_v<T, int>>* = nullptr>
  operator T() const {
    return 1;
  }
};

void takeDirect(DirectTarget);        // expected-note {{candidate function not viable: no known conversion from 'DerivedObj*' to 'DirectTarget' for argument 1}}
void takeInherited(InheritedTarget);  // expected-note {{candidate function not viable: no known conversion from 'DerivedObj*' to 'InheritedTarget' for argument 1}}

void test(BaseObj* b, DerivedObj* d, ExactIntConv c) {
  DirectTarget dt(b);
  InheritedTarget it(b);
  int x = c;

  takeDirect(d);     // expected-error {{no matching function for call to 'takeDirect'}}
  takeInherited(d);  // expected-error {{no matching function for call to 'takeInherited'}}
  long y = c;        // expected-error {{cannot initialize type 'long' with expression of type 'ExactIntConv'}}
}
