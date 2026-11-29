// RUN: %cxx -verify -fsyntax-only %s

namespace a {}

namespace b {
using a::missing __attribute__((using_if_exists));
using unknown_ns::x __attribute__((using_if_exists));  // expected-error {{lookup for 'unknown_ns' finds no declaration}}
}  // namespace b

namespace c {
using b::missing;
}

void f() {
  b::missing();  // expected-error {{reference to unresolved using declaration}}
  c::missing();  // expected-error {{reference to unresolved using declaration}}
  using namespace b;
  missing();  // expected-error {{reference to unresolved using declaration}}
}

template <class T>
void tf() {
  b::missing();  // expected-error {{reference to unresolved using declaration}}
}

struct Base {};

struct Derived : Base {
  using Base::nope __attribute__((using_if_exists));
};

void g(Derived& d) {
  (void)d.nope;  // expected-error {{reference to unresolved using declaration}}
}

using T = b::missing;  // expected-error {{'missing' is not a type}}
