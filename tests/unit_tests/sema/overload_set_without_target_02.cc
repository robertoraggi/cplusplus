// RUN: %cxx -std=c++26 -verify -fsyntax-only %s

#include <typeinfo>

void f(int);
void f(double);

void discarded() {
  f;
  // expected-error@-1 {{overload set 'f' does not select exactly one function}}
  (void)f;
  // expected-error@-1 {{overload set 'f' does not select exactly one function}}
  static_cast<void>(&f);
  // expected-error@-1 {{overload set 'f' does not select exactly one function}}
  f, 1;
  // expected-error@-1 {{overload set 'f' does not select exactly one function}}
  for (;; f) {
    // expected-error@-1 {{overload set 'f' does not select exactly one function}}
  }
}

void unevaluated() {
  auto size = sizeof(&f);
  // expected-error@-1 {{overload set 'f' does not select exactly one function}}
  bool nothrow = noexcept(f);
  // expected-error@-1 {{overload set 'f' does not select exactly one function}}
  const std::type_info& info = typeid(f);
  // expected-error@-1 {{overload set 'f' does not select exactly one function}}
}

void results(bool c) {
  void (*comma)(int) = (0, f);
  // expected-error@-1 {{overload set 'f' does not select exactly one function}}
  void (*conditional)(int) = c ? f : &f;
  // expected-error@-1 {{overload set 'f' does not select exactly one function}}
  // expected-error@-2 {{overload set 'f' does not select exactly one function}}
  c ? throw 1 : f;
  // expected-error@-1 {{overload set 'f' does not select exactly one function}}
}
