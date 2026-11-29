// RUN: %cxx -std=c++26 -verify -fsyntax-only %s

void f(int);
void f(double);

void ellipsis(...);

struct S {
  int x;
};

void builtin(S* s, int x, void (*p)(int)) {
  -f;
  // expected-error@-1 {{overload set 'f' does not select exactly one function}}
  *f;
  // expected-error@-1 {{overload set 'f' does not select exactly one function}}
  ~f;
  // expected-error@-1 {{overload set 'f' does not select exactly one function}}
  !f;
  // expected-error@-1 {{overload set 'f' does not select exactly one function}}
  f + 1;
  // expected-error@-1 {{overload set 'f' does not select exactly one function}}
  1 < f;
  // expected-error@-1 {{overload set 'f' does not select exactly one function}}
  p == f;
  // expected-error@-1 {{overload set 'f' does not select exactly one function}}
  p != &f;
  // expected-error@-1 {{overload set 'f' does not select exactly one function}}
  f && true;
  // expected-error@-1 {{overload set 'f' does not select exactly one function}}
  x += f;
  // expected-error@-1 {{overload set 'f' does not select exactly one function}}
  f = p;
  // expected-error@-1 {{overload set 'f' does not select exactly one function}}
  f->x;
  // expected-error@-1 {{overload set 'f' does not select exactly one function}}
  f.x;
  // expected-error@-1 {{overload set 'f' does not select exactly one function}}
  delete f;
  // expected-error@-1 {{overload set 'f' does not select exactly one function}}
  throw f;
  // expected-error@-1 {{overload set 'f' does not select exactly one function}}
  ellipsis(f);
  // expected-error@-1 {{overload set 'f' does not select exactly one function}}
}
