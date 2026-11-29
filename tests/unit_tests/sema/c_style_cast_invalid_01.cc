// RUN: %cxx --target=arm64-apple-macosx -std=c++20 -verify -fsyntax-only %s

struct S {};
struct T {
  int x;
};

int from_class() { return (int)S(); }  // expected-error {{invalid C-style cast of 'S' to 'int'}}
int* from_double(double d) { return (int*)d; }  // expected-error {{invalid C-style cast of 'double' to 'int*'}}
struct U {
  U(int, int);
};
U to_class(int i) { return (U)i; }  // expected-error {{invalid C-style cast of 'int' to 'U'}}

bool negate_class() { return !S(); }  // expected-error {{invalid argument type 'S' to unary expression}}

int valid(long l, int* p) { return (int)l + (int)(long)p + (int)1.5; }

double complex_parts(_Complex float c) {
  _Complex double widened = static_cast<_Complex double>(c);
  return (double)c + static_cast<int>(c) + (bool)c + (double)widened;
}

template <class U>
int dependent(U u) {
  return (int)u + !u;
}
