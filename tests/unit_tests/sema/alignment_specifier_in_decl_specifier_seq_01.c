// RUN: %cxx -std=c23 -verify -fsyntax-only %s

int _Alignas(8) x;
_Alignas(16) char y;
int const alignas(8) z;
alignas(16) char w;

struct S {
  char c;
  int _Alignas(8) m;
};

struct T {
  char c;
  alignas(8) int m;
  int alignas(16) n;
};

_Static_assert(sizeof(struct S) == 16, "");
_Static_assert(_Alignof(struct S) == 8, "");
_Static_assert(sizeof(struct T) == 32, "");

void f(void) {
  _Alignas(8) int a;
  int _Alignas(16) b;
  (void)a;
  (void)b;
}

typedef _Alignas(8) int A;  // expected-error {{'alignas' attribute cannot be applied to a typedef-name}}
void g(_Alignas(8) int p);  // expected-error {{'alignas' attribute cannot be applied to a function parameter}}
_Alignas(8) void h(void);  // expected-error {{'alignas' attribute cannot be applied to a function}}
