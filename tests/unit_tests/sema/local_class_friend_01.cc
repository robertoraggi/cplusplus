// RUN: %cxx -std=c++26 -verify -fsyntax-only %s

class X;
void a();

void f() {
  class Y;
  extern void b();
  void d(int);
  class A {
    friend class X;
    friend class Y;
    friend class Z;
    // expected-error@+1 {{a friend declaration contained by a block scope shall correspond to a declaration that inhabits the innermost block scope}}
    friend void a();
    friend void b();
    // expected-error@+1 {{a friend declaration contained by a block scope shall correspond to a declaration that inhabits the innermost block scope}}
    friend void c();
    friend void d(int);
    // expected-error@+1 {{a friend declaration contained by a block scope shall correspond to a declaration that inhabits the innermost block scope}}
    friend void d(long);
    // expected-error@+1 {{a function may be defined in a friend declaration of a class only if the class is a non-local class and the function name is unqualified}}
    friend void e() {}
    struct N {
      friend void b();
    };
  };
  {
    struct B {
      // expected-error@+1 {{a friend declaration contained by a block scope shall correspond to a declaration that inhabits the innermost block scope}}
      friend void b();
    };
  }
}

namespace M {
void g();
}

struct S {
  // expected-error@+1 {{a function may be defined in a friend declaration of a class only if the class is a non-local class and the function name is unqualified}}
  friend void M::g() {}
  friend void h() {}
};

template <class T>
void tf() {
  void b();
  struct L {
    friend void b();
    // expected-error@+1 {{a friend declaration contained by a block scope shall correspond to a declaration that inhabits the innermost block scope}}
    friend void a();
  };
  L l;
}

void use() {
  // expected-note@+1 {{in instantiation of function template specialization 'tf<int>' requested here}}
  tf<int>();
}
