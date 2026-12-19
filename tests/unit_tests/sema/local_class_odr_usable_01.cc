// RUN: %cxx -verify -fsyntax-only %s

void f(int n) {
  int i = 1;
  static int s = 2;
  constexpr int k = 3;
  const int c = 4;
  struct A {
    void g() { n = 2; }  // expected-error {{local entity 'n' of an enclosing function is not odr-usable in a local class}}
    int h() { return s + k + c + sizeof(i); }
    int r() {
      const int& rk = k;  // expected-error {{local entity 'k' of an enclosing function is not odr-usable in a local class}}
      return rk;
    }
    int m = i;  // expected-error {{local entity 'i' of an enclosing function is not odr-usable in a local class}}
    int l() { return [&] { return i; }(); }  // expected-error {{local entity 'i' of an enclosing function is not odr-usable in a local class}}
    void cap() { (void)[n] {}; }  // expected-error {{local entity 'n' of an enclosing function is not odr-usable in a local class}}
    struct B {
      int g() { return i; }  // expected-error {{local entity 'i' of an enclosing function is not odr-usable in a local class}}
    };
  };
  auto l = [&] {
    struct C {
      int g() { return i; }  // expected-error {{local entity 'i' of an enclosing function is not odr-usable in a local class}}
    };
    return 0;
  };
  (void)l;
}

template <class T>
T t() {
  T i{};
  struct A {
    T g() { return i; }  // expected-error {{local entity 'i' of an enclosing function is not odr-usable in a local class}}
  };
  return A{}.g();  // expected-note {{in instantiation of member function 'A::g' requested here}}
}

int x = t<int>();  // expected-note {{in instantiation of function template specialization 't<int>' requested here}}
