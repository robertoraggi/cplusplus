// RUN: %cxx -std=c++26 -verify -fsyntax-only %s
// expected-no-diagnostics

struct A {
  int a = sizeof(*this);
  int b = this->a;
  int c = [this] { return a; }();
  int d = [&] { return this->a; }();
  int e = [] {
    struct L {
      int g() { return sizeof(*this); }
    };
    return 0;
  }();
  int f = [] {
    struct L {
      int x = sizeof(*this);
    };
    return 0;
  }();
  union {
    int ua = sizeof(*this);
    int ub;
  };
  struct Inner {
    int ok = sizeof(*this);
    void g() { (void)this; }
  };
  int q = sizeof(a);
  int u = a + 1;
  auto m() -> decltype(this);
  auto n() const -> decltype(this) { return this; }
  void o() noexcept(sizeof(this) == sizeof(void*));
};

template <class T>
struct B {
  T t = sizeof(*this);
  int k = [&] { return this->t; }();
};

B<int> b;
