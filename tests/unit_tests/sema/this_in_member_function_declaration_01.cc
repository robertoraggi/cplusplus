// RUN: %cxx -std=c++26 -verify -fsyntax-only %s

struct A {
  // expected-error@+1 {{'this' outside an implicit object member function}}
  void h(void (*q)(decltype(this)));
  // expected-error@+1 {{'this' outside an implicit object member function}}
  static auto s() -> decltype(this);
  // expected-error@+1 {{'this' outside an implicit object member function}}
  auto e(this A& self) -> decltype(this);
  // expected-error@+1 {{'this' outside an implicit object member function}}
  void l(int (*q)() noexcept(sizeof(this) > 0));
  // expected-error@+1 {{'this' outside an implicit object member function}}
  friend auto g(int) -> decltype(this);
  // expected-error@+1 {{'this' outside an implicit object member function}}
  int (*fp)() noexcept(sizeof(this) > 0);
  // expected-error@+1 {{'this' outside an implicit object member function}}
  typedef void F(decltype(this));
  // expected-error@+1 {{'this' outside an implicit object member function}}
  using G = void(decltype(this));
  // expected-error@+1 {{'this' outside an implicit object member function}}
  int arr[sizeof(this)];

  auto r() & noexcept(sizeof(this) > 0) -> decltype(this);
  auto c() const -> decltype(this);
  auto v() const volatile -> decltype(this);
  ~A() noexcept(sizeof(this) > 0);
  operator int() const noexcept(sizeof(this) > 0);
  template <class T>
  auto t(T) const -> decltype(this);
  template <class T>
  auto k(T) const -> int requires(sizeof(this) > 0);
};

static_assert(__is_same(decltype(static_cast<A*>(nullptr)->r()), A*));
static_assert(__is_same(decltype(static_cast<A*>(nullptr)->c()), const A*));
static_assert(
    __is_same(decltype(static_cast<A*>(nullptr)->v()), const volatile A*));
static_assert(
    __is_same(decltype(static_cast<A*>(nullptr)->t(0)), const A*));

struct B {
  void f(int);
};

// expected-error@+1 {{'this' outside an implicit object member function}}
auto f2(decltype(this) p) -> int;

// expected-error@+2 {{'this' outside an implicit object member function}}
// expected-error@+1 {{qualified name 'f' does not correspond to any declaration nominable in 'B'}}
void B::f(decltype(this) p) {}
