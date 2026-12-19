// RUN: %cxx -verify -fsyntax-only %s
// expected-no-diagnostics

struct with_foo {
  constexpr int foo() const { return 1; }
};

constexpr int take(int, int) { return 0; }

template <class T>
struct holder {
  constexpr int get(T t) const
    requires requires { t.foo(); }
  {
    return t.foo();
  }

  constexpr int get(T) const { return 2; }

  template <class U>
  constexpr int combine(T t, U u) const
    requires requires { t.foo(); u.foo(); }
  {
    return 1;
  }

  template <class U>
  constexpr int combine(T, U) const {
    return 2;
  }
};

static_assert(holder<with_foo>{}.get({}) == 1);
static_assert(holder<int>{}.get(0) == 2);
static_assert(holder<with_foo>{}.combine(with_foo{}, with_foo{}) == 1);
static_assert(holder<with_foo>{}.combine(with_foo{}, 0) == 2);

template <class... T>
constexpr int counted(T... t)
  requires(sizeof...(t) == 2)
{
  return 1;
}

template <class... T>
constexpr int counted(T...) {
  return 2;
}

static_assert(counted(1, 2) == 1);
static_assert(counted(1) == 2);

template <class... T>
constexpr int forwards(T... t)
  requires requires { take(t...); }
{
  return 1;
}

template <class... T>
constexpr int forwards(T...) {
  return 2;
}

static_assert(forwards(1, 2) == 1);
static_assert(forwards(1) == 2);

template <class... T>
constexpr int each(T... t)
  requires(requires { t.foo(); } && ...)
{
  return 1;
}

template <class... T>
constexpr int each(T...) {
  return 2;
}

static_assert(each(with_foo{}, with_foo{}) == 1);
static_assert(each(with_foo{}, 0) == 2);

struct object {
  template <class Self>
  constexpr int get(this Self&& self)
    requires requires { self.member; }
  {
    return 1;
  }

  int member;
};

static_assert(object{}.get() == 1);

template <class T>
constexpr int outer(T value) {
  auto inner = [](auto x)
    requires requires { x.foo(); }
  { return x.foo(); };
  if constexpr (requires { inner(value); })
    return inner(value);
  else
    return 2;
}

static_assert(outer(with_foo{}) == 1);
static_assert(outer(0) == 2);
