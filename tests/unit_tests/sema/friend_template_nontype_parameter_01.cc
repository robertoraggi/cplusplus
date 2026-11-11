// RUN: %cxx -std=c++20 -verify -fsyntax-only %s
// expected-no-diagnostics

// A friend function template declared inside a class template (depth 1) is
// the same template as its namespace-scope declaration (depth 0), including
// when a non-type parameter's type is another template parameter.

template <class U, U a>
struct E;

template <class C, class U1, U1 a1>
C& operator<<(C&, const E<U1, a1>&);

template <class U, U a>
struct E {
  template <class C, class U1, U1 a1>
  friend C& operator<<(C&, const E<U1, a1>&);

 private:
  int x = 0;
};

template <class C, class U1, U1 a1>
C& operator<<(C& os, const E<U1, a1>& e) {
  (void)e.x;
  return os;
}

struct OS {};
void t(OS& os, E<unsigned, 5u>& e) { os << e; }

// Both friends rename the template parameters. Changing the type of V
// from X to Y declares a distinct overload.
template <class T>
struct Tag;

template <class A, class B, A N>
  requires(sizeof(N) > 0)
constexpr int pick(Tag<A>) {
  return 1;
}

template <class T>
struct Tag {
  template <class X, class Y, X V>
    requires(sizeof(V) > 0)
  friend constexpr int pick(Tag<X>);

  template <class X, class Y, Y V>
    requires(sizeof(V) > 0)
  friend constexpr int pick(Tag<X>) {
    return 2;
  }
};

static_assert(pick<int, const int*, 3>(Tag<int>{}) == 1);
static_assert(pick<int, const int*, nullptr>(Tag<int>{}) == 2);
