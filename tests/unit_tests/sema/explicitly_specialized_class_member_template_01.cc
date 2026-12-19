// RUN: %cxx -std=c++26 -verify -fsyntax-only %s

template <class T>
struct A;

template <>
struct A<int> {
  template <class U>
  struct Nested {
    operator U();
    U one(U);
    template <class V>
    V two(U, V);
    static U value;
  };
  template <class U>
  U member(U);
  template <class U>
  operator U*();
};
template <class U>
A<int>::Nested<U>::operator U() {
  return U();
}
template <class U>
U A<int>::Nested<U>::one(U u) {
  return u;
}
template <class U>
template <class V>
V A<int>::Nested<U>::two(U, V v) {
  return v;
}
template <class U>
U A<int>::Nested<U>::value = U();
template <class U>
U A<int>::member(U u) {
  return u;
}
template <class U>
A<int>::operator U*() {
  return nullptr;
}
template <>
long A<int>::member(long) {
  return 1;
}
template <class U>
void A<int>::Nested<U>::one(U*) {}
// expected-error@-1 {{qualified name 'one' does not correspond to any declaration nominable in 'A<int>::Nested<U>'}}

struct Source {
  template <class T>
  T get() const;
};
template <>
struct A<bool> {
  auto defined(auto& source, int) const { return source.template get<bool>(); }
  auto declared(auto source);
  template <class U>
  auto mixed(U u, auto source);
};
auto A<bool>::declared(auto source) { return source.template get<long>(); }
template <class U>
auto A<bool>::mixed(U u, auto source) {
  return source.template get<U>();
}

template <class T>
struct B {
  struct Member;
  template <class U>
  struct MemberTemplate;
  template <class U>
  struct Nested;
};
template <>
struct B<char>::Member {
  template <class U>
  U member(U);
  template <class U>
  struct Inner;
};
template <class U>
U B<char>::Member::member(U u) {
  return u;
}
template <class U>
struct B<char>::Member::Inner {
  U u;
};
template <>
template <class U>
struct B<char>::MemberTemplate {
  template <class V>
  V member(U, V);
};
template <>
template <class U>
template <class V>
V B<char>::MemberTemplate<U>::member(U, V v) {
  return v;
}

template <class T>
struct C {
  template <class U>
  struct Nested;
  template <>
  struct Nested<int> {
    T one(T);
    template <class V>
    V two(V);
    struct Member;
    template <class V>
    struct MemberTemplate;
  };
};
template <class T>
T C<T>::Nested<int>::one(T t) {
  return t;
}
template <class T>
template <class V>
V C<T>::Nested<int>::two(V v) {
  return v;
}
template <class T>
struct C<T>::Nested<int>::Member {
  T t;
};
template <class T>
template <class V>
struct C<T>::Nested<int>::MemberTemplate {
  T t;
  V v;
};

void use(A<int>::Nested<char> a, A<int> b, B<char>::Member c,
         B<char>::MemberTemplate<int> d, C<long>::Nested<int> e) {
  char value = a;
  int* pointer = b;
  static_assert(__is_same(decltype(a.one('c')), char));
  static_assert(__is_same(decltype(a.two('c', 1L)), long));
  static_assert(__is_same(decltype(b.member(1)), int));
  A<bool> f;
  Source s;
  static_assert(__is_same(decltype(f.defined(s, 1)), bool));
  static_assert(__is_same(decltype(f.declared(s)), long));
  static_assert(__is_same(decltype(f.mixed('c', s)), char));
  static_assert(__is_same(decltype(c.member(1)), int));
  static_assert(__is_same(decltype(d.member(1, 'c')), char));
  static_assert(__is_same(decltype(e.one(1)), long));
  static_assert(__is_same(decltype(e.two('c')), char));
}

static_assert(sizeof(B<char>::Member::Inner<char>) == 1);
static_assert(sizeof(C<char>::Nested<int>::Member) == 1);
static_assert(sizeof(C<char>::Nested<int>::MemberTemplate<char>) == 2);
