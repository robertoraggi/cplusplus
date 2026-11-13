// RUN: %cxx -verify -fsyntax-only %s

template <class T>
struct Reader {
  Reader(T) {}
  void read(T) const & {}
  template <class U>
  void read(U, int) {}
};
template Reader<int>::Reader(int);
template void Reader<int>::read(int) const &;
template void Reader<int>::read(double, int);
// expected-error@+1 {{explicit instantiation of 'read' does not refer to a function template specialization}}
template void Reader<int>::read(int);
// expected-error@+1 {{explicit instantiation of 'read' does not refer to a function template specialization}}
extern template void Reader<int>::read(int, int, int);

template <class R>
concept ReadsThree = requires(R r) { r.read(1, 2, 3); };
static_assert(!ReadsThree<Reader<int>>);

template <class T> concept AnyObject = sizeof(T) > 0;
template <class T> concept FourByteObject = AnyObject<T> && sizeof(T) == 4;
template <class T> struct OrderedMembers {
  void select() requires AnyObject<T> {
    static_assert(sizeof(T) == 0, "less constrained overload");
  }
  void select() requires FourByteObject<T> { static_assert(sizeof(T) == 4); }
};
template void OrderedMembers<int>::select();

struct Missing {
  template <class T> void apply(T) {}
};
// expected-error@+1 {{explicit instantiation of 'apply' does not refer to a function template specialization}}
template void Missing::apply(int, int);
// expected-error@+1 {{explicit instantiation of 'absent' does not refer to a function template specialization}}
template void Missing::absent();

struct Ordinary { void apply() {} };
// expected-error@+1 {{explicit instantiation requires a member of a class template specialization}}
template void Ordinary::apply();

template <class T> struct Unsatisfied {
  void apply() requires(sizeof(T) == 8) {}
};
// expected-error@+1 {{explicit instantiation of 'apply' does not refer to a function template specialization}}
template void Unsatisfied<int>::apply();

template <class T> struct Ambiguous {
  // expected-note@+1 {{candidate function}}
  void apply() requires(sizeof(T) >= 1) {}
  // expected-note@+1 {{candidate function}}
  void apply() requires(sizeof(T) >= 4) {}
};
// expected-error@+1 {{partial ordering for explicit instantiation of 'apply' is ambiguous}}
template void Ambiguous<int>::apply();
