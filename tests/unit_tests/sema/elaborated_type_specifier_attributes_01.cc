// RUN: %cxx -verify -fsyntax-only %s

struct T {};
struct [[deprecated]] S;

template <typename>
struct X {};
template <>
struct [[deprecated]] X<int>;

// expected-error@+1 {{no attribute-specifier-seq shall appertain to an explicit instantiation}}
extern template struct [[deprecated]] X<char>;

// expected-error@+1 {{an elaborated-type-specifier shall not have an attribute-specifier-seq}}
struct [[deprecated]] T t;

class C {
  // expected-error@+1 {{an elaborated-type-specifier shall not have an attribute-specifier-seq}}
  friend struct [[deprecated]] T;
};

// expected-error@+1 {{an elaborated-type-specifier shall not have an attribute-specifier-seq}}
using U = struct [[deprecated]] T;

struct __attribute__((deprecated)) T gnu;
extern template struct __attribute__((deprecated)) X<long>;
