// RUN: %cxx -verify -fsyntax-only %s

namespace dependent {
template <int N>
struct V {
  // expected-error@+2 {{vector size not an integral multiple of component size}}
  // expected-error@+1 {{vector size not an integral multiple of component size}}
  typedef int vector __attribute__((vector_size(N)));
  // expected-error@+1 {{signed _BitInt must have a bit size of at least 2}}
  signed _BitInt(N) bits;
};
// expected-note@+1 {{in instantiation of template class 'V<3>' requested here}}
template struct V<3>;
// expected-note@+1 {{in instantiation of template class 'V<1>' requested here}}
template struct V<1>;
template struct V<8>;
}  // namespace dependent
