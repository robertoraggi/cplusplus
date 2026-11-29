// RUN: %cxx -std=c++26 -verify -fsyntax-only %s

#include <cstdint>

enum class E1 : uint64_t { A = 0, B = 1 };
enum class E2 : uint64_t { X = 0, Y = 1 };
enum U1 { U1A = 1 };
enum U2 { U2B = 1 };
struct Bad {};

template <E1... xs>
int f_e1_a() {  // expected-note {{candidate function not viable: substitution failure: template argument of type 'E2' cannot be converted to 'E1'}}
  return 0;
}
template <E1... xs>
int f_e1_b() {  // expected-note {{candidate function not viable: substitution failure: template argument of type 'int' cannot be converted to 'E1'}}
  return 0;
}
template <int... xs>
int f_int_a() {  // expected-note {{candidate function not viable: substitution failure: template argument of type 'E1' cannot be converted to 'int'}}
  return 0;
}
template <U1... xs>
int f_u1_a() {  // expected-note {{candidate function not viable: substitution failure: template argument of type 'U2' cannot be converted to 'U1'}}
  return 0;
}
template <U1... xs>
int f_u1_b() {  // expected-note {{candidate function not viable: substitution failure: template argument of type 'int' cannot be converted to 'U1'}}
  return 0;
}
template <bool... xs>
int f_bool_a() {  // expected-note {{candidate function not viable: substitution failure: template argument of type 'E1' cannot be converted to 'bool'}}
  return 0;
}
template <bool... xs>
int f_bool_b() {  // expected-note {{candidate function not viable: substitution failure: narrowing conversion from 'int' to 'bool' in converted constant expression}}
  return 0;
}
template <char... xs>
int f_char() {  // expected-note {{candidate function not viable: substitution failure: narrowing conversion from 'int' to 'char' in converted constant expression}}
  return 0;
}
template <int... xs>
int f_int_b() {  // expected-note {{candidate function not viable: substitution failure: narrowing conversion from 'double' to 'int' in converted constant expression}}
  return 0;
}
template <int... xs>
int f_int_c() {  // expected-note {{candidate function not viable: substitution failure: template argument of type 'Bad' cannot be converted to 'int'}}
  return 0;
}
template <int*... xs>
int f_ptr_a() {  // expected-note {{candidate function not viable: substitution failure: template argument of type 'E1' cannot be converted to 'int*'}}
  return 0;
}
template <int*... xs>
int f_ptr_b() {  // expected-note {{candidate function not viable: substitution failure: template argument of type 'int' cannot be converted to 'int*'}}
  return 0;
}
template <int*... xs>
int f_ptr_c() {  // expected-note {{candidate function not viable: substitution failure: template argument of type 'double*' cannot be converted to 'int*'}}
  return 0;
}

double d = 0.0;

int r1 = f_e1_a<E2::Y>();     // expected-error {{no matching function for call to 'f_e1_a'}}
int r2 = f_e1_b<1>();         // expected-error {{no matching function for call to 'f_e1_b'}}
int r3 = f_int_a<E1::B>();    // expected-error {{no matching function for call to 'f_int_a'}}
int r4 = f_u1_a<U2B>();       // expected-error {{no matching function for call to 'f_u1_a'}}
int r5 = f_u1_b<1>();         // expected-error {{no matching function for call to 'f_u1_b'}}
int r6 = f_bool_a<E1::B>();   // expected-error {{no matching function for call to 'f_bool_a'}}
int r7 = f_bool_b<2>();       // expected-error {{no matching function for call to 'f_bool_b'}}
int r8 = f_char<1000>();      // expected-error {{no matching function for call to 'f_char'}}
int r9 = f_int_b<1.5>();      // expected-error {{no matching function for call to 'f_int_b'}}
int r10 = f_int_c<Bad{}>();   // expected-error {{no matching function for call to 'f_int_c'}}
int r11 = f_ptr_a<E1::A>();   // expected-error {{no matching function for call to 'f_ptr_a'}}
int r12 = f_ptr_b<0>();       // expected-error {{no matching function for call to 'f_ptr_b'}}
int r13 = f_ptr_c<&d>();      // expected-error {{no matching function for call to 'f_ptr_c'}}
