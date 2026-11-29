// RUN: %cxx -verify -fcheck %s

template <class T>
int vt = T::nope;  // expected-error {{type 'int' cannot be used prior to '::' because it has no members}}

template <class T>
constexpr int cvt = T::nope;  // expected-error {{type 'int' cannot be used prior to '::' because it has no members}}

template <class T>
auto avt = T::nope;  // expected-error {{type 'int' cannot be used prior to '::' because it has no members}}

template <class T>
int arr[] = {T::nope};  // expected-error {{type 'int' cannot be used prior to '::' because it has no members}}

void test() {
  (void)vt<int>;  // expected-note {{in instantiation of variable template specialization 'vt<int>' requested here}}
  if constexpr (false) {
    constexpr int x = cvt<int>;
    (void)x;
  }
  (void)sizeof(avt<int>);  // expected-note {{in instantiation of variable template specialization 'avt<int>' requested here}}
  (void)sizeof(arr<int>);  // expected-note {{in instantiation of variable template specialization 'arr<int>' requested here}}
}
