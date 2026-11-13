// RUN: %cxx -verify -fsyntax-only %s

template <class T> int function(T) {
  // expected-error@+1 {{"function body"}}
  static_assert(sizeof(T) == 0, "function body");
  return 0;
}
extern template int function<int>(int);
// expected-note@+1 {{in instantiation of function template specialization 'function<int>' requested here}}
template int function<int>(int);

template <class T> struct Member {
  void function();
  template <class U> void convert(U) const &;
};

template <class T> void Member<T>::function() {
  // expected-error@+1 {{"member body"}}
  static_assert(sizeof(T) == 0, "member body");
}

template <class T>
template <class U>
void Member<T>::convert(U) const & {
  // expected-error@+1 {{"member template body"}}
  static_assert(sizeof(U) == 0, "member template body");
}

extern template struct Member<int>;
// expected-note@+1 {{in instantiation of member function 'Member<int>::function' requested here}}
template struct Member<int>;

extern template void Member<int>::convert(char) const &;
// expected-note@+1 {{in instantiation of function template specialization 'convert<char>' requested here}}
template void Member<int>::convert(char) const &;

template <class T> int called(T) {
  // expected-error@+1 {{"called body"}}
  static_assert(sizeof(T) == 0, "called body");
  return 0;
}
template <class T> int caller(T value) {
  // expected-note@+1 {{in instantiation of function template specialization 'called<int>' requested here}}
  return called(value);
}
// expected-note@+1 {{in instantiation of function template specialization 'caller<int>' requested here}}
int use() { return caller(1); }
