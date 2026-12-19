// RUN: %cxx -verify -fsyntax-only %s

template <class T> struct Operations {
  void in_class() {
    // expected-error@+1 {{"inline member"}}
    static_assert(sizeof(T) == 0, "inline member");
  }
  void out_of_class();
  template <class U> void convert(U);
  auto size() const;
  constexpr int value() const { return sizeof(T); }
};

template <class T>
inline void Operations<T>::out_of_class() {
  // expected-error@+1 {{"out-of-class inline member"}}
  static_assert(sizeof(T) == 0, "out-of-class inline member");
}

template <class T>
template <class U>
void Operations<T>::convert(U) {
  // expected-error@+1 {{"member template"}}
  static_assert(sizeof(U) == 0, "member template");
}

template <class T>
auto Operations<T>::size() const { return sizeof(T); }

extern template struct Operations<char>;

static_assert(Operations<char>{}.value() == 1);
static_assert(__is_same(decltype(Operations<char>{}.size()),
                        decltype(sizeof(char))));

void use(Operations<char>& ops) {
  // expected-note@+1 {{in instantiation of member function 'Operations<char>::in_class' requested here}}
  ops.in_class();
  // expected-note@+1 {{in instantiation of member function 'Operations<char>::out_of_class' requested here}}
  ops.out_of_class();
  // expected-note@+1 {{in instantiation of function template specialization 'convert<int>' requested here}}
  ops.convert(1);
}
