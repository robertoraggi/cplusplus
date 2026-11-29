// RUN: %cxx -std=c++20 -verify -fsyntax-only %s

template <class T>
struct Device {
  enum class First { initial };
  enum class Second { initial };

  template <First Value>
  void wrongEnum();

  template <First Value>
  void wrongInstance();

  template <T* Value>
  void wrongType();

  template <First... Values>
  void wrongPack();
};

template <class T>
template <typename Device<T>::Second Value>
// expected-error@+1 {{class or namespace has no member named 'wrongEnum'}}
void Device<T>::wrongEnum() {}

template <class T>
template <typename Device<T*>::First Value>
// expected-error@+1 {{class or namespace has no member named 'wrongInstance'}}
void Device<T>::wrongInstance() {}

template <class T>
template <T& Value>
// expected-error@+1 {{class or namespace has no member named 'wrongType'}}
void Device<T>::wrongType() {}

template <class T>
template <typename Device<T>::First Value>
// expected-error@+1 {{class or namespace has no member named 'wrongPack'}}
void Device<T>::wrongPack() {}

template <int& Value>
// expected-note@+1 {{candidate function not viable: substitution failure: template argument is not a constant expression}}
int bindReference() {
  return Value;
}

// expected-error@+1 {{no matching function for call to 'bindReference'}}
int fromTemporary = bindReference<7>();
