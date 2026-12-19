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
// expected-error@+1 {{qualified name 'wrongEnum' does not correspond to any declaration nominable in 'Device<T>'}}
void Device<T>::wrongEnum() {}

template <class T>
template <typename Device<T*>::First Value>
// expected-error@+1 {{qualified name 'wrongInstance' does not correspond to any declaration nominable in 'Device<T>'}}
void Device<T>::wrongInstance() {}

template <class T>
template <T& Value>
// expected-error@+1 {{qualified name 'wrongType' does not correspond to any declaration nominable in 'Device<T>'}}
void Device<T>::wrongType() {}

template <class T>
template <typename Device<T>::First Value>
// expected-error@+1 {{qualified name 'wrongPack' does not correspond to any declaration nominable in 'Device<T>'}}
void Device<T>::wrongPack() {}

template <int& Value>
// expected-note@+1 {{candidate function not viable: substitution failure: template argument is not a constant expression}}
int bindReference() {
  return Value;
}

// expected-error@+1 {{no matching function for call to 'bindReference'}}
int fromTemporary = bindReference<7>();
