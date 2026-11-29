// RUN: %cxx -std=c++20 -verify -fsyntax-only %s

template <class T>
struct Base {
  int value;
};

template <>
struct Base<int> {};

template <class T>
struct Missing : Base<T> {
  // expected-error@+1 {{using declaration refers to unresolved name 'value'}}
  using Base<T>::value;

  void bind() {
    // expected-error@+1 {{no member named 'value' in type 'Missing'}}
    int& reference = this->value;
  }
};

// expected-note@+2 {{in instantiation of template class 'Missing<int>' requested here}}
// expected-note@+1 {{in instantiation of member function 'Missing<int>::bind' requested here}}
template struct Missing<int>;

template <class T>
class Hidden : public Base<T> {
  using Base<T>::value;
};

template <class T>
void bindHidden(Hidden<T>& object) {
  // expected-error@+1 {{'value' is a private member of 'Hidden<char>'}}
  const int& reference = object.value;
}

// expected-note@+1 {{in instantiation of function template specialization 'bindHidden<char>' requested here}}
template void bindHidden(Hidden<char>&);

struct Empty {};

void bindMissing(Empty& object) {
  // expected-error@+1 {{no member named 'value' in type 'Empty'}}
  int& direct(object.value);
  // expected-error@+1 {{no member named 'value' in type 'Empty'}}
  int& directList{object.value};
  // expected-error@+1 {{no member named 'value' in type 'Empty'}}
  int& copyList = {object.value};
}
