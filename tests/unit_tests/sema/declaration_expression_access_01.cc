// RUN: %cxx -std=c++26 -verify -fsyntax-only %s

class Class {
  static constexpr int constant = 3;
  static int function();
  template <int N>
  struct Nested {
    static constexpr int value = N;
  };

  static int variable;
  static int returned();
  static Nested<3> argument;
  template <class T>
  static int memberTemplate();
  template <int N>
  static int defaulted();
  template <class T>
  struct Derived;
  friend decltype(Class::function()) friendly();

 public:
  int member;
};

decltype(Class::function()) Class::variable = 1;
decltype(Class::function()) Class::returned() { return 1; }
Class::Nested<Class::constant> Class::argument;
template <class T>
decltype(Class::function()) Class::memberTemplate() {
  return 1;
}
template <int N = Class::constant>
int Class::defaulted() {
  return N;
}
template <class T>
struct Class::Derived : Class::Nested<Class::constant> {};
decltype(Class::function()) friendly() { return 1; }

// expected-error@+1 {{'function' is a private member of 'Class'}}
decltype(Class::function()) variable = 1;
// expected-error@+1 {{'constant' is a private member of 'Class'}}
int array[Class::constant];
// expected-error@+1 {{'function' is a private member of 'Class'}}
decltype(Class::function()) returned();
// expected-error@+1 {{'constant' is a private member of 'Class'}}
template <int N = Class::constant>
int defaulted();
// expected-error@+1 {{'constant' is a private member of 'Class'}}
static_assert(Class::constant == 3);

template <class T>
class Template {
  static constexpr int constant = 3;
  static int function();
  static int variable;
  template <class U>
  static auto dependent(U) -> decltype(Template<T>::function());

 public:
  static int run() { return variable + dependent(1); }
};
template <class T>
int Template<T>::variable = Template<T>::constant;
template <class T>
template <class U>
auto Template<T>::dependent(U) -> decltype(Template<T>::function()) {
  return Template<T>::constant;
}
int instantiated = Template<int>::run();

template <class T>
decltype(T::function()) candidate(T);
template <class T>
char candidate(...);
static_assert(sizeof(candidate<Class>(Class())) == 1);
