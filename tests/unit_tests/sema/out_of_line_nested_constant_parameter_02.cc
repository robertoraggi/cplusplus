// RUN: %cxx -std=c++20 -verify -fsyntax-only %s
// expected-no-diagnostics

template <class T>
struct Query;

template <class T>
struct Query<T*> {
  struct Key {
    T value;
  };

  template <Key Selected>
  static constexpr T get();
};

template <class T>
template <typename Query<T*>::Key Selected>
constexpr T Query<T*>::get() {
  return Selected.value;
}

static_assert(Query<int*>::get<Query<int*>::Key{42}>() == 42);

template <class T>
struct Outer {
  template <class U>
  struct Inner {
    enum class Choice { first = 1, second = 2 };

    template <Choice Selected>
    static constexpr int get();
  };
};

template <class T>
template <class U>
template <typename Outer<T>::template Inner<U>::Choice Selected>
constexpr int Outer<T>::Inner<U>::get() {
  return int(Selected);
}

using Inner = Outer<int>::Inner<char>;
static_assert(Inner::get<Inner::Choice::second>() == 2);
