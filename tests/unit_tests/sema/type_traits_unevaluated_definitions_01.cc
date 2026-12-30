// RUN: %cxx -std=c++26 -fsyntax-only -verify %s
// expected-no-diagnostics

template <bool, class T = void> struct enable_if {};
template <class T> struct enable_if<true, T> { using type = T; };

template <class T>
struct isCopyable {
  static constexpr bool value = __is_constructible(T, const T&);
};

struct Any {
  Any() {}
  Any(const Any&) {}
  Any(Any&&) {}
  template <class V, class T = __decay(V),
            class = typename enable_if<!__is_same(T, Any) &&
                                       isCopyable<T>::value>::type>
  Any(V&&) {}
  template <class V, class T = __decay(V),
            class = typename enable_if<!__is_same(T, Any) &&
                                       isCopyable<T>::value>::type>
  Any& operator=(V&&);
  void swap(Any&) {}
};

template <class V, class T, class>
Any& Any::operator=(V&& value) {
  Any(static_cast<V&&>(value)).swap(*this);
  return *this;
}

template <class T>
struct Broken {
  Broken() = default;
  Broken(const Broken&) { static_assert(false); }
  Broken& operator=(const Broken&) { static_assert(false); }
};

static_assert(__is_constructible(Broken<int>, const Broken<int>&));
static_assert(!__is_trivially_constructible(Broken<int>, const Broken<int>&));
static_assert(__is_assignable(Broken<int>&, const Broken<int>&));
static_assert(!__is_trivially_assignable(Broken<int>&, const Broken<int>&));

struct Aggregate {
  int value;
};

void assign() {
  Any any;
  any = 1;
  any = Aggregate{2};
  const Aggregate constant{3};
  any = constant;
}
