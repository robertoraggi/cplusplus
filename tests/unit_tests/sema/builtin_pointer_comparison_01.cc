// RUN: %cxx -std=c++26 -verify -fsyntax-only %s
// RUN: %cxx -std=c++17 -verify -fsyntax-only %s
// expected-no-diagnostics

struct Object {};

template <class T>
struct Ref {
  T* pointer;

  constexpr operator bool() const { return false; }
  constexpr operator T*() const { return pointer; }
};

template <class L, class R>
constexpr bool equal(const L& left, const R& right) {
  return left == right && !(right != left);
}

Object object;
static_assert(equal(Ref<Object>{&object}, &object));
static_assert(equal(Ref<const Object>{&object}, &object));
static_assert(equal(Ref<const Object>{nullptr}, static_cast<Object*>(nullptr)));

template <class T>
struct PointerOnly {
  T* pointer;

  constexpr operator T*() const { return pointer; }
};

static_assert(equal(Ref<const Object>{&object}, PointerOnly<Object>{&object}));
static_assert(equal(PointerOnly<const Object>{&object}, Ref<Object>{&object}));

template <class T>
struct NumberOrPointer {
  T* pointer;
  int number;

  constexpr operator T*() const { return pointer; }
  constexpr operator int() const { return number; }
};

static_assert(equal(NumberOrPointer<Object>{&object, 7}, 7));
static_assert(!equal(NumberOrPointer<Object>{&object, 7}, 0));

struct Overloaded {
  constexpr operator const Object*() const { return nullptr; }

  friend constexpr bool operator==(const Overloaded&, Object*) { return true; }
};

static_assert(Overloaded{} == &object);
