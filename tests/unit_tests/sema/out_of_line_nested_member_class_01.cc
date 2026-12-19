// RUN: %cxx -std=c++20 -verify -fsyntax-only %s

template <class V>
concept Range = requires { typename V::range; };

template <class V>
struct Base {
  V base;
};

template <class V>
  requires Range<V>
class View {
 public:
  class Outer;
};

template <class V>
  requires Range<V>
class View<V>::Outer {
 public:
  struct value_type;
  enum Kind : int;
};

template <class V>
  requires Range<V>
struct View<V>::Outer::value_type : Base<value_type*> {
  struct Deep;
  template <class U>
  struct Member;
  int get() const;
};

template <class V>
  requires Range<V>
enum View<V>::Outer::Kind : int { first = 3 };

template <class V>
  requires Range<V>
int View<V>::Outer::value_type::get() const {
  return first;
}

template <class V>
  requires Range<V>
struct View<V>::Outer::value_type::Deep {
  value_type* owner;
  char tag[5];
};

template <class V>
  requires Range<V>
template <class U>
struct View<V>::Outer::value_type::Member {
  U value;
  U get();
  template <class W>
  struct Inner;
};

template <class V>
  requires Range<V>
template <class U>
U View<V>::Outer::value_type::Member<U>::get() {
  return value;
}

template <class V>
  requires Range<V>
template <class U>
template <class W>
struct View<V>::Outer::value_type::Member<U>::Inner {
  U first;
  W second;
};

template <class V>
  requires Range<V>
struct View<V>::Outer::missing {  // expected-error {{qualified name 'missing' does not correspond to any declaration nominable in 'View<V>::Outer<V>'}}
};

struct Numbers {
  using range = int;
};

using Value = View<Numbers>::Outer::value_type;

static_assert(__is_base_of(Base<Value*>, Value));
static_assert(sizeof(Value::Deep::tag) == 5);
static_assert(__is_same(decltype(Value::Deep::owner), Value*));
static_assert(__is_same(decltype(Value::Member<char>{}.get()), char));
static_assert(__is_same(decltype(Value::Member<char>::Inner<long>::first), char));
static_assert(__is_same(decltype(Value::Member<char>::Inner<long>::second), long));
static_assert(View<Numbers>::Outer::first == 3);
