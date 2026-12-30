// RUN: %cxx -std=c++26 -fsyntax-only -verify %s

struct Bool {
  Bool() = default;
  Bool(const Bool&) = delete;
  operator bool() const;
};

struct Key {
  friend Bool& operator==(const Key&, const Key&);
  friend Bool& operator<(const Key&, const Key&);
};

Key key;
auto& equal = key == key;
auto& less = key < key;
bool converted = key == key;
static_assert(__is_same(decltype(key == key), Bool&));
static_assert(__is_same(decltype((key < key)), Bool&));

bool compare(const Key& x, const Key& y) { return x == y; }
auto compareElements = [](const auto& x, const auto& y) -> bool {
  return x == y;
};
bool elements = compareElements(key, key);

bool unequal = key != key;  // expected-error {{return type 'Bool&' of selected 'operator==' function for rewritten '!=' comparison is not 'bool'}}

struct Count {
  friend int operator==(Count, Count);
};
int count = Count{} == Count{};

template <class T>
concept Unequal = requires(T t) { t != t; };
static_assert(!Unequal<Count>);
static_assert(!Unequal<Key>);

struct Exact {
  friend const bool operator==(Exact, Exact);
};
static_assert(Unequal<Exact>);
