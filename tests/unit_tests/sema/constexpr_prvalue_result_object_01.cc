// RUN: %cxx -std=c++26 -fsyntax-only -verify %s
// RUN: %if native-link %{ %cxx -toolchain %native_toolchain -std=c++26 -fsyntax-only -verify %s %}
// expected-no-diagnostics

struct Self {
  int value;
  int* self;
  constexpr Self(int value) : value(value), self(&this->value) {}
  constexpr bool isValid() const { return self == &value && *self == value; }
  constexpr bool operator<=>(const Self&) const = delete;
};

struct Ordered {
  int value;
  constexpr Self operator<=>(const Ordered& other) const {
    return Self(value - other.value);
  }
};

using size_t = decltype(sizeof(0));

constexpr Self operator""_text(const char*, size_t size) { return Self(size); }
constexpr Self operator""_integer(unsigned long long value) {
  return Self(value);
}
constexpr Self operator""_floating(long double value) { return Self(value); }
constexpr Self operator""_character(char value) { return Self(value); }

constexpr bool isValid(const Self& object) { return object.isValid(); }
constexpr bool isValidCopy(Self object) { return object.isValid(); }

constexpr bool literals() {
  Self text = "abc"_text;
  Self integer = 3_integer;
  Self floating = 1.0_floating;
  Self character = 'a'_character;
  return text.isValid() && integer.isValid() && floating.isValid() &&
         character.isValid() && "abc"_text.isValid() &&
         (3_integer).isValid() && isValid("abc"_text) &&
         isValidCopy("abc"_text);
}
static_assert(literals());

constexpr bool selected() {
  Self object = _Generic(1, int: Self(1), default: Self(2));
  return object.isValid() && object.value == 1;
}
static_assert(selected());

constexpr bool compared() {
  Self object = Ordered{3} <=> Ordered{1};
  return object.isValid() && object.value == 2;
}
static_assert(compared());
