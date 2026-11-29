// RUN: %cxx -std=c++23 -verify -fsyntax-only %s

namespace std {
struct partial_ordering {
  int value;
  static const partial_ordering less;
  static const partial_ordering equivalent;
  static const partial_ordering greater;
  static const partial_ordering unordered;
  constexpr bool operator<(int) const { return value < 0; }
};
struct strong_ordering {
  int value;
  static const strong_ordering less;
  static const strong_ordering equal;
  static const strong_ordering equivalent;
  static const strong_ordering greater;
  constexpr bool operator<(int) const { return value < 0; }
};
inline constexpr strong_ordering strong_ordering::less{-1};
inline constexpr strong_ordering strong_ordering::equal{0};
inline constexpr strong_ordering strong_ordering::equivalent{0};
inline constexpr strong_ordering strong_ordering::greater{1};
}  // namespace std

template <typename T, typename U>
inline constexpr bool is_same_v = false;
template <typename T>
inline constexpr bool is_same_v<T, T> = true;

enum class E1 { a, b };
constexpr std::partial_ordering operator<=>(const E1 lhs, const E1 rhs) {
  return lhs == rhs ? std::partial_ordering{0} : std::partial_ordering{-1};
}
static_assert(is_same_v<decltype(E1::a <=> E1::b), std::partial_ordering>);
static_assert(E1::b < E1::a);

enum class E2 { a, b };
struct CustomBool {};
CustomBool operator==(E2, E2);
static_assert(is_same_v<decltype(E2::a == E2::b), CustomBool>);

enum class E3 { a, b };
std::partial_ordering operator<=>(const E3&, const E3&);
auto ambiguous_ref(E3 x, E3 y) {
  return x <=> y;  // expected-error {{call to overloaded operator '<=>' is ambiguous}}
}
bool builtin_beats_rewritten_ref(E3 x, E3 y) { return x < y; }

enum class E4 { a, b };
template <typename T>
std::partial_ordering operator<=>(T, T);
static_assert(is_same_v<decltype(E4::a <=> E4::b), std::strong_ordering>);
static_assert((E4::a <=> E4::b) < 0);

enum class E5 { a, b };
std::partial_ordering operator<=>(E5, E5) = delete;
auto deleted_spaceship(E5 x, E5 y) {
  return x <=> y;  // expected-error {{use of deleted function 'operator <=>'}}
}
