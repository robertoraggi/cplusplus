// RUN: %cxx -std=c++26 -verify -fsyntax-only %s
// expected-no-diagnostics

#include <cstdint>

enum class LevelFormat : uint64_t {
  Undef = 0,
  Dense = 0x10000,
  Compressed = 0x40000,
};

enum class LevelPropNonDefault : uint64_t {
  Zero = 0,
  Nonunique = 1,
  Nonordered = 2,
  SoA = 4,
};

enum Unscoped1 { U1Zero = 0, U1One = 1 };
enum Unscoped2 { U2One = 1 };

struct LevelType {
  uint64_t bits;

  template <LevelFormat... fmt>
  constexpr bool isa() const {
    return (... || (static_cast<LevelFormat>(bits & 0xffff0000) == fmt)) ||
           false;
  }

  template <LevelPropNonDefault p>
  constexpr bool isa() const {
    return (bits & static_cast<uint64_t>(p)) != 0;
  }
};

constexpr LevelType lt{0x10000 | 1};
static_assert(lt.isa<LevelFormat::Dense>());
static_assert(!lt.isa<LevelFormat::Compressed>());
static_assert(lt.isa<LevelFormat::Compressed, LevelFormat::Dense>());
static_assert(lt.isa<LevelPropNonDefault::Nonunique>());
static_assert(!lt.isa<LevelPropNonDefault::Nonordered>());

template <LevelFormat... fs>
constexpr int pick_enum() {
  return 1;
}
template <LevelPropNonDefault... ps>
constexpr int pick_enum() {
  return 2;
}
template <Unscoped1... us>
constexpr int pick_enum() {
  return 3;
}
template <Unscoped2... us>
constexpr int pick_enum() {
  return 4;
}
static_assert(pick_enum<LevelFormat::Dense>() == 1);
static_assert(pick_enum<LevelPropNonDefault::Nonunique>() == 2);
static_assert(pick_enum<U1One>() == 3);
static_assert(pick_enum<U2One>() == 4);

template <int... xs>
constexpr int pick_int_or_scoped() {
  return 10;
}
template <LevelPropNonDefault... ps>
constexpr int pick_int_or_scoped() {
  return 20;
}
static_assert(pick_int_or_scoped<1, 2, U1One>() == 10);
static_assert(pick_int_or_scoped<LevelPropNonDefault::Nonunique>() == 20);

template <bool... bs>
constexpr int pick_bool_or_int() {
  return 1;
}
template <int... xs>
constexpr int pick_bool_or_int() {
  return 2;
}
static_assert(pick_bool_or_int<2>() == 2);
static_assert(pick_bool_or_int<-1>() == 2);

template <char... cs>
constexpr int pick_char_or_int() {
  return 1;
}
template <int... xs>
constexpr int pick_char_or_int() {
  return 2;
}
static_assert(pick_char_or_int<1000>() == 2);

struct ConvToInt {
  constexpr operator int() const { return 7; }
};
struct ConvToFmt {
  constexpr operator LevelFormat() const { return LevelFormat::Dense; }
};

template <int... xs>
constexpr int sum_int() {
  return (0 + ... + xs);
}
static_assert(sum_int<U1One, ConvToInt{}, -3>() == 5);

template <LevelFormat... fs>
constexpr int count_fmt() {
  return sizeof...(fs);
}
static_assert(count_fmt<ConvToFmt{}, LevelFormat::Dense>() == 2);

template <typename T, T... xs>
constexpr int count_dep() {
  return sizeof...(xs);
}
static_assert(
    count_dep<LevelFormat, LevelFormat::Dense, LevelFormat::Compressed>() == 2);

template <auto... xs>
constexpr int count_auto() {
  return sizeof...(xs);
}
static_assert(
    count_auto<LevelFormat::Dense, LevelPropNonDefault::Nonunique, 1, -2>() ==
    4);

int g1 = 10;
int g2 = 20;
template <int&... rs>
int sum_ref() {
  return (0 + ... + rs);
}
int use_ref() { return sum_ref<g1, g2>(); }

constexpr int arr[3] = {1, 2, 3};
template <const int*... ps>
constexpr int count_ptr() {
  return sizeof...(ps);
}
static_assert(count_ptr<nullptr, arr>() == 2);

template <LevelPropNonDefault X>
struct PropTag {};
template <typename T, T X>
constexpr int match_dep_tag(PropTag<X>) {
  return 1;
}
template <typename T>
constexpr int match_dep_tag(...) {
  return 2;
}
static_assert(match_dep_tag<LevelPropNonDefault>(
                  PropTag<LevelPropNonDefault::Nonunique>{}) == 1);
static_assert(
    match_dep_tag<LevelFormat>(PropTag<LevelPropNonDefault::Nonunique>{}) == 2);

template <LevelFormat X>
struct FmtTag {};
template <LevelFormat X>
constexpr int match_spec_tag(FmtTag<X>) {
  return 1;
}
template <LevelPropNonDefault X>
constexpr int match_spec_tag(FmtTag<LevelFormat::Dense>) {
  return 2;
}
static_assert(
    match_spec_tag<LevelPropNonDefault::Nonunique>(FmtTag<LevelFormat::Dense>{}) ==
    2);

template <int*... ps>
constexpr int ptr_or_enum(int) {
  return 1;
}
template <LevelPropNonDefault... ps>
constexpr int ptr_or_enum(long) {
  return 2;
}
static_assert(ptr_or_enum<LevelPropNonDefault::Zero>(0) == 2);

template <int... xs>
constexpr int int_or_double(int) {
  return 1;
}
template <double... ds>
constexpr int int_or_double(long) {
  return 2;
}
static_assert(int_or_double<1.5>(0) == 2);
