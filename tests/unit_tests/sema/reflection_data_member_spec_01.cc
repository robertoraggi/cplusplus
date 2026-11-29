// RUN: %cxx -std=c++26 -fsyntax-only %s

#include <meta>
#include <string>
#include <string_view>

using namespace std::meta;

enum Color : int { red };
enum class Small : unsigned char { a };
struct Incomplete;
using Int = int;
template <class T>
struct Wrapped {
  T value;
};

static_assert(is_data_member_spec(data_member_spec(^^int, {.name = "x"})));
static_assert(is_data_member_spec(data_member_spec(^^int, {.name = u8"x"})));
static_assert(is_data_member_spec(
    data_member_spec(^^int, {.name = std::string("abc")})));
static_assert(is_data_member_spec(
    data_member_spec(^^int, {.name = std::string_view("abc")})));
static_assert(is_data_member_spec(
    data_member_spec(^^int, {.name = std::u8string_view(u8"abc")})));
static_assert(is_data_member_spec(data_member_spec(^^int, {.name = "final"})));
static_assert(is_data_member_spec(data_member_spec(^^int, {.name = "import"})));
static_assert(is_data_member_spec(data_member_spec(^^int, {.name = "module"})));
static_assert(is_data_member_spec(data_member_spec(^^int, {.name = "_"})));
static_assert(is_data_member_spec(data_member_spec(^^int, {.name = "__x"})));
static_assert(!is_data_member_spec(^^int));

static_assert(is_data_member_spec(data_member_spec(^^int, {.bit_width = 3})));
static_assert(is_data_member_spec(data_member_spec(^^int, {.bit_width = 0})));
static_assert(is_data_member_spec(
    data_member_spec(^^const int, {.name = "x", .bit_width = 3})));
static_assert(is_data_member_spec(
    data_member_spec(^^Color, {.name = "x", .bit_width = 3})));
static_assert(is_data_member_spec(
    data_member_spec(^^Small, {.name = "x", .bit_width = 3})));
static_assert(is_data_member_spec(
    data_member_spec(^^bool, {.name = "x", .bit_width = 1})));
static_assert(is_data_member_spec(
    data_member_spec(^^char, {.name = "x", .bit_width = 64})));
static_assert(is_data_member_spec(
    data_member_spec(^^Int, {.name = "x", .bit_width = 3})));

static_assert(is_data_member_spec(
    data_member_spec(^^int, {.name = "x", .alignment = 4})));
static_assert(is_data_member_spec(
    data_member_spec(^^int, {.name = "x", .alignment = 16})));
static_assert(is_data_member_spec(data_member_spec(
    ^^char&, {.name = "x", .alignment = static_cast<int>(alignof(char*))})));
static_assert(is_data_member_spec(data_member_spec(
    ^^Wrapped<long>,
    {.name = "x", .alignment = static_cast<int>(alignof(long))})));

static_assert(is_data_member_spec(data_member_spec(^^int&&, {.name = "x"})));
static_assert(is_data_member_spec(data_member_spec(^^Incomplete, {.name = "x"})));
static_assert(is_data_member_spec(data_member_spec(^^int[], {.name = "x"})));
static_assert(is_data_member_spec(data_member_spec(
    ^^int, {.name = "x", .annotations = {reflect_constant(1)}})));

static_assert(type_of(data_member_spec(^^Int, {.name = "x"})) == ^^int);
static_assert(type_of(data_member_spec(^^const int, {.name = "x"})) ==
              ^^const int);
static_assert(identifier_of(data_member_spec(^^int, {.name = "abc"})) == "abc");
static_assert(identifier_of(data_member_spec(^^int, {.name = u8"abc"})) ==
              "abc");
static_assert(u8identifier_of(data_member_spec(^^int, {.name = "abc"})) ==
              u8"abc");
static_assert(has_identifier(data_member_spec(^^int, {.name = "abc"})));
static_assert(!has_identifier(data_member_spec(^^int, {.bit_width = 2})));
static_assert(!is_nonstatic_data_member(data_member_spec(^^int, {.name = "x"})));
static_assert(source_location_of(data_member_spec(^^int, {.name = "x"})).line() ==
              0);

static_assert(
    is_bit_field(data_member_spec(^^int, {.name = "x", .bit_width = 2})));
static_assert(!is_bit_field(data_member_spec(^^int, {.name = "x"})));
static_assert(
    bit_size_of(data_member_spec(^^int, {.name = "x", .bit_width = 2})) == 2);
static_assert(bit_size_of(data_member_spec(^^int, {.name = "x"})) ==
              8 * sizeof(int));
static_assert(size_of(data_member_spec(^^int, {.name = "x"})) == sizeof(int));
static_assert(size_of(data_member_spec(^^char&, {.name = "x"})) ==
              sizeof(char*));
static_assert(size_of(data_member_spec(^^Wrapped<short>, {.name = "x"})) ==
              sizeof(short));
static_assert(
    alignment_of(data_member_spec(^^int, {.name = "x", .alignment = 16})) ==
    16);
static_assert(alignment_of(data_member_spec(^^char, {.name = "x"})) == 1);
static_assert(alignment_of(data_member_spec(^^char&, {.name = "x"})) ==
              alignof(char*));

static_assert(data_member_spec(^^int, {.name = "x"}) ==
              data_member_spec(^^int, {.name = "x"}));
static_assert(data_member_spec(^^Int, {.name = "x"}) ==
              data_member_spec(^^int, {.name = "x"}));
static_assert(data_member_spec(^^int, {.name = u8"x"}) ==
              data_member_spec(^^int, {.name = "x"}));
static_assert(data_member_spec(^^int, {.name = "x"}) !=
              data_member_spec(^^int, {.name = "y"}));
static_assert(data_member_spec(^^int, {.name = "x"}) !=
              data_member_spec(^^long, {.name = "x"}));
static_assert(data_member_spec(^^int, {.name = "x"}) !=
              data_member_spec(^^int, {.name = "x", .alignment = 4}));
static_assert(data_member_spec(^^int, {.name = "x", .bit_width = 3}) !=
              data_member_spec(^^int, {.name = "x", .bit_width = 4}));
static_assert(data_member_spec(^^int, {.name = "x"}) !=
              data_member_spec(^^int, {.name = "x", .no_unique_address = true}));
static_assert(
    data_member_spec(^^int, {.name = "x", .annotations = {reflect_constant(1)}}) ==
    data_member_spec(^^int, {.name = "x", .annotations = {reflect_constant(1)}}));
static_assert(
    data_member_spec(^^int, {.name = "x", .annotations = {reflect_constant(1)}}) !=
    data_member_spec(^^int, {.name = "x", .annotations = {reflect_constant(2)}}));
static_assert(data_member_spec(^^int, {.name = "x"}) != ^^int);

template <info R>
struct Holder {
  static constexpr info value = R;
};

static_assert(Holder<data_member_spec(^^int, {.name = "x"})>::value ==
              data_member_spec(^^int, {.name = "x"}));
static_assert(
    std::is_same_v<Holder<data_member_spec(^^int, {.name = "x"})>,
                   Holder<data_member_spec(^^Int, {.name = "x"})>>);
static_assert(
    !std::is_same_v<Holder<data_member_spec(^^int, {.name = "x"})>,
                    Holder<data_member_spec(^^int, {.name = "y"})>>);
