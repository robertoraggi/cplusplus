// RUN: %cxx -std=c++26 -verify -fsyntax-only %s

#include <meta>
#include <string_view>

using namespace std::meta;

struct Incomplete;
constexpr int object = 0;
constexpr int array[2] = {1, 2};
void function();

static_assert(is_data_member_spec(data_member_spec(^^int, {.name = "1x"})));
// expected-error@-1 {{static assertion expression is not an integral constant expression}}
static_assert(is_data_member_spec(data_member_spec(^^int, {.name = "x y"})));
// expected-error@-1 {{static assertion expression is not an integral constant expression}}
static_assert(is_data_member_spec(data_member_spec(^^int, {.name = "x "})));
// expected-error@-1 {{static assertion expression is not an integral constant expression}}
static_assert(is_data_member_spec(data_member_spec(^^int, {.name = ""})));
// expected-error@-1 {{static assertion expression is not an integral constant expression}}
static_assert(is_data_member_spec(data_member_spec(^^int, {.name = "int"})));
// expected-error@-1 {{static assertion expression is not an integral constant expression}}
static_assert(is_data_member_spec(data_member_spec(^^int, {.name = "class"})));
// expected-error@-1 {{static assertion expression is not an integral constant expression}}
static_assert(is_data_member_spec(data_member_spec(^^int, {.name = "and"})));
// expected-error@-1 {{static assertion expression is not an integral constant expression}}
static_assert(is_data_member_spec(data_member_spec(^^int, {.name = "true"})));
// expected-error@-1 {{static assertion expression is not an integral constant expression}}
static_assert(is_data_member_spec(data_member_spec(^^int, {.name = "nullptr"})));
// expected-error@-1 {{static assertion expression is not an integral constant expression}}
static_assert(is_data_member_spec(data_member_spec(^^int, {.name = R"(\u03B1)"})));
// expected-error@-1 {{static assertion expression is not an integral constant expression}}
static_assert(is_data_member_spec(data_member_spec(^^int, {.name = "a\\\nb"})));
// expected-error@-1 {{static assertion expression is not an integral constant expression}}
static_assert(is_data_member_spec(data_member_spec(^^int, {.name = "+"})));
// expected-error@-1 {{static assertion expression is not an integral constant expression}}
static_assert(is_data_member_spec(data_member_spec(^^int, {.name = "12"})));
// expected-error@-1 {{static assertion expression is not an integral constant expression}}
static_assert(is_data_member_spec(data_member_spec(^^int, {.name = "a$b"})));
// expected-error@-1 {{static assertion expression is not an integral constant expression}}
static_assert(is_data_member_spec(data_member_spec(^^int, {.name = std::string_view("a\0b", 3)})));
// expected-error@-1 {{static assertion expression is not an integral constant expression}}
static_assert(is_data_member_spec(data_member_spec(^^int, {})));
// expected-error@-1 {{static assertion expression is not an integral constant expression}}
static_assert(is_data_member_spec(data_member_spec(^^int, {.bit_width = 3, .annotations = {reflect_constant(1)}})));
// expected-error@-1 {{static assertion expression is not an integral constant expression}}
static_assert(is_data_member_spec(data_member_spec(^^const int, {.bit_width = 3})));
// expected-error@-1 {{static assertion expression is not an integral constant expression}}
static_assert(is_data_member_spec(data_member_spec(^^volatile int, {.bit_width = 3})));
// expected-error@-1 {{static assertion expression is not an integral constant expression}}
static_assert(is_data_member_spec(data_member_spec(^^int, {.name = "x", .bit_width = 0})));
// expected-error@-1 {{static assertion expression is not an integral constant expression}}
static_assert(is_data_member_spec(data_member_spec(^^int, {.name = "x", .bit_width = -1})));
// expected-error@-1 {{static assertion expression is not an integral constant expression}}
static_assert(is_data_member_spec(data_member_spec(^^double, {.name = "x", .bit_width = 3})));
// expected-error@-1 {{static assertion expression is not an integral constant expression}}
static_assert(is_data_member_spec(data_member_spec(^^int&, {.name = "x", .bit_width = 3})));
// expected-error@-1 {{static assertion expression is not an integral constant expression}}
static_assert(is_data_member_spec(data_member_spec(^^int, {.name = "x", .alignment = 4, .bit_width = 3})));
// expected-error@-1 {{static assertion expression is not an integral constant expression}}
static_assert(is_data_member_spec(data_member_spec(^^int, {.name = "x", .bit_width = 3, .no_unique_address = true})));
// expected-error@-1 {{static assertion expression is not an integral constant expression}}
static_assert(is_data_member_spec(data_member_spec(^^int, {.name = "x", .alignment = 3})));
// expected-error@-1 {{static assertion expression is not an integral constant expression}}
static_assert(is_data_member_spec(data_member_spec(^^int, {.name = "x", .alignment = 0})));
// expected-error@-1 {{static assertion expression is not an integral constant expression}}
static_assert(is_data_member_spec(data_member_spec(^^int, {.name = "x", .alignment = -4})));
// expected-error@-1 {{static assertion expression is not an integral constant expression}}
static_assert(is_data_member_spec(data_member_spec(^^int, {.name = "x", .alignment = 2})));
// expected-error@-1 {{static assertion expression is not an integral constant expression}}
static_assert(is_data_member_spec(data_member_spec(^^Incomplete, {.name = "x", .alignment = 16})));
// expected-error@-1 {{static assertion expression is not an integral constant expression}}
static_assert(is_data_member_spec(data_member_spec(^^char&, {.name = "x", .alignment = 2})));
// expected-error@-1 {{static assertion expression is not an integral constant expression}}
static_assert(is_data_member_spec(data_member_spec(^^void, {.name = "x"})));
// expected-error@-1 {{static assertion expression is not an integral constant expression}}
static_assert(is_data_member_spec(data_member_spec(^^int(), {.name = "x"})));
// expected-error@-1 {{static assertion expression is not an integral constant expression}}
static_assert(is_data_member_spec(data_member_spec(^^object, {.name = "x"})));
// expected-error@-1 {{static assertion expression is not an integral constant expression}}
static_assert(is_data_member_spec(data_member_spec(reflect_constant(1), {.name = "x"})));
// expected-error@-1 {{static assertion expression is not an integral constant expression}}
static_assert(is_data_member_spec(data_member_spec(^^int, {.name = "x", .annotations = {^^int}})));
// expected-error@-1 {{static assertion expression is not an integral constant expression}}
static_assert(is_data_member_spec(data_member_spec(^^int, {.name = "x", .annotations = {^^array}})));
// expected-error@-1 {{static assertion expression is not an integral constant expression}}
static_assert(is_data_member_spec(data_member_spec(^^int, {.name = "x", .annotations = {^^function}})));
// expected-error@-1 {{static assertion expression is not an integral constant expression}}

static_assert(size_of(data_member_spec(^^int, {.name = "x", .bit_width = 2})) == 4);
// expected-error@-1 {{static assertion expression is not an integral constant expression}}
static_assert(alignment_of(data_member_spec(^^int, {.name = "x", .bit_width = 2})) == 4);
// expected-error@-1 {{static assertion expression is not an integral constant expression}}
static_assert(size_of(data_member_spec(^^Incomplete, {.name = "x"})) == 0);
// expected-error@-1 {{static assertion expression is not an integral constant expression}}
static_assert(offset_of(data_member_spec(^^int, {.name = "x"})).bytes == 0);
// expected-error@-1 {{static assertion expression is not an integral constant expression}}
static_assert(parent_of(data_member_spec(^^int, {.name = "x"})) == ^^::);
// expected-error@-1 {{static assertion expression is not an integral constant expression}}
static_assert(identifier_of(data_member_spec(^^int, {.bit_width = 2})).empty());
// expected-error@-1 {{static assertion expression is not an integral constant expression}}
