// RUN: %cxx -std=c++26 -fsyntax-only %s

#include <meta>
#include <string>
#include <type_traits>
#include <vector>

using namespace std::meta;

consteval auto unchecked() { return access_context::unchecked(); }

struct Empty {};

struct Pair;
consteval {
  define_aggregate(^^Pair, {data_member_spec(^^int, {.name = "x"}),
                            data_member_spec(^^char, {.name = "y"})});
}
static_assert(Pair{1, 'a'}.x == 1 && Pair{1, 'a'}.y == 'a');
static_assert(std::is_aggregate_v<Pair>);
static_assert(nonstatic_data_members_of(^^Pair, unchecked()).size() == 2);
static_assert(identifier_of(nonstatic_data_members_of(^^Pair, unchecked())[1]) ==
              "y");
static_assert(is_public(nonstatic_data_members_of(^^Pair, unchecked())[0]));
static_assert(parent_of(nonstatic_data_members_of(^^Pair, unchecked())[0]) ==
              ^^Pair);
static_assert(&[:nonstatic_data_members_of(^^Pair, unchecked())[0]:] ==
              &Pair::x);

auto read(Pair pair) -> int { return pair.x + pair.y; }

struct Nothing;
consteval {
  if (define_aggregate(^^Nothing, {}) != ^^Nothing) throw 1;
}
static_assert(sizeof(Nothing) == 1 && std::is_empty_v<Nothing>);

union Number;
consteval {
  define_aggregate(^^Number, {data_member_spec(^^int, {.name = "i"}),
                              data_member_spec(^^double, {.name = "d"})});
}
static_assert(sizeof(Number) == sizeof(double));
constexpr Number number{.d = 1.0};
static_assert(number.d == 1.0);

struct Placeholders;
consteval {
  define_aggregate(^^Placeholders, {data_member_spec(^^int, {.name = "x"}),
                                    data_member_spec(^^int, {.name = "_"}),
                                    data_member_spec(^^long, {.name = "_"})});
}
static_assert(nonstatic_data_members_of(^^Placeholders, unchecked()).size() ==
              3);

struct Node;
consteval {
  define_aggregate(^^Node, {data_member_spec(^^Node*, {.name = "next"}),
                            data_member_spec(^^int, {.name = "value"})});
}
constexpr Node node{nullptr, 4};
static_assert(node.value == 4 && !node.next);

constexpr int referenced = 5;
struct Reference;
consteval {
  define_aggregate(^^Reference,
                   {data_member_spec(^^const int&, {.name = "r"})});
}
static_assert(Reference{referenced}.r == 5);
static_assert(sizeof(Reference) == sizeof(void*));

struct Bits;
consteval {
  define_aggregate(^^Bits,
                   {data_member_spec(^^int, {.name = "a", .bit_width = 3}),
                    data_member_spec(^^int, {.bit_width = 0}),
                    data_member_spec(^^int, {.name = "b", .bit_width = 2})});
}
static_assert(sizeof(Bits) == 2 * sizeof(int));
static_assert(nonstatic_data_members_of(^^Bits, unchecked()).size() == 2);
static_assert(bit_size_of(nonstatic_data_members_of(^^Bits, unchecked())[0]) ==
              3);
constexpr Bits bits{1, 2};
static_assert(bits.a == 1 && bits.b == 2);

struct Aligned;
consteval {
  define_aggregate(^^Aligned,
                   {data_member_spec(^^char, {.name = "c", .alignment = 16})});
}
static_assert(alignof(Aligned) == 16 && sizeof(Aligned) == 16);
static_assert(alignment_of(nonstatic_data_members_of(^^Aligned, unchecked())[0]) ==
              16);

struct Overlapping;
consteval {
  define_aggregate(
      ^^Overlapping,
      {data_member_spec(^^Empty, {.name = "e", .no_unique_address = true}),
       data_member_spec(^^int, {.name = "i"})});
}
static_assert(sizeof(Overlapping) == sizeof(int));

struct Distinct;
consteval {
  define_aggregate(^^Distinct, {data_member_spec(^^Empty, {.name = "e"}),
                                data_member_spec(^^int, {.name = "i"})});
}
static_assert(sizeof(Distinct) == 2 * sizeof(int));

struct Ordered;
consteval {
  define_aggregate(^^Ordered, {data_member_spec(^^char, {.name = "a"}),
                               data_member_spec(^^int, {.name = "b"}),
                               data_member_spec(^^char, {.name = "c"})});
}
static_assert(offset_of(^^Ordered::b).bytes == sizeof(int));
static_assert(offset_of(^^Ordered::c).bytes == 2 * sizeof(int));

template <class T>
struct Declared;
consteval {
  define_aggregate(^^Declared<int>, {data_member_spec(^^int, {.name = "v"})});
}
static_assert(Declared<int>{7}.v == 7);

template <class T>
struct Defined {
  T t;
  double d;
};
consteval {
  define_aggregate(^^Defined<char>, {data_member_spec(^^int, {.name = "i"})});
}
static_assert(Defined<char>{1}.i == 1);
static_assert(sizeof(Defined<char>) == sizeof(int));
static_assert(sizeof(Defined<int>) == 2 * sizeof(double));

template <class T>
struct Wrapped {
  T value;
};
struct Holder;
consteval {
  define_aggregate(^^Holder, {data_member_spec(^^Wrapped<int>, {.name = "w"})});
}
static_assert(Holder{{3}}.w.value == 3);

template <info R>
consteval void define_with_x() {
  define_aggregate(R, {data_member_spec(^^int, {.name = "x"})});
}
struct ViaTemplate;
consteval { define_with_x<^^ViaTemplate>(); }
static_assert(ViaTemplate{1}.x == 1);

namespace N {
struct Inner;
consteval {
  define_aggregate(^^Inner, {data_member_spec(^^int, {.name = "x"})});
}
struct Outer;
}  // namespace N
consteval { define_aggregate(^^N::Outer, {data_member_spec(^^int, {.name = "y"})}); }
static_assert(N::Inner{1}.x == 1 && N::Outer{2}.y == 2);

consteval {
  struct Local;
  consteval { define_aggregate(^^Local, {data_member_spec(^^int, {.name = "x"})}); }
  if (sizeof(Local) != sizeof(int)) throw 1;
}

consteval auto local_class_value() -> int {
  struct Local;
  consteval { define_aggregate(^^Local, {data_member_spec(^^int, {.name = "x"})}); }
  return Local{4}.x;
}
static_assert(local_class_value() == 4);

struct Late;
static_assert(!is_complete_type(^^Late));
consteval bool complete_late() {
  if (!is_complete_type(^^Late)) define_aggregate(^^Late, {});
  return is_complete_type(^^Late);
}
consteval {
  if (!complete_late()) throw 1;
}
static_assert(is_complete_type(^^Late));

struct Numbered;
consteval {
  std::vector<info> specs;
  for (int i = 0; i < 3; ++i)
    specs.push_back(
        data_member_spec(^^int, {.name = std::string("m") + char('0' + i)}));
  define_aggregate(^^Numbered, specs);
}
static_assert(Numbered{1, 2, 3}.m2 == 3);

struct Source {
  int x;
  double y;
};
struct Copy;
consteval {
  std::vector<info> specs;
  for (auto member : nonstatic_data_members_of(^^Source, unchecked()))
    specs.push_back(
        data_member_spec(type_of(member), {.name = identifier_of(member)}));
  define_aggregate(^^Copy, specs);
}
static_assert(Copy{1, 2.0}.y == 2.0);
constexpr Copy copied = Copy{3, 4.0};
static_assert(copied.x == 3);
