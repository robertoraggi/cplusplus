// RUN: %cxx -std=c++26 -verify -fsyntax-only %s

#include <meta>

using namespace std::meta;

struct Complete {};
consteval { define_aggregate(^^Complete, {}); }  // expected-error {{the expression corresponding to a consteval-block-declaration is not a constant expression}}

struct Twice;
consteval { define_aggregate(^^Twice, {}); define_aggregate(^^Twice, {}); }  // expected-error {{the expression corresponding to a consteval-block-declaration is not a constant expression}}

consteval { define_aggregate(^^int, {}); }  // expected-error {{the expression corresponding to a consteval-block-declaration is not a constant expression}}

enum Opaque : int;
consteval { define_aggregate(^^Opaque, {}); }  // expected-error {{the expression corresponding to a consteval-block-declaration is not a constant expression}}

struct DuplicateName;
consteval { define_aggregate(^^DuplicateName, {data_member_spec(^^int, {.name = "x"}), data_member_spec(^^int, {.name = "x"})}); }  // expected-error {{the expression corresponding to a consteval-block-declaration is not a constant expression}}

struct Incomplete;
struct IncompleteMember;
consteval { define_aggregate(^^IncompleteMember, {data_member_spec(^^Incomplete, {.name = "x"})}); }  // expected-error {{the expression corresponding to a consteval-block-declaration is not a constant expression}}

struct SelfMember;
consteval { define_aggregate(^^SelfMember, {data_member_spec(^^SelfMember, {.name = "x"})}); }  // expected-error {{the expression corresponding to a consteval-block-declaration is not a constant expression}}

template <class T>
struct Defined {
  T t;
};
Defined<char> instance;
consteval { define_aggregate(^^Defined<char>, {}); }  // expected-error {{the expression corresponding to a consteval-block-declaration is not a constant expression}}

struct Enclosing {
  consteval { define_aggregate(^^Enclosing, {}); }  // expected-error {{consteval-block-declaration producing an injected declaration for 'Enclosing' is enclosed by a scope associated with it}}
};

struct OutsideBlock;
static_assert(define_aggregate(^^OutsideBlock, {}) == ^^OutsideBlock);  // expected-error {{static assertion expression is not an integral constant expression}}
