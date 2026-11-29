// RUN: %cxx -std=c++26 -verify -fsyntax-only %s
// expected-no-diagnostics

struct A {
  int v;
};
struct B {
  int v;
};

template <typename... Ts>
struct Members;

template <>
struct Members<> {
  int tag = 0;
  constexpr Members() = default;
};

template <typename T, typename... Rest>
struct Members<T, Rest...> : Members<Rest...> {
  using Base = Members<Rest...>;
  using Base::Base;
  constexpr Members() = default;
  constexpr Members(T x) { this->tag = x.v; }
};

template <typename... Ts>
struct Union : Members<Ts...> {
  using Base = Members<Ts...>;
  using Base::Base;
  constexpr Union() = default;
};

struct Anchor : Union<A, B> {
  using ParentTy = Union<A, B>;
  using ParentTy::Union;
  constexpr Anchor(ParentTy p = ParentTy()) : ParentTy(p) {}
};

struct State {
  Anchor anchor;
  constexpr State(Anchor a) : anchor(a) {}
};

constexpr State fromA(A{11});
constexpr State fromB(B{22});
static_assert(fromA.anchor.tag == 11);
static_assert(fromB.anchor.tag == 22);

template <typename T>
struct TemplatedBase {
  T value;
  constexpr TemplatedBase(T v) : value(v) {}
};

template <typename T>
struct TemplatedDerived : TemplatedBase<T> {
  using Alias = TemplatedBase<T>;
  using Alias::TemplatedBase;
};

constexpr TemplatedDerived<int> td(42);
static_assert(td.value == 42);

struct PlainBase {
  using Self = PlainBase;
  int x;
  constexpr PlainBase(int v) : x(v) {}
};

struct DecltypeDerived : PlainBase {
  using decltype(PlainBase(0))::PlainBase;
};

constexpr DecltypeDerived dtd(7);
static_assert(dtd.x == 7);

struct GrandBase {
  int g = 1;
  constexpr GrandBase() = default;
  constexpr GrandBase(int v) : g(v) {}
};

struct MidBase : GrandBase {};

struct UsesGrandBaseName : MidBase {
  using MidBase::GrandBase;
  GrandBase member{};
};

static_assert(UsesGrandBaseName{}.member.g == 1);
