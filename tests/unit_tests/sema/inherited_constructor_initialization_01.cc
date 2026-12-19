// RUN: %cxx -std=c++20 -verify -fsyntax-only %s

struct NoDefault {
  NoDefault() = delete;
  NoDefault(int);
};

struct Base {
  Base(int);
};

struct MemberWithoutDefault : Base {
  using Base::Base;
  NoDefault member;
};

static_assert(!__is_constructible(MemberWithoutDefault, int));

struct B1 {
  B1(int, ...);
};

struct B2 {
  B2(double);
};

struct D2 : B2 {
  using B2::B2;
  B1 b;
};

static_assert(!__is_constructible(D2, double));

D2 f(1.0);  // expected-error {{use of deleted function 'D2'}}

struct DeletedDestructor {
  ~DeletedDestructor() = delete;
};

struct DestructorMember : Base {
  using Base::Base;
  DeletedDestructor d;
};

static_assert(!__is_constructible(DestructorMember, int));

struct PrivateDefault {
 private:
  PrivateDefault();
};

struct PrivateMember : Base {
  using Base::Base;
  PrivateDefault p;
};

static_assert(!__is_constructible(PrivateMember, int));

struct VirtualOrigin : virtual Base {
  using Base::Base;
  NoDefault member;
};

static_assert(!__is_constructible(VirtualOrigin, int));

struct Deleted {
  Deleted(int) = delete;
};

struct InheritsDeleted : Deleted {
  using Deleted::Deleted;
};

static_assert(!__is_constructible(InheritsDeleted, int));

struct W {
  W(int) noexcept;
};

struct X : virtual W {
  using W::W;
  X() = delete;
};

struct Y : X {
  using X::X;
};

struct Z : Y, virtual W {
  using Y::Y;
};

static_assert(__is_constructible(Z, int));
static_assert(noexcept(Z(0)));
Z z(0);

struct ThrowingW {
  ThrowingW(int);
};

struct ThrowingX : virtual ThrowingW {
  using ThrowingW::ThrowingW;
  ThrowingX() = delete;
};

struct ThrowingY : ThrowingX {
  using ThrowingX::ThrowingX;
};

struct ThrowingZ : ThrowingY, virtual ThrowingW {
  using ThrowingY::ThrowingY;
};

static_assert(!noexcept(ThrowingZ(0)));

struct A {
  A(int);
};

struct B : A {
  using A::A;
};

struct V1 : virtual B {
  using B::B;
};

struct V2 : virtual B {
  using B::B;
};

struct D : V1, V2 {
  using V1::V1;
  using V2::V2;
};

D d(0);

struct IntermediateVirtual : virtual V1 {
  using V1::V1;
};

struct DerivedFromIntermediate : IntermediateVirtual {
  using IntermediateVirtual::IntermediateVirtual;
};

static_assert(__is_constructible(DerivedFromIntermediate, int));
DerivedFromIntermediate derivedFromIntermediate(0);

struct NotNominated : V1, V2 {
  using V1::V1;
};

static_assert(!__is_constructible(NotNominated, int));

struct M {
  M();
  M(int);
};

struct N : M {
  using M::M;
};

struct O : M {};

struct P : N, O {
  using N::N;
  using O::O;
};

P p(0);

struct V {
  V() = default;
  V(int);
};

struct Q {
  Q();
};

struct VQ : virtual V, Q {
  using V::V;
  VQ() = delete;
};

int bar();

struct BVQ : VQ {
  BVQ() : VQ(bar()) {}
};

struct CVQ : BVQ {};

void foo() { CVQ c; }
