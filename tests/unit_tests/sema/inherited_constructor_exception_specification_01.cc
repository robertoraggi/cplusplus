// RUN: %cxx -std=c++20 -verify -fsyntax-only %s

// expected-no-diagnostics

struct ThrowingDefault {
  ThrowingDefault() noexcept(false);
  ThrowingDefault(int) noexcept;
};

struct MemberOfBaseType : ThrowingDefault {
  using ThrowingDefault::ThrowingDefault;
  ThrowingDefault member;
};

static_assert(!noexcept(MemberOfBaseType(1)));

struct OnlyBase : ThrowingDefault {
  using ThrowingDefault::ThrowingDefault;
};

static_assert(noexcept(OnlyBase(1)));

struct ThrowingInherited {
  ThrowingInherited() noexcept;
  ThrowingInherited(int) noexcept(false);
};

struct InheritsThrowing : ThrowingInherited {
  using ThrowingInherited::ThrowingInherited;
};

static_assert(!noexcept(InheritsThrowing(1)));

struct VirtualBase : virtual ThrowingDefault {
  using ThrowingDefault::ThrowingDefault;
};

struct IndirectVirtualBase : VirtualBase {
  using VirtualBase::VirtualBase;
};

static_assert(noexcept(IndirectVirtualBase(1)));

struct MemberOfVirtualBaseType : VirtualBase {
  using VirtualBase::VirtualBase;
  ThrowingDefault member;
};

static_assert(!noexcept(MemberOfVirtualBaseType(1)));
