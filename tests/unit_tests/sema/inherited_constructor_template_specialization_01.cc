// RUN: %cxx -std=c++26 -verify -fsyntax-only %s
// expected-no-diagnostics

#include <type_traits>

struct Storage {
  int id;
};

struct Attr {
  const Storage* impl = nullptr;
  constexpr Attr() = default;
  constexpr Attr(const Storage* p) : impl(p) {}
  constexpr const Storage* getImpl() const { return impl; }
};

template <typename Concrete, typename ValueT>
struct Interface : ValueT {
  int via = 0;

  template <typename T>
  struct Trait {};

  constexpr explicit Interface(ValueT v = ValueT()) : ValueT(v), via(1) {}

  template <typename T,
            std::enable_if_t<std::is_base_of_v<Trait<T>, T>>* = nullptr>
  constexpr Interface(T t) : ValueT(t), via(2) {}
};

template <typename Concrete>
struct AttrInterface : Interface<Concrete, Attr> {
  using Base = Interface<Concrete, Attr>;
  using Base::Base;
};

struct LayoutInterface : AttrInterface<LayoutInterface> {
  using AttrInterface<LayoutInterface>::AttrInterface;
};

struct MapAttr : Attr, LayoutInterface::Trait<MapAttr> {
  using Attr::Attr;
};

constexpr Storage st{7};
constexpr MapAttr ma{&st};
constexpr LayoutInterface fromMap(ma);
static_assert(fromMap.via == 2);

constexpr Attr baseAttr{&st};
constexpr LayoutInterface fromImpl(baseAttr.getImpl());
static_assert(fromImpl.via == 1);
static_assert(fromImpl.getImpl() == &st);

struct BaseObj {};
struct DerivedObj : BaseObj {};

struct DirectTarget {
  int via = 0;
  template <typename T,
            std::enable_if_t<std::is_same_v<T, BaseObj*>>* = nullptr>
  constexpr DirectTarget(T) : via(1) {}
};

struct InheritedTarget : DirectTarget {
  using DirectTarget::DirectTarget;
};

constexpr BaseObj bo{};
constexpr DirectTarget dt(const_cast<BaseObj*>(&bo));
constexpr InheritedTarget it(const_cast<BaseObj*>(&bo));
static_assert(dt.via == 1);
static_assert(it.via == 1);
static_assert(std::is_constructible_v<DirectTarget, BaseObj*>);
static_assert(!std::is_constructible_v<DirectTarget, DerivedObj*>);
static_assert(std::is_convertible_v<BaseObj*, DirectTarget>);
static_assert(!std::is_convertible_v<DerivedObj*, DirectTarget>);
static_assert(std::is_constructible_v<InheritedTarget, BaseObj*>);
static_assert(!std::is_constructible_v<InheritedTarget, DerivedObj*>);
static_assert(std::is_convertible_v<BaseObj*, InheritedTarget>);
static_assert(!std::is_convertible_v<DerivedObj*, InheritedTarget>);

struct ExactIntConv {
  template <typename T, std::enable_if_t<std::is_same_v<T, int>>* = nullptr>
  constexpr operator T() const {
    return 42;
  }
};

constexpr ExactIntConv conv{};
constexpr int convInt = conv;
static_assert(convInt == 42);
static_assert(std::is_convertible_v<ExactIntConv, int>);
static_assert(!std::is_convertible_v<ExactIntConv, long>);

struct BaseTemplateCtor {
  int via = 0;
  template <typename T>
  constexpr BaseTemplateCtor(T) : via(1) {}
};

struct BaseExactCtor {
  int via = 0;
  constexpr BaseExactCtor(double) : via(2) {}
};

struct CombinedDerived : BaseTemplateCtor, BaseExactCtor {
  using BaseTemplateCtor::BaseTemplateCtor;
  using BaseExactCtor::BaseExactCtor;
  constexpr CombinedDerived() : BaseTemplateCtor(0), BaseExactCtor(0.0) {}
};

struct InheritedPriorityBase {
  int via = 0;
  template <typename T>
  constexpr InheritedPriorityBase(T) : via(1) {}
};

struct InheritedPriorityMid : InheritedPriorityBase {
  using InheritedPriorityBase::InheritedPriorityBase;
};

struct InheritedPriorityDerived : InheritedPriorityMid {
  using InheritedPriorityMid::InheritedPriorityMid;
  constexpr InheritedPriorityDerived(int)
      : InheritedPriorityMid(0) {
    via = 3;
  }
};

constexpr InheritedPriorityMid midFirst(1);
static_assert(midFirst.via == 1);
constexpr InheritedPriorityDerived derivedInt(1);
static_assert(derivedInt.via == 3);
constexpr InheritedPriorityDerived derivedDouble(1.5);
static_assert(derivedDouble.via == 1);
