// Copyright (c) 2026 Roberto Raggi <roberto.raggi@gmail.com>
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#pragma once

#include <cxx/ast_fwd.h>
#include <cxx/const_int.h>
#include <cxx/cxx_fwd.h>
#include <cxx/literals_fwd.h>
#include <cxx/source_location.h>
#include <cxx/symbols_fwd.h>
#include <cxx/types_fwd.h>
#include <cxx/util.h>

#include <cstdint>
#include <functional>
#include <iterator>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <unordered_map>
#include <variant>
#include <vector>

namespace cxx {
class TypeTraits;
class Identifier;
class Meta;
class DataMemberDescription;
class InitializerList;
class ConstComplex;
class ConstObject;
class ConstAddress;
class ConstStorage;
class ConstLabelAddress;

enum class ConstantEvaluationKind : std::uint8_t {
  kNone,
  kManifestlyConstantEvaluated,
  kImmediateInvocation,
};

struct DefaultInitializerContext {
  SourceLocation location;
  ScopeSymbol* scope = nullptr;
  Symbol* entity = nullptr;
};

struct IndeterminateValue {
  auto operator==(const IndeterminateValue&) const -> bool = default;
};

struct OutOfLifetimeValue {
  [[nodiscard]] auto operator==(const OutOfLifetimeValue&) const
      -> bool = default;
};

struct ConstFloat16 {
  std::uint16_t bits = 0;

  [[nodiscard]] auto value() const -> float;
  auto operator==(const ConstFloat16&) const -> bool = default;
};

using ConstValue =
    std::variant<ConstInt, const StringLiteral*, float, double, long double,
                 std::shared_ptr<Meta>, std::shared_ptr<InitializerList>,
                 std::shared_ptr<ConstObject>, std::shared_ptr<ConstAddress>,
                 std::shared_ptr<ConstLabelAddress>,
                 std::shared_ptr<ConstComplex>, ConstFloat16,
                 IndeterminateValue, OutOfLifetimeValue>;

class InitializerList {
 public:
  using Element = std::tuple<ConstValue, const Type*>;
  using Elements = StableVector<Element>;

  InitializerList() = default;

  explicit InitializerList(std::vector<Element> elements)
      : elements_(std::make_move_iterator(elements.begin()),
                  std::make_move_iterator(elements.end())),
        size_(elements_.size()) {}

  InitializerList(std::vector<Element> elements, std::size_t size,
                  Element filler);

  [[nodiscard]] auto size() const -> std::size_t { return size_; }

  [[nodiscard]] auto initializedElements() const -> const Elements& {
    return elements_;
  }

  [[nodiscard]] auto hasFiller() const -> bool {
    return elements_.size() < size_;
  }

  [[nodiscard]] auto filler() const -> const Element& { return filler_; }

  [[nodiscard]] auto element(std::size_t index) const -> const Element&;

  [[nodiscard]] auto mutableElement(std::size_t index) -> Element&;

  [[nodiscard]] auto distinctElement(std::size_t index) -> const Element&;

  [[nodiscard]] auto mutableInitializedElements() -> Elements& {
    return elements_;
  }

  void append(ConstValue value, const Type* type);

  void setSize(std::size_t size);

  void setFiller(Element filler);

 private:
  [[nodiscard]] auto takeNextFillerElement() -> Element;

  Elements elements_;
  std::map<std::size_t, Element> designatedFillerElements_;
  std::size_t size_ = 0;
  Element filler_;
};

[[nodiscard]] auto cloneValue(const ConstValue& value) -> ConstValue;

[[nodiscard]] auto cloneValue(const ConstValue& value,
                              const std::function<void(ConstValue&)>& transform)
    -> ConstValue;

[[nodiscard]] auto hasObjectIdentity(const ConstValue& value) -> bool;

class ConstComplex {
 public:
  ConstComplex() = default;

  ConstComplex(ConstValue real, ConstValue imag)
      : real_(std::move(real)), imag_(std::move(imag)) {}

  [[nodiscard]] auto real() const -> const ConstValue& { return real_; }
  [[nodiscard]] auto imag() const -> const ConstValue& { return imag_; }
  [[nodiscard]] auto real() -> ConstValue& { return real_; }
  [[nodiscard]] auto imag() -> ConstValue& { return imag_; }

  void setReal(ConstValue value) { real_ = std::move(value); }
  void setImag(ConstValue value) { imag_ = std::move(value); }

 private:
  ConstValue real_;
  ConstValue imag_;
};

class ConstObject {
 public:
  struct Member {
    const Symbol* symbol = nullptr;
    ConstValue value;
  };

  using Members = StableVector<Member>;

  ConstObject() = default;

  explicit ConstObject(const Type* type) : type_(type) {}

  ConstObject(const Type* type, Members members)
      : type_(type), members_(std::move(members)) {}

  [[nodiscard]] static auto makeConstexprUnknown(const Type* type)
      -> std::shared_ptr<ConstObject>;

  [[nodiscard]] auto type() const -> const Type* { return type_; }

  [[nodiscard]] auto isConstexprUnknown() const -> bool {
    return constexprUnknown_;
  }

  void setConstexprUnknown(bool constexprUnknown) {
    constexprUnknown_ = constexprUnknown;
  }

  [[nodiscard]] auto lifetimeEnded() const -> bool { return lifetimeEnded_; }
  void setLifetimeEnded(bool ended) { lifetimeEnded_ = ended; }

  void setType(const Type* type) { type_ = type; }

  [[nodiscard]] auto members() const -> const Members& { return members_; }

  [[nodiscard]] auto mutableMembers() -> Members& {
    forgetMemberPositions();
    return members_;
  }

  [[nodiscard]] auto directMember(const Symbol* symbol) const -> const Member*;

  [[nodiscard]] auto transparentMemberPositions() const
      -> const std::vector<std::size_t>&;

  [[nodiscard]] auto isUnion() const -> bool;

  auto addMember(const Symbol* symbol, ConstValue value) -> ConstValue*;

  void setMember(const Symbol* symbol, ConstValue value);

  [[nodiscard]] auto subobject(const Symbol* symbol) const -> const ConstValue*;

  [[nodiscard]] auto subobjectPath(const Symbol* symbol) const
      -> std::optional<std::vector<Symbol*>>;

  [[nodiscard]] auto mutableSubobject(const Symbol* symbol) -> ConstValue*;

  [[nodiscard]] auto operator==(const ConstObject& other) const -> bool;

 private:
  [[nodiscard]] auto enclosingSubobject(const Symbol* symbol) -> ConstObject*;

  void forgetMemberPositions();
  void positionMembers() const;

  const Type* type_ = nullptr;
  Members members_;
  mutable std::unordered_map<const Symbol*, std::size_t> memberPositions_;
  mutable std::vector<std::size_t> transparentMemberPositions_;
  mutable std::size_t positionedMemberCount_ = 0;
  bool constexprUnknown_ = false;
  bool lifetimeEnded_ = false;
};

class ConstStorage {
 public:
  ConstStorage() = default;
  ConstStorage(const Type* type, ConstValue value)
      : type_(type), value_(std::move(value)) {}

  [[nodiscard]] auto type() const -> const Type* { return type_; }
  [[nodiscard]] auto value() const -> const ConstValue& { return value_; }
  [[nodiscard]] auto value() -> ConstValue& { return value_; }
  [[nodiscard]] auto lifetimeEnded() const -> bool { return lifetimeEnded_; }

  void setType(const Type* type) { type_ = type; }
  void setValue(ConstValue value) { value_ = std::move(value); }
  void setLifetimeEnded(bool ended) { lifetimeEnded_ = ended; }

  [[nodiscard]] auto backingArray() const
      -> const std::shared_ptr<ConstStorage>& {
    return backingArray_;
  }
  void setBackingArray(std::shared_ptr<ConstStorage> array) {
    backingArray_ = std::move(array);
  }

 private:
  const Type* type_ = nullptr;
  ConstValue value_;
  std::shared_ptr<ConstStorage> backingArray_;
  bool lifetimeEnded_ = false;
};

class Meta {
 public:
  struct ConstExpr {
    const Type* type = nullptr;
    ConstValue value;
  };

  struct Parameter {
    const FunctionSymbol* function = nullptr;
    std::uint32_t index = 0;

    [[nodiscard]] auto operator==(const Parameter&) const -> bool = default;
  };

  std::variant<const Type*, const Symbol*, ConstExpr, Parameter,
               std::shared_ptr<ConstAddress>,
               std::shared_ptr<DataMemberDescription>>
      value;
};

class DataMemberDescription {
 public:
  const Type* type = nullptr;
  const Identifier* name = nullptr;
  std::optional<int> alignment;
  std::optional<int> bitWidth;
  bool noUniqueAddress = false;
  std::vector<Meta> annotations;
};

class ConstAddress {
 public:
  using Subobject = std::variant<Symbol*, std::size_t>;

  ConstAddress() = default;

  [[nodiscard]] static auto memberPointer(Symbol* symbol,
                                          std::intmax_t adjustment)
      -> std::shared_ptr<ConstAddress>;

  explicit ConstAddress(Symbol* symbol, std::intmax_t offset = 0);

  explicit ConstAddress(const StringLiteral* string, std::intmax_t offset = 0)
      : string_(string), offset_(offset) {}

  ConstAddress(std::shared_ptr<ConstObject> owner, Symbol* symbol,
               std::intmax_t offset = 0)
      : symbol_(symbol), owner_(std::move(owner)), offset_(offset) {}

  explicit ConstAddress(const Type* typeInfoFor) : typeInfoFor_(typeInfoFor) {}

  [[nodiscard]] auto symbol() const -> Symbol* { return symbol_; }
  [[nodiscard]] auto typeInfoFor() const -> const Type* { return typeInfoFor_; }
  [[nodiscard]] auto owner() const -> const std::shared_ptr<ConstObject>& {
    return owner_;
  }
  [[nodiscard]] auto stringLiteral() const -> const StringLiteral* {
    return string_;
  }
  [[nodiscard]] auto offset() const -> std::intmax_t { return offset_; }
  [[nodiscard]] auto storage() const -> const std::shared_ptr<ConstStorage>& {
    return storage_;
  }
  [[nodiscard]] auto arrayType() const -> const Type* { return arrayType_; }
  [[nodiscard]] auto elementType() const -> const Type* { return elementType_; }
  [[nodiscard]] auto subobjectPath() const -> const std::vector<Subobject>& {
    return subobjectPath_;
  }
  [[nodiscard]] auto memberAdjustment() const -> std::intmax_t {
    return memberAdjustment_;
  }
  [[nodiscard]] auto classDisplacement() const -> std::intmax_t {
    return classDisplacement_;
  }
  [[nodiscard]] auto root() const -> Symbol* { return root_; }
  [[nodiscard]] auto displacement() const -> std::intmax_t {
    return displacement_;
  }

  [[nodiscard]] auto sameTarget(const ConstAddress& other) const -> bool;
  [[nodiscard]] auto sameContainingObject(const ConstAddress& other) const
      -> bool;
  [[nodiscard]] auto sameArray(const ConstAddress& other) const -> bool;
  [[nodiscard]] auto sameLocation(const ConstAddress& other) const -> bool;
  [[nodiscard]] auto sameObject(const ConstAddress& other) const -> bool;
  [[nodiscard]] auto objectType(const TypeTraits& traits) const -> const Type*;
  [[nodiscard]] auto objectHash() const -> std::size_t;
  [[nodiscard]] auto designatedType() const -> const Type*;
  [[nodiscard]] auto lifetimeEnded() const -> bool;
  [[nodiscard]] auto isNull() const -> bool;

  [[nodiscard]] auto denotesWholeOwner() const -> bool {
    return owner_ && !symbol_;
  }

  void setSymbol(Symbol* symbol) { symbol_ = symbol; }
  void setOwner(std::shared_ptr<ConstObject> owner) {
    owner_ = std::move(owner);
  }
  void setStringLiteral(const StringLiteral* string) { string_ = string; }
  void setTypeInfoFor(const Type* type) { typeInfoFor_ = type; }
  void setOffset(std::intmax_t offset) { offset_ = offset; }
  void setStorage(std::shared_ptr<ConstStorage> storage) {
    storage_ = std::move(storage);
  }
  void setArrayType(const Type* type) { arrayType_ = type; }
  void setElementType(const Type* type) { elementType_ = type; }
  void setSubobjectPath(std::vector<Subobject> path) {
    subobjectPath_ = std::move(path);
  }
  void setMemberAdjustment(std::intmax_t adjustment) {
    memberAdjustment_ = adjustment;
  }
  void setClassDisplacement(std::intmax_t displacement) {
    classDisplacement_ = displacement;
  }
  void setRoot(Symbol* root) { root_ = root; }
  void setDisplacement(std::intmax_t displacement) {
    displacement_ = displacement;
  }

 private:
  Symbol* symbol_ = nullptr;
  std::shared_ptr<ConstObject> owner_;
  const StringLiteral* string_ = nullptr;
  const Type* typeInfoFor_ = nullptr;
  std::intmax_t offset_ = 0;
  Symbol* root_ = nullptr;
  std::intmax_t displacement_ = 0;
  std::shared_ptr<ConstStorage> storage_;
  const Type* arrayType_ = nullptr;
  const Type* elementType_ = nullptr;
  std::vector<Subobject> subobjectPath_;
  std::intmax_t memberAdjustment_ = 0;
  std::intmax_t classDisplacement_ = 0;
};

class ConstLabelAddress {
 public:
  ConstLabelAddress() = default;

  explicit ConstLabelAddress(std::string name) : name_(std::move(name)) {}

  [[nodiscard]] auto name() const -> const std::string& { return name_; }

  void setName(std::string name) { name_ = std::move(name); }

 private:
  std::string name_;
};

[[nodiscard]] auto isFullyInitialized(const ConstValue& value) -> bool;

[[nodiscard]] auto isImmediateObject(const ConstValue& value) -> bool;

[[nodiscard]] auto declaresImmediateObject(VariableSymbol* variable) -> bool;

[[nodiscard]] auto equivalent_values(const ConstValue& lhs,
                                     const ConstValue& rhs) -> bool;

[[nodiscard]] auto hash_value(const ConstValue& value)
    -> std::optional<std::size_t>;

[[nodiscard]] auto asConstexprUnknownObject(const ConstValue& value)
    -> std::shared_ptr<ConstObject>;

}  // namespace cxx
