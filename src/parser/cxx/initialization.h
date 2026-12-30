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
#include <cxx/source_location.h>
#include <cxx/symbols_fwd.h>
#include <cxx/type_traits.h>
#include <cxx/types_fwd.h>

#include <optional>
#include <string>
#include <vector>

namespace cxx {

[[nodiscard]] auto makeDefaultInitializer(TranslationUnit* unit,
                                          ExpressionAST* expression,
                                          DefaultInitializerContext context)
    -> ExpressionAST*;

[[nodiscard]] auto makeClassConstruction(TranslationUnit* unit,
                                         const Type* type,
                                         FunctionSymbol* constructor,
                                         ExpressionAST* initializer)
    -> BracedTypeConstructionAST*;

class Arena;
class Control;
class TranslationUnit;
class TypeChecker;

enum class InitializationKind {
  kCopyInitialization,
  kDirectInitialization,
  kCopyListInitialization,
  kDirectListInitialization,
};

[[nodiscard]] constexpr auto isDirectInitialization(InitializationKind kind)
    -> bool {
  return kind == InitializationKind::kDirectInitialization ||
         kind == InitializationKind::kDirectListInitialization;
}

[[nodiscard]] constexpr auto isListInitialization(InitializationKind kind)
    -> bool {
  return kind == InitializationKind::kCopyListInitialization ||
         kind == InitializationKind::kDirectListInitialization;
}

[[nodiscard]] constexpr auto asListInitialization(InitializationKind kind)
    -> InitializationKind {
  return isDirectInitialization(kind)
             ? InitializationKind::kDirectListInitialization
             : InitializationKind::kCopyListInitialization;
}

enum class ArrayCopyPolicy {
  kBracedInitializerOnly,
  kElementwiseCopyAllowed,
};

class InitializedEntity {
 public:
  [[nodiscard]] static auto variable(const Type* type, Symbol* symbol,
                                     SourceLocation location)
      -> InitializedEntity;

  [[nodiscard]] static auto member(const Type* type, Symbol* symbol,
                                   SourceLocation location)
      -> InitializedEntity;

  [[nodiscard]] static auto baseClass(const Type* type,
                                      ClassSymbol* objectClass,
                                      SourceLocation location)
      -> InitializedEntity;

  [[nodiscard]] static auto parameter(const Type* type, Symbol* symbol,
                                      SourceLocation location)
      -> InitializedEntity;

  [[nodiscard]] static auto arrayElement(const Type* type,
                                         SourceLocation location)
      -> InitializedEntity;

  [[nodiscard]] static auto returnObject(const Type* type,
                                         SourceLocation location)
      -> InitializedEntity;

  [[nodiscard]] static auto exceptionObject(const Type* type,
                                            SourceLocation location)
      -> InitializedEntity;

  [[nodiscard]] static auto temporary(const Type* type, SourceLocation location)
      -> InitializedEntity;

  [[nodiscard]] static auto delegating(const Type* type,
                                       SourceLocation location)
      -> InitializedEntity;

  [[nodiscard]] auto arrayCopyPolicy() const -> ArrayCopyPolicy {
    return arrayCopyPolicy_;
  }
  void setArrayCopyPolicy(ArrayCopyPolicy policy) { arrayCopyPolicy_ = policy; }

  [[nodiscard]] auto type() const -> const Type* { return type_; }
  [[nodiscard]] auto location() const -> SourceLocation { return location_; }
  [[nodiscard]] auto objectClass() const -> ClassSymbol* {
    return objectClass_;
  }

  [[nodiscard]] auto description() const -> std::string;

  [[nodiscard]] auto isPotentiallyOverlapping() const -> bool;
  [[nodiscard]] auto isDelegating() const -> bool {
    return kind_ == Kind::kDelegating;
  }

 private:
  enum class Kind {
    kVariable,
    kParameter,
    kMember,
    kBaseClass,
    kArrayElement,
    kReturnObject,
    kExceptionObject,
    kTemporary,
    kDelegating,
  };

  InitializedEntity(Kind kind, const Type* type, SourceLocation location,
                    Symbol* symbol = nullptr)
      : kind_(kind), type_(type), symbol_(symbol), location_(location) {}

  Kind kind_ = Kind::kTemporary;
  ArrayCopyPolicy arrayCopyPolicy_ = ArrayCopyPolicy::kBracedInitializerOnly;
  const Type* type_ = nullptr;
  Symbol* symbol_ = nullptr;
  ClassSymbol* objectClass_ = nullptr;
  SourceLocation location_;
};

enum class InitializerForm {
  kNone,
  kExpression,
  kEqual,
  kParen,
  kList,
};

class Initializer {
 public:
  Initializer() = default;
  explicit Initializer(ExpressionAST* node);
  explicit Initializer(NewInitializerAST* node);

  [[nodiscard]] auto form() const -> InitializerForm;

  [[nodiscard]] auto clause() const -> ExpressionAST*;

  [[nodiscard]] auto bracedInitList() const -> BracedInitListAST*;

  [[nodiscard]] auto initializationKind() const -> InitializationKind;

  [[nodiscard]] auto singleExpression() const -> ExpressionAST*;

  [[nodiscard]] auto arguments() const -> std::vector<ExpressionAST*>;

  [[nodiscard]] auto expressionList() const -> List<ExpressionAST*>*;

 private:
  [[nodiscard]] auto unwrapEqual() const -> ExpressionAST*;

  AST* node_ = nullptr;
};

[[nodiscard]] auto initializerListSlot(Arena* arena, ExpressionAST* initializer)
    -> List<ExpressionAST*>**;

[[nodiscard]] auto memInitializerClause(Arena* arena,
                                        MemInitializerAST* memInitializer)
    -> ExpressionAST*;

[[nodiscard]] auto memInitializerListSlot(MemInitializerAST* memInitializer)
    -> List<ExpressionAST*>**;

[[nodiscard]] auto memInitializerArgumentSlots(
    MemInitializerAST* memInitializer) -> std::vector<ExpressionAST**>;

[[nodiscard]] auto memInitializerId(MemInitializerAST* memInitializer)
    -> UnqualifiedIdAST*;

[[nodiscard]] auto constantExpressionTarget(ExpressionAST*& initializer)
    -> ExpressionAST**;

[[nodiscard]] auto materializedTemporaryInitializer(const TypeTraits& traits,
                                                    ExpressionAST*& initializer)
    -> ExpressionAST**;

[[nodiscard]] auto isWholeArrayCopy(const TypeTraits& traits,
                                    ExpressionAST* expression,
                                    const Type* arrayType) -> bool;

struct InitContext {
  TypeChecker& checker;
  TranslationUnit* unit;
  Control* control;
  TypeTraits traits;

  explicit InitContext(TypeChecker& checker);

  [[nodiscard]] auto isCxx() const -> bool;

  void error(SourceLocation loc, std::string message);
  void warning(SourceLocation loc, std::string message);

  [[nodiscard]] auto isTargetTypeUnresolved(const Type* type) const -> bool;
};

struct AggregateInitializerElement {
  std::size_t index = 0;
  Symbol* element = nullptr;
  const Type* type = nullptr;
  ExpressionAST* initializer = nullptr;
  bool elided = false;
};

struct AggregateInitializerPlan {
  std::vector<Symbol*> elements;
  std::vector<AggregateInitializerElement> initializedElements;
  const Type* arrayElementType = nullptr;
  std::optional<std::size_t> elementCount = 0;
  bool isUnion = false;
  bool isVector = false;
  bool valid = true;
};

[[nodiscard]] auto initializingPrvalue(const TypeTraits& traits,
                                       const Type* type,
                                       List<ExpressionAST*>* arguments)
    -> ExpressionAST*;

[[nodiscard]] auto listInitializedElement(const TypeTraits& traits,
                                          ExpressionAST* initializer)
    -> ExpressionAST*;

[[nodiscard]] auto materializedTemporaries(const TypeTraits& traits,
                                           ExpressionAST* initializer)
    -> std::vector<ExpressionAST*>;

struct LifetimeExtendedObjects {
  std::vector<ExpressionAST*> temporaries;
  std::vector<List<ExpressionAST*>*> backingArrays;
};

[[nodiscard]] auto lifetimeExtendedObjects(const TypeTraits& traits,
                                           ExpressionAST* initializer)
    -> LifetimeExtendedObjects;

struct StringLiteralInitialization {
  StringLiteralExpressionAST* literal = nullptr;
  const Type* destinationElementType = nullptr;
  const Type* sourceElementType = nullptr;
  std::size_t elementCount = 0;
  std::size_t minimumElements = 0;
  std::size_t availableElements = 0;
  bool bounded = false;
  bool compatible = false;

  [[nodiscard]] auto tooLong() const -> bool {
    return compatible && bounded && minimumElements > availableElements;
  }
};

[[nodiscard]] auto singleInitializerClause(BracedInitListAST* bracedInitList)
    -> ExpressionAST*;

[[nodiscard]] auto listReferenceBindingElement(TypeTraits& traits,
                                               const Type* referencedType,
                                               BracedInitListAST* list)
    -> ExpressionAST*;

struct ArrayElementRange {
  std::size_t begin = 0;
  std::optional<std::size_t> end;
};

[[nodiscard]] auto designatedArrayRange(TranslationUnit* unit,
                                        SubscriptDesignatorAST* subscript)
    -> std::optional<ArrayElementRange>;

[[nodiscard]] auto implicitlyInitializedElements(
    TranslationUnit* unit, BracedInitListAST* list,
    std::optional<std::size_t> elementCount) -> std::vector<ArrayElementRange>;

[[nodiscard]] auto stringLiteralInitialization(const TypeTraits& traits,
                                               const Type* destinationType,
                                               ExpressionAST* source)
    -> std::optional<StringLiteralInitialization>;

[[nodiscard]] auto planAggregateInitialization(
    TranslationUnit* unit, const Type* aggregateType,
    BracedInitListAST* bracedInitList)
    -> std::optional<AggregateInitializerPlan>;

enum class InitializationStatus { kComplete, kDeferred, kFailed };

struct InitializationResult {
  InitializationStatus status = InitializationStatus::kDeferred;
  FunctionSymbol* constructor = nullptr;
};

[[nodiscard]] auto initialize(InitContext& ctx, const InitializedEntity& entity,
                              InitializationKind kind,
                              ExpressionAST*& initializer)
    -> InitializationResult;

class ASTInterpreter;

class PreparedInitialization {
 public:
  PreparedInitialization(
      TranslationUnit* unit, ScopeSymbol* scope, const Type* type,
      ExpressionAST* initializer,
      InitializationKind kind = InitializationKind::kCopyInitialization);

  [[nodiscard]] auto value(ASTInterpreter* interpreter)
      -> std::optional<ConstValue>;

 private:
  const Type* type_;
  ExpressionAST* initializer_;
  FunctionSymbol* constructor_ = nullptr;
  bool valid_ = false;
};

void diagnoseNarrowingListElement(InitContext& ctx, ExpressionAST* element,
                                  const Type* targetType);

void diagnoseConversionFailure(InitContext& ctx,
                               const InitializedEntity& entity,
                               ExpressionAST* source);

}  // namespace cxx
