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

#include <cxx/ast.h>
#include <cxx/ast_interpreter.h>
#include <cxx/ast_rewriter.h>
#include <cxx/control.h>
#include <cxx/dependent_types.h>
#include <cxx/diagnostics_client.h>
#include <cxx/initialization.h>
#include <cxx/literals.h>
#include <cxx/memory_layout.h>
#include <cxx/name_lookup.h>
#include <cxx/names.h>
#include <cxx/overload_resolution.h>
#include <cxx/standard_conversion.h>
#include <cxx/symbols.h>
#include <cxx/translation_unit.h>
#include <cxx/type_checker.h>
#include <cxx/types.h>
#include <cxx/views/symbols.h>

#include <algorithm>
#include <format>

namespace cxx {

namespace {
class ExpressionListBuilder {
 public:
  ExpressionListBuilder(Arena* arena, List<ExpressionAST*>*& list)
      : arena_(arena), tail_(&list) {}

  void append(ExpressionAST* expression) {
    *tail_ = make_list_node<ExpressionAST>(arena_, expression);
    tail_ = &(*tail_)->next;
  }

 private:
  Arena* arena_;
  List<ExpressionAST*>** tail_;
};

[[nodiscard]] auto makeInitializerList(Arena* arena, SourceLocation first,
                                       SourceLocation last,
                                       const Type* type = nullptr)
    -> BracedInitListAST* {
  auto list = BracedInitListAST::create(arena);
  list->lbraceLoc = first;
  list->rbraceLoc = last;
  list->type = type;
  list->valueCategory = ValueCategory::kPrValue;
  return list;
}

[[nodiscard]] auto constructorArguments(Arena* arena,
                                        ExpressionAST* initializer)
    -> BracedInitListAST*;

[[nodiscard]] auto stripInitializerWrappers(ExpressionAST* node)
    -> ExpressionAST* {
  auto expr = stripImplicitCasts(node);
  while (auto initializer = ast_cast<DefaultInitializerExpressionAST>(expr))
    expr = stripImplicitCasts(initializer->expression);
  return expr;
}

[[nodiscard]] auto initializerInfo(ExpressionAST* initializer)
    -> InitializerInfo* {
  auto clause = stripInitializerWrappers(initializer);
  if (auto equal = ast_cast<EqualInitializerAST>(clause))
    clause = stripInitializerWrappers(equal->expression);
  if (auto braced = ast_cast<BracedInitListAST>(clause))
    return &braced->initialization;
  if (auto paren = ast_cast<ParenInitializerAST>(clause))
    return &paren->initialization;
  return nullptr;
}

void prepareInitializerList(Arena* arena, ExpressionAST* initializer) {
  auto info = initializerInfo(initializer);
  if (!info) return;
  info->arguments.reset();
  (void)initializerListSlot(arena, initializer);
}

[[nodiscard]] auto initializerExpressionListSlot(ExpressionAST* node)
    -> List<ExpressionAST*>** {
  auto expr = stripInitializerWrappers(node);
  if (auto equal = ast_cast<EqualInitializerAST>(expr))
    expr = stripImplicitCasts(equal->expression);
  if (auto braced = ast_cast<BracedInitListAST>(expr))
    return braced->initialization.arguments ? &*braced->initialization.arguments
                                            : &braced->expressionList;
  if (auto paren = ast_cast<ParenInitializerAST>(expr))
    return paren->initialization.arguments ? &*paren->initialization.arguments
                                           : &paren->expressionList;
  return nullptr;
}

[[nodiscard]] auto initializerConversionTarget(ExpressionAST* node)
    -> ExpressionAST**;

[[nodiscard]] auto constructorArguments(Arena* arena,
                                        ExpressionAST* initializer)
    -> BracedInitListAST* {
  auto arguments = BracedInitListAST::create(arena);
  if (!initializer) return arguments;
  if (auto slot = initializerExpressionListSlot(initializer)) {
    arguments->expressionList = *slot;
    return arguments;
  }
  arguments->expressionList =
      make_list_node<ExpressionAST>(arena, Initializer{initializer}.clause());
  return arguments;
}

}  // namespace

[[nodiscard]] auto makeClassConstruction(TranslationUnit* unit,
                                         const Type* type,
                                         FunctionSymbol* constructor,
                                         ExpressionAST* initializer)
    -> BracedTypeConstructionAST* {
  auto arguments = Initializer{initializer}.bracedInitList();
  if (!arguments) arguments = constructorArguments(unit->arena(), initializer);
  auto specifier = NamedTypeSpecifierAST::create(unit->arena());
  specifier->symbol = unit->control()->getTypeArgumentSymbol(type);
  auto construction = BracedTypeConstructionAST::create(unit->arena());
  construction->typeSpecifier = specifier;
  construction->bracedInitList = arguments;
  construction->constructorSymbol = constructor;
  construction->type = type;
  construction->valueCategory = ValueCategory::kPrValue;
  return construction;
}

namespace {

class InitializerOperand {
 public:
  InitializerOperand(ExpressionAST* initializer, ExpressionAST* expression)
      : initializer_(initializer),
        expression_(expression),
        slot_(initializerConversionTarget(initializer)) {}

  [[nodiscard]] auto operand() -> ExpressionAST*& {
    return slot_ ? *slot_ : expression_;
  }

  [[nodiscard]] auto result() const -> ExpressionAST* {
    return slot_ ? initializer_ : expression_;
  }

 private:
  ExpressionAST* initializer_;
  ExpressionAST* expression_;
  ExpressionAST** slot_;
};

[[nodiscard]] auto initializerConversionTarget(ExpressionAST* node)
    -> ExpressionAST** {
  auto expr = stripInitializerWrappers(node);
  if (auto equal = ast_cast<EqualInitializerAST>(expr))
    return &equal->expression;
  if (auto paren = ast_cast<ParenInitializerAST>(node)) {
    auto slot = initializerExpressionListSlot(paren);
    if (*slot && !(*slot)->next) return &(*slot)->value;
  }
  return nullptr;
}

void propagateInitializerType(ExpressionAST* node) {
  auto expr = stripInitializerWrappers(node);
  auto target = initializerConversionTarget(expr);
  if (!target || !*target) return;
  expr->type = (*target)->type;
  expr->valueCategory = (*target)->valueCategory;
}

auto makeParenInitializer(Arena* arena, SourceLocation location,
                          List<ExpressionAST*>* arguments)
    -> ParenInitializerAST* {
  return ParenInitializerAST::create(arena, location, arguments, location, {},
                                     ValueCategory::kPrValue, nullptr);
}

[[nodiscard]] auto initializesFromSameTypePrvalue(const TypeTraits& traits,
                                                  ExpressionAST* expr,
                                                  const Type* targetType)
    -> bool {
  if (!expr || !expr->type || !is_prvalue(expr)) return false;
  if (!traits.is_class_or_union(targetType)) return false;
  return traits.is_same(traits.remove_cv(expr->type),
                        traits.remove_cv(targetType));
}

enum class InitializationBullet {
  kNone,
  kListInitialization,
  kReferenceBinding,
  kCharacterArrayFromStringLiteral,
  kValueInitializationFromParens,
  kArrayFromExpressionList,
  kSameTypePrvalue,
  kConstructor,
  kUserDefinedConversion,
  kStandardConversion,
  kDefaultInitialization,
};

enum class ListInitializationBullet {
  kNone,
  kDesignatedAggregate,
  kAggregateFromSameOrDerivedElement,
  kCharacterArrayFromStringLiteral,
  kAggregate,
  kEmptyListDefaultConstructor,
  kInitializerList,
  kConstructor,
  kEnumerationWithFixedUnderlyingType,
  kSingleElement,
  kReferenceToPrvalue,
  kEmptyListValueInitialization,
};

enum class InitializationFailure {
  kNone,
  kUnresolvedDestinationType,
  kDependent,
  kReferenceWithoutInitializer,
  kNotConstDefaultConstructible,
};

struct InitializationSequence {
  InitializationBullet bullet = InitializationBullet::kNone;
  InitializationFailure failure = InitializationFailure::kNone;
  InitializationKind kind = InitializationKind::kCopyInitialization;
  FunctionSymbol* constructor = nullptr;
  InitializationStatus status = InitializationStatus::kComplete;

  [[nodiscard]] explicit operator bool() const {
    return failure == InitializationFailure::kNone &&
           bullet != InitializationBullet::kNone;
  }
};

[[nodiscard]] auto resolveAggregateInitialization(
    InitContext& ctx, const Type* aggregateType,
    BracedInitListAST* bracedInitList)
    -> std::optional<AggregateInitializerPlan>;

void reportRejectedConstructors(InitContext& ctx,
                                const ConstructorResult& resolution);

void applyInitializerConversions(
    TypeChecker& checker, ExpressionAST* initializer,
    List<ExpressionAST*>** arguments,
    const std::vector<ImplicitConversionSequence>& conversions) {
  auto slot = initializerExpressionListSlot(initializer);
  if (!initializer) slot = arguments;
  if (slot) {
    std::size_t index = 0;
    for (auto it = *slot; it && index < conversions.size();
         it = it->next, ++index) {
      checker.initializeBracedArgument(it->value,
                                       conversions[index].destinationType);
      checker.convertInitializer(conversions[index], it->value);
    }
    return;
  }
  if (conversions.empty()) return;
  if (auto target = initializerConversionTarget(initializer)) {
    checker.convertInitializer(conversions[0], *target);
    return;
  }
  if (initializer) checker.convertInitializer(conversions[0], initializer);
}

struct AggregateInitGuard {
  AggregateInitGuard(const AggregateInitGuard&) = delete;
  auto operator=(const AggregateInitGuard&) -> AggregateInitGuard& = delete;

  TypeChecker& checker;
  ClassSymbol* classSymbol;
  bool entered;

  AggregateInitGuard(TypeChecker& checker, ClassSymbol* classSymbol)
      : checker(checker),
        classSymbol(classSymbol),
        entered(checker.enterAggregateInitialization(classSymbol)) {}

  ~AggregateInitGuard() {
    if (entered) checker.leaveAggregateInitialization(classSymbol);
  }

  [[nodiscard]] explicit operator bool() const { return entered; }
};

[[nodiscard]] auto checkStringLiteralInitialization(InitContext& ctx,
                                                    const Type* destinationType,
                                                    ExpressionAST* source)
    -> bool {
  auto init = stringLiteralInitialization(ctx.traits, destinationType, source);
  if (!init) return false;

  if (!init->compatible) {
    ctx.error(
        source->firstSourceLocation(),
        std::format("cannot initialize an array of '{}' with a string "
                    "literal of element type '{}'",
                    to_diag_string(init->destinationElementType, "",
                                   ctx.checker.diagnosticPrintOptions()),
                    to_diag_string(init->sourceElementType, "",
                                   ctx.checker.diagnosticPrintOptions())));
    return true;
  }

  if (init->tooLong())
    ctx.error(source->firstSourceLocation(),
              "initializer-string for char array is too long");

  return true;
}

struct ElementInitChecker {
  InitContext& ctx;

  explicit ElementInitChecker(InitContext& ctx) : ctx(ctx) {}

  template <typename ErrorMessage>
  void check(ExpressionAST*& expr, const Type* targetType,
             const ErrorMessage& errorMessage,
             InitializationKind initializationKind =
                 InitializationKind::kCopyListInitialization) {
    if (isUntypedAfterError(expr)) return;

    if (ctx.traits.is_array(targetType)) {
      checkArrayElementInit(expr, targetType, errorMessage, initializationKind);
      return;
    }

    const auto sourceType = expr->type;

    if (ctx.traits.is_lvalue_reference(targetType))
      stripLvalueConversions(expr);

    auto source = expr;
    if (!ctx.checker.implicit_conversion(expr, targetType,
                                         initializationKind)) {
      ctx.error(expr->firstSourceLocation(), errorMessage(sourceType));
    } else if (isListInitialization(initializationKind)) {
      diagnoseNarrowingListElement(ctx, source, targetType);
    }
  }

  [[nodiscard]] auto checkClassElementInit(ExpressionAST*& expr,
                                           const Type* targetType) -> bool;

  template <typename Description>
  void initializeElement(ExpressionAST*& expr, const Type* type,
                         const Description& description,
                         InitializationKind initializationKind =
                             InitializationKind::kCopyListInitialization);

  void checkInitializerList(const Type* type, BracedInitListAST* ast);

 private:
  template <typename Description>
  void initializeReferenceElement(ExpressionAST*& expr, const Type* type,
                                  const Description& description,
                                  InitializationKind initializationKind);

  template <typename ErrorMessage>
  void checkArrayElementInit(ExpressionAST*& expr, const Type* targetType,
                             const ErrorMessage& errorMessage,
                             InitializationKind initializationKind) {
    if (checkStringLiteralInitialization(ctx, targetType, expr)) return;
    if (isListInitialization(initializationKind)) {
      auto elemType =
          ctx.traits.remove_cv(ctx.traits.get_element_type(targetType));
      check(expr, elemType, errorMessage, initializationKind);
      return;
    }
    ctx.error(expr->firstSourceLocation(), errorMessage(expr->type));
  }

  void stripLvalueConversions(ExpressionAST*& expr) {
    while (auto cast = ast_cast<ImplicitCastExpressionAST>(expr)) {
      if (cast->castKind != ImplicitCastKind::kIdentity &&
          cast->castKind != ImplicitCastKind::kLValueToRValueConversion)
        break;
      if (!cast->expression) break;
      expr = cast->expression;
    }
  }
};

auto ElementInitChecker::checkClassElementInit(ExpressionAST*& expr,
                                               const Type* targetType) -> bool {
  if (!ctx.isCxx()) return false;
  if (!expr) return false;
  if (!expr->type) {
    if (!ast_cast<BracedInitListAST>(expr)) return false;
  }
  if (!ctx.traits.is_class_or_union(targetType)) return false;
  if (initializesFromSameTypePrvalue(ctx.traits, expr, targetType)) return true;
  if (isDependent(ctx.unit, targetType)) return false;
  if (expr->type) {
    if (isDependent(ctx.unit, expr->type)) return false;
  }

  auto classType = unqualified_cast<ClassType>(targetType);
  if (!classType || !classType->symbol()) return false;
  if (!classType->symbol()->resolvedDefinition()->isComplete()) return false;

  auto arena = ctx.unit->arena();

  auto equal = EqualInitializerAST::create(arena);
  equal->expression = expr;

  ExpressionAST* initializer = equal;
  auto constructor = ctx.checker.check_class_initializer(
      targetType, initializer, expr->firstSourceLocation());

  if (!constructor) {
    auto converted = ast_cast<EqualInitializerAST>(initializer);
    if (converted) expr = converted->expression;
    ctx.checker.useConversionFunction(expr);
    return true;
  }

  auto arguments = constructorArguments(arena, initializer);

  auto construction =
      makeClassConstruction(ctx.unit, targetType, constructor, arguments);

  expr = construction;
  return true;
}

template <typename Description>
void ElementInitChecker::initializeReferenceElement(
    ExpressionAST*& expr, const Type* type, const Description& description,
    InitializationKind initializationKind) {
  if (isUntypedAfterError(expr)) return;
  if (isDependent(ctx.unit, type) || isDependent(ctx.unit, expr)) return;
  if (ctx.traits.is_lvalue_reference(type)) stripLvalueConversions(expr);

  auto source = expr;
  auto sequence = ctx.checker.checkImplicitConversion(expr, type);
  if (!sequence || sequence.form == ConversionSequenceForm::kAmbiguous) {
    ctx.error(
        expr->firstSourceLocation(),
        std::format(
            "cannot initialize {} of type '{}' with expression of type '{}'",
            description(),
            to_diag_string(type, "", ctx.checker.diagnosticPrintOptions()),
            to_diag_string(expr->type, "",
                           ctx.checker.diagnosticPrintOptions())));
    return;
  }

  ctx.checker.initializeBracedArgument(expr, type);
  ctx.checker.convertInitializer(sequence, expr);
  if (isListInitialization(initializationKind))
    diagnoseNarrowingListElement(ctx, source, type);
  (void)StandardConversion{ctx.unit}.temporaryMaterialization(expr);
}

template <typename Description>
void ElementInitChecker::initializeElement(
    ExpressionAST*& expr, const Type* type, const Description& description,
    InitializationKind initializationKind) {
  if (ctx.traits.is_class_or_union(type)) {
    if (ast_cast<BracedInitListAST>(expr)) {
      ctx.checker.check_list_initialization(type, expr, initializationKind);
      return;
    }

    if (checkClassElementInit(expr, type)) return;
  } else if (ctx.isCxx() && ctx.traits.is_reference(type)) {
    initializeReferenceElement(expr, type, description, initializationKind);
    return;
  } else if (auto nested = ast_cast<BracedInitListAST>(expr)) {
    ctx.checker.check_braced_init_list(
        type, nested, InitializationKind::kCopyListInitialization);
    return;
  }

  check(
      expr, type,
      [&](const Type* sourceType) {
        return std::format(
            "cannot initialize {} of type '{}' with "
            "expression of type '{}'",
            description(),
            to_diag_string(type, "", ctx.checker.diagnosticPrintOptions()),
            to_diag_string(sourceType, "",
                           ctx.checker.diagnosticPrintOptions()));
      },
      initializationKind);
}

void ElementInitChecker::checkInitializerList(const Type* type,
                                              BracedInitListAST* ast) {
  prepareInitializerList(ctx.unit->arena(), ast);
  ast->type = ctx.traits.remove_cvref(type);
  ast->valueCategory = ValueCategory::kPrValue;
  auto elementType = ctx.traits.initializer_list_element_type(ast->type);
  ctx.checker.checkPotentiallyInvokedDestructor(elementType, ast->lbraceLoc);
  TypeChecker::SeparateObjectInitialization backingArray{ctx.checker};
  for (auto node = (*initializerExpressionListSlot(ast)); node;
       node = node->next)
    initializeElement(node->value, elementType,
                      [] { return "initializer_list element"; });
}

[[nodiscard]] auto describeAggregateElement(const TypeTraits& traits,
                                            Symbol* element,
                                            TypePrintOptions options = {})
    -> std::string {
  if (!element) return "array element";
  if (auto field = symbol_cast<FieldSymbol>(element)) {
    if (field->name())
      return std::format("member '{}'", to_diag_string(field->name()));
    return std::format(
        "anonymous member of type '{}'",
        to_diag_string(traits.aggregate_element_type(element), "", options));
  }
  return std::format(
      "base class '{}'",
      to_diag_string(traits.aggregate_element_type(element), "", options));
}

struct AggregateShape {
  TypeTraits& traits;
  AggregateInitializerPlan& plan;

  [[nodiscard]] auto operator()(const BoundedArrayType* type) const -> bool {
    return array(type->elementType(), type->size());
  }

  [[nodiscard]] auto operator()(const UnboundedArrayType* type) const -> bool {
    return array(type->elementType(), std::nullopt);
  }

  [[nodiscard]] auto operator()(const UnresolvedBoundedArrayType* type) const
      -> bool {
    return array(type->elementType(), std::nullopt);
  }

  [[nodiscard]] auto operator()(const VectorType* type) const -> bool {
    plan.isVector = true;
    return array(type->elementType(), type->elementCount());
  }

  [[nodiscard]] auto operator()(const ComplexType* type) const -> bool {
    return array(type->elementType(), 2);
  }

  [[nodiscard]] auto operator()(const ClassType* type) const -> bool {
    if (!type->symbol()) return false;
    auto symbol = type->definition();
    traits.require_complete_class(symbol);
    if (!symbol->isComplete()) return false;
    plan.isUnion = symbol->isUnion();
    plan.elements = traits.aggregate_elements(symbol);
    plan.elementCount = plan.elements.size();
    return true;
  }

  [[nodiscard]] auto operator()(const Type*) const -> bool { return false; }

 private:
  [[nodiscard]] auto array(const Type* elementType,
                           std::optional<std::size_t> count) const -> bool {
    plan.arrayElementType = traits.remove_cv(elementType);
    plan.elementCount = count;
    return plan.arrayElementType != nullptr;
  }
};

class AggregateInitializerBuilder {
 public:
  AggregateInitializerBuilder(TranslationUnit* unit, InitContext* ctx)
      : unit_(unit),
        traits_(unit->typeTraits()),
        conversions_(unit, unit->language() != LanguageKind::kCXX),
        ctx_(ctx) {
    if (ctx_) conversions_.setTypeChecker(&ctx_->checker);
  }

  [[nodiscard]] auto build(const Type* aggregateType, BracedInitListAST* ast)
      -> std::optional<AggregateInitializerPlan>;

 private:
  [[nodiscard]] auto diagnosticPrintOptions() const -> TypePrintOptions {
    if (ctx_) return ctx_->checker.diagnosticPrintOptions();
    return {.unit = unit_};
  }

  [[nodiscard]] auto isCxx() const -> bool {
    return unit_->language() == LanguageKind::kCXX;
  }

  [[nodiscard]] auto resolving() const -> bool { return ctx_ != nullptr; }

  void error(SourceLocation location, std::string message) {
    if (ctx_) ctx_->error(location, std::move(message));
  }

  void warning(SourceLocation location, std::string message) {
    if (ctx_) ctx_->warning(location, std::move(message));
  }

  [[nodiscard]] auto shapeOf(const Type* type, AggregateInitializerPlan& plan)
      -> bool;

  [[nodiscard]] auto elementTypeAt(const AggregateInitializerPlan& plan,
                                   std::size_t index) -> const Type*;

  [[nodiscard]] static auto elementsToInitialize(
      const AggregateInitializerPlan& plan) -> std::optional<std::size_t>;

  [[nodiscard]] static auto excessElementsMessage(
      const AggregateInitializerPlan& plan) -> const char*;

  [[nodiscard]] auto appertains(ExpressionAST* clause, const Type* elementType)
      -> bool;

  [[nodiscard]] auto elideBraces(const Type* elementType,
                                 List<ExpressionAST*>*& it)
      -> BracedInitListAST*;

  struct DesignatedTarget {
    std::size_t index = 0;
    Symbol* member = nullptr;
  };

  [[nodiscard]] auto resolveDesignator(
      const AggregateInitializerPlan& plan, const Type* aggregateType,
      DesignatedInitializerClauseAST* designated)
      -> std::optional<DesignatedTarget>;

  void collectDeclaredMembers(ClassSymbol* classSymbol,
                              const Identifier* identifier,
                              std::vector<FieldSymbol*>& found) const;

  [[nodiscard]] auto lookupDesignatedMembers(ClassSymbol* classSymbol,
                                             const Identifier* identifier)
      -> std::vector<FieldSymbol*>;

  [[nodiscard]] auto associatedElementIndex(
      const std::vector<Symbol*>& elements, Symbol* member) const
      -> std::optional<std::size_t>;

  [[nodiscard]] auto declaresMemberOf(ClassSymbol* classSymbol,
                                      ClassSymbol* owner) const -> bool;

  struct DesignatedClause {
    DesignatedInitializerClauseAST* clause = nullptr;
    Symbol* member = nullptr;
  };

  struct PlacedClause {
    std::size_t index = 0;
    ExpressionAST* clause = nullptr;
    DesignatedInitializerClauseAST* designated = nullptr;
    Symbol* member = nullptr;
    bool elided = false;
  };

  struct ClauseCursor {
    List<ExpressionAST*>* clause = nullptr;
    std::size_t nextElement = 0;
    std::size_t bound = 0;
    std::optional<std::size_t> previousDesignatedIndex;
    std::vector<PlacedClause> placements;

    void advanceElement(std::size_t index) {
      nextElement = index + 1;
      bound = std::max(bound, nextElement);
    }
  };

  void placeDesignatedClause(AggregateInitializerPlan& plan,
                             const Type* aggregateType,
                             DesignatedInitializerClauseAST* clause,
                             ClauseCursor& cursor);

  [[nodiscard]] auto placePositionalClause(AggregateInitializerPlan& plan,
                                           ClauseCursor& cursor) -> bool;

  [[nodiscard]] static auto remainingDesignators(Symbol* element,
                                                 const DesignatedClause& clause)
      -> List<DesignatorAST*>*;

  [[nodiscard]] auto rewriteDesignatedClause(Symbol* element,
                                             const DesignatedClause& clause)
      -> DesignatedInitializerClauseAST*;

  [[nodiscard]] auto mergeDesignatedClauses(
      Symbol* element, const std::vector<DesignatedClause>& clauses)
      -> ExpressionAST*;

  void warnOverriddenInitializer(Symbol* element, SourceLocation location) {
    warning(location,
            std::format("initialization of {} is overridden",
                        describeAggregateElement(traits_, element,
                                                 diagnosticPrintOptions())));
  }

  [[nodiscard]] auto selectElementInitializer(
      Symbol* element, const std::vector<PlacedClause>& placements)
      -> ExpressionAST*;

  [[nodiscard]] auto spliceSubobjectOverrides(
      Symbol* element, ExpressionAST* initializer,
      const std::vector<DesignatedClause>& overrides) -> ExpressionAST*;

  [[nodiscard]] auto placeClauses(AggregateInitializerPlan& plan,
                                  const Type* aggregateType,
                                  BracedInitListAST* ast)
      -> std::vector<PlacedClause>;

  void recordInitializers(AggregateInitializerPlan& plan,
                          const std::vector<PlacedClause>& placements);

  TranslationUnit* unit_;
  TypeTraits traits_;
  StandardConversion conversions_;
  InitContext* ctx_;
  std::vector<const Type*> elidedAggregates_;
};

auto AggregateInitializerBuilder::shapeOf(const Type* type,
                                          AggregateInitializerPlan& plan)
    -> bool {
  if (!type) return false;
  return visit(AggregateShape{traits_, plan}, traits_.remove_cv(type));
}

auto AggregateInitializerBuilder::elementTypeAt(
    const AggregateInitializerPlan& plan, std::size_t index) -> const Type* {
  if (plan.arrayElementType) return plan.arrayElementType;
  if (index >= plan.elements.size()) return nullptr;
  return traits_.aggregate_element_type(plan.elements[index]);
}

auto AggregateInitializerBuilder::elementsToInitialize(
    const AggregateInitializerPlan& plan) -> std::optional<std::size_t> {
  if (!plan.isUnion) return plan.elementCount;
  if (plan.elementCount == 0) return 0;
  return 1;
}

[[nodiscard]] auto hasUnexpandedPackExpansion(BracedInitListAST* ast) -> bool {
  if (!ast) return false;
  for (auto clause : ListView{ast->expressionList}) {
    if (ast_cast<PackExpansionExpressionAST>(clause)) return true;
  }
  return false;
}

auto AggregateInitializerBuilder::excessElementsMessage(
    const AggregateInitializerPlan& plan) -> const char* {
  if (plan.isVector) return "excess elements in vector initializer";
  if (plan.arrayElementType) return "excess elements in array initializer";
  if (plan.isUnion) return "excess elements in union initializer";
  return "excess elements in struct initializer";
}

auto AggregateInitializerBuilder::appertains(ExpressionAST* clause,
                                             const Type* elementType) -> bool {
  if (!clause || !elementType) return true;
  if (ast_cast<BracedInitListAST>(clause)) return true;
  if (ast_cast<DesignatedInitializerClauseAST>(clause)) return true;
  if (ast_cast<PackExpansionExpressionAST>(clause)) return true;
  if (!traits_.is_aggregate(elementType)) return true;
  if (std::ranges::contains(elidedAggregates_, traits_.remove_cv(elementType)))
    return true;

  AggregateInitializerPlan shape;
  if (!shapeOf(elementType, shape)) return true;
  if (shape.elementCount == 0) return true;

  if (!clause->type) return true;
  if (auto stringInit =
          stringLiteralInitialization(traits_, elementType, clause);
      stringInit && stringInit->compatible)
    return true;
  if (traits_.is_compatible(traits_.remove_cv(clause->type),
                            traits_.remove_cv(elementType)))
    return true;

  return bool(conversions_.computeConversionSequence(clause, elementType));
}

auto AggregateInitializerBuilder::elideBraces(const Type* elementType,
                                              List<ExpressionAST*>*& it)
    -> BracedInitListAST* {
  auto pool = unit_->arena();
  auto synthetic = makeInitializerList(pool, it->value->firstSourceLocation(),
                                       it->value->lastSourceLocation());
  ExpressionListBuilder list{pool, synthetic->expressionList};

  AggregateInitializerPlan shape;
  if (!shapeOf(elementType, shape)) return synthetic;

  const auto count = elementsToInitialize(shape);

  elidedAggregates_.push_back(traits_.remove_cv(elementType));

  for (std::size_t index = 0; it && (!count || index < *count); ++index) {
    auto subElementType = elementTypeAt(shape, index);
    if (appertains(it->value, subElementType)) {
      synthetic->rbraceLoc = it->value->lastSourceLocation();
      list.append(it->value);
      it = it->next;
      continue;
    }
    auto nested = elideBraces(subElementType, it);
    synthetic->rbraceLoc = nested->rbraceLoc;
    list.append(nested);
  }

  elidedAggregates_.pop_back();

  return synthetic;
}

void AggregateInitializerBuilder::collectDeclaredMembers(
    ClassSymbol* classSymbol, const Identifier* identifier,
    std::vector<FieldSymbol*>& found) const {
  for (auto field : views::members(classSymbol) | views::non_static_fields) {
    if (field->name() == identifier) {
      found.push_back(field);
      continue;
    }
    if (field->name()) continue;
    auto anonymousClass = anonymous_member_class(field);
    if (!anonymousClass) continue;
    collectDeclaredMembers(anonymousClass->resolvedDefinition(), identifier,
                           found);
  }
}

auto AggregateInitializerBuilder::lookupDesignatedMembers(
    ClassSymbol* classSymbol, const Identifier* identifier)
    -> std::vector<FieldSymbol*> {
  std::vector<FieldSymbol*> found;
  collectDeclaredMembers(classSymbol, identifier, found);
  if (!found.empty()) return found;

  for (auto base : classSymbol->baseClasses()) {
    auto baseClass = resolved_base_class(base);
    if (!baseClass) continue;
    if (!traits_.is_aggregate(baseClass->type())) continue;

    for (auto member : lookupDesignatedMembers(baseClass, identifier)) {
      if (std::ranges::contains(found, member)) continue;
      found.push_back(member);
    }
  }

  return found;
}

auto AggregateInitializerBuilder::declaresMemberOf(ClassSymbol* classSymbol,
                                                   ClassSymbol* owner) const
    -> bool {
  std::vector<ClassSymbol*> pending{classSymbol};
  std::vector<ClassSymbol*> visited;
  while (!pending.empty()) {
    auto current = pending.back();
    pending.pop_back();
    if (!current) continue;
    current = current->resolvedDefinition();
    if (current == owner) return true;
    if (std::ranges::contains(visited, current)) continue;
    visited.push_back(current);

    for (auto base : current->baseClasses())
      pending.push_back(resolved_base_class(base));
    for (auto field : views::members(current) | views::non_static_fields)
      pending.push_back(anonymous_member_class(field));
  }
  return false;
}

auto AggregateInitializerBuilder::associatedElementIndex(
    const std::vector<Symbol*>& elements, Symbol* member) const
    -> std::optional<std::size_t> {
  for (std::size_t i = 0; i < elements.size(); ++i)
    if (elements[i] == member) return i;

  auto owner = symbol_cast<ClassSymbol>(member->parent());
  if (!owner) return std::nullopt;
  owner = owner->resolvedDefinition();

  for (std::size_t i = 0; i < elements.size(); ++i) {
    auto classType =
        type_cast<ClassType>(traits_.aggregate_element_type(elements[i]));
    if (!classType) continue;
    if (declaresMemberOf(classType->symbol(), owner)) return i;
  }

  return std::nullopt;
}

auto AggregateInitializerBuilder::resolveDesignator(
    const AggregateInitializerPlan& plan, const Type* aggregateType,
    DesignatedInitializerClauseAST* designated)
    -> std::optional<DesignatedTarget> {
  if (!designated->designatorList) return std::nullopt;
  auto first = designated->designatorList->value;

  if (plan.arrayElementType) {
    auto subscript = ast_cast<SubscriptDesignatorAST>(first);
    if (!subscript) {
      error(first->firstSourceLocation(),
            std::format(
                "member designator on array type '{}'",
                to_diag_string(aggregateType, "", diagnosticPrintOptions())));
      return std::nullopt;
    }
    if (ctx_) ctx_->checker.check(&subscript->expression);
    if (ctx_) ctx_->checker.check(&subscript->upperExpression);
    auto range = designatedArrayRange(unit_, subscript);
    if (!range) {
      error(subscript->firstSourceLocation(),
            "array designator requires a nonnegative constant index and an "
            "ordered range");
      return std::nullopt;
    }
    if (plan.elementCount && *range->end > *plan.elementCount) {
      error(subscript->firstSourceLocation(),
            "array designator index exceeds array bounds");
      return std::nullopt;
    }
    return DesignatedTarget{range->begin, nullptr};
  }

  auto dot = ast_cast<DotDesignatorAST>(first);
  if (!dot) {
    error(first->firstSourceLocation(),
          std::format(
              "array designator on non-array type '{}'",
              to_diag_string(aggregateType, "", diagnosticPrintOptions())));
    return std::nullopt;
  }

  auto classType =
      unqualified_cast<ClassType>(traits_.remove_cv(aggregateType));
  if (!classType || !classType->symbol()) return std::nullopt;

  auto designatedName = std::string{"<anonymous>"};
  if (dot->identifier) designatedName = dot->identifier->name();

  auto members = lookupDesignatedMembers(
      classType->symbol()->resolvedDefinition(), dot->identifier);

  if (members.empty()) {
    error(get_name_location(dot),
          std::format("field designator '{}' does not refer to a "
                      "non-static data member",
                      designatedName));
    return std::nullopt;
  }

  if (members.size() > 1) {
    error(get_name_location(dot),
          std::format("field designator '{}' is ambiguous", designatedName));
    return std::nullopt;
  }

  auto field = members.front();

  if (resolving()) dot->symbol = field;

  auto index = associatedElementIndex(plan.elements, field);
  if (!index) {
    error(get_name_location(dot),
          std::format(
              "field designator '{}' does not designate an "
              "element of '{}'",
              to_diag_string(field->name()),
              to_diag_string(aggregateType, "", diagnosticPrintOptions())));
    return std::nullopt;
  }
  return DesignatedTarget{*index, field};
}

auto AggregateInitializerBuilder::remainingDesignators(
    Symbol* element, const DesignatedClause& clause) -> List<DesignatorAST*>* {
  auto designators = clause.clause->designatorList;
  if (clause.member && clause.member != element) return designators;
  return designators->next;
}

auto AggregateInitializerBuilder::rewriteDesignatedClause(
    Symbol* element, const DesignatedClause& clause)
    -> DesignatedInitializerClauseAST* {
  auto rewritten = DesignatedInitializerClauseAST::create(unit_->arena());
  rewritten->designatorList = remainingDesignators(element, clause);
  rewritten->initializer = clause.clause->initializer;
  return rewritten;
}

auto AggregateInitializerBuilder::mergeDesignatedClauses(
    Symbol* element, const std::vector<DesignatedClause>& clauses)
    -> ExpressionAST* {
  if (clauses.size() == 1 && !remainingDesignators(element, clauses.front())) {
    auto initializer = clauses.front().clause->initializer;
    if (auto equal = ast_cast<EqualInitializerAST>(initializer))
      return equal->expression;
    return initializer;
  }

  auto pool = unit_->arena();
  auto nested =
      makeInitializerList(pool, clauses.front().clause->firstSourceLocation(),
                          clauses.back().clause->lastSourceLocation());
  ExpressionListBuilder list{pool, nested->expressionList};
  for (const auto& designated : clauses)
    list.append(rewriteDesignatedClause(element, designated));

  return nested;
}

auto AggregateInitializerBuilder::spliceSubobjectOverrides(
    Symbol* element, ExpressionAST* initializer,
    const std::vector<DesignatedClause>& overrides) -> ExpressionAST* {
  auto braced = ast_cast<BracedInitListAST>(initializer);
  if (!braced) {
    error(overrides.front().clause->firstSourceLocation(),
          std::format("cannot initialize a subobject of {} that is already "
                      "initialized by an expression",
                      describeAggregateElement(traits_, element,
                                               diagnosticPrintOptions())));
    return nullptr;
  }

  auto pool = unit_->arena();
  auto spliced = makeInitializerList(
      pool, braced->lbraceLoc, overrides.back().clause->lastSourceLocation());
  ExpressionListBuilder list{pool, spliced->expressionList};
  for (auto it = braced->expressionList; it; it = it->next) {
    list.append(it->value);
  }

  for (const auto& override : overrides)
    list.append(rewriteDesignatedClause(element, override));

  return spliced;
}

auto AggregateInitializerBuilder::selectElementInitializer(
    Symbol* element, const std::vector<PlacedClause>& placements)
    -> ExpressionAST* {
  ExpressionAST* initializer = nullptr;
  SourceLocation initializerLocation;
  std::vector<DesignatedClause> overrides;

  for (const auto& placement : placements) {
    DesignatedClause designated{placement.designated, placement.member};

    if (placement.designated && remainingDesignators(element, designated)) {
      overrides.push_back(designated);
      continue;
    }

    if (initializer) warnOverriddenInitializer(element, initializerLocation);
    for (const auto& dropped : overrides)
      warnOverriddenInitializer(element, dropped.clause->firstSourceLocation());

    initializer = placement.designated
                      ? mergeDesignatedClauses(element, {designated})
                      : placement.clause;
    initializerLocation = placement.clause->firstSourceLocation();
    overrides.clear();
  }

  if (overrides.empty()) return initializer;
  if (!initializer) return mergeDesignatedClauses(element, overrides);
  return spliceSubobjectOverrides(element, initializer, overrides);
}

auto AggregateInitializerBuilder::placeClauses(AggregateInitializerPlan& plan,
                                               const Type* aggregateType,
                                               BracedInitListAST* ast)
    -> std::vector<PlacedClause> {
  const auto unbounded = !plan.elementCount;

  ClauseCursor cursor{.clause = ast->expressionList};
  while (cursor.clause) {
    auto clause = cursor.clause->value;
    if (!clause) {
      plan.valid = false;
      break;
    }

    if (auto clauseDesignated =
            ast_cast<DesignatedInitializerClauseAST>(clause)) {
      placeDesignatedClause(plan, aggregateType, clauseDesignated, cursor);
      cursor.clause = cursor.clause->next;
      continue;
    }

    if (!placePositionalClause(plan, cursor)) break;
  }

  if (unbounded) plan.elementCount = cursor.bound;
  return std::move(cursor.placements);
}

void AggregateInitializerBuilder::placeDesignatedClause(
    AggregateInitializerPlan& plan, const Type* aggregateType,
    DesignatedInitializerClauseAST* clause, ClauseCursor& cursor) {
  auto target = resolveDesignator(plan, aggregateType, clause);
  if (!target) {
    plan.valid = false;
    return;
  }

  const auto index = target->index;
  if (isCxx() && !plan.arrayElementType && cursor.previousDesignatedIndex &&
      index < *cursor.previousDesignatedIndex) {
    error(clause->firstSourceLocation(),
          std::format("designator for {} is out of declaration order",
                      describeAggregateElement(traits_, plan.elements[index],
                                               diagnosticPrintOptions())));
  }

  cursor.previousDesignatedIndex = index;
  cursor.placements.push_back({index, clause, clause, target->member, false});
  auto lastIndex = index;
  if (plan.arrayElementType) {
    auto subscript =
        ast_cast<SubscriptDesignatorAST>(clause->designatorList->value);
    if (auto range = designatedArrayRange(unit_, subscript))
      lastIndex = *range->end - 1;
  }
  cursor.advanceElement(lastIndex);
}

auto AggregateInitializerBuilder::placePositionalClause(
    AggregateInitializerPlan& plan, ClauseCursor& cursor) -> bool {
  auto clause = cursor.clause->value;
  const auto index = cursor.nextElement;
  if (plan.elementCount && index >= *plan.elementCount) {
    auto message = excessElementsMessage(plan);
    if (plan.isUnion && plan.elementCount == 0)
      message = "union has no named members";
    error(clause->firstSourceLocation(), message);
    plan.valid = false;
    return false;
  }

  auto elementType = elementTypeAt(plan, index);
  if (appertains(clause, elementType)) {
    cursor.placements.push_back({index, clause, nullptr, nullptr, false});
    cursor.clause = cursor.clause->next;
  } else {
    cursor.placements.push_back({index, elideBraces(elementType, cursor.clause),
                                 nullptr, nullptr, true});
  }
  cursor.advanceElement(index);

  if (!plan.isUnion || !cursor.clause) return true;
  error(cursor.clause->value->firstSourceLocation(),
        "excess elements in union initializer");
  plan.valid = false;
  return false;
}

void AggregateInitializerBuilder::recordInitializers(
    AggregateInitializerPlan& plan,
    const std::vector<PlacedClause>& placements) {
  if (plan.arrayElementType) {
    for (const auto& placement : placements) {
      plan.initializedElements.push_back({placement.index, nullptr,
                                          plan.arrayElementType,
                                          placement.clause, placement.elided});
    }
    return;
  }

  std::vector<std::vector<PlacedClause>> byElement(plan.elements.size());
  for (const auto& placement : placements)
    byElement[placement.index].push_back(placement);

  for (std::size_t index = 0; index < byElement.size(); ++index) {
    const auto& clauses = byElement[index];
    if (clauses.empty()) continue;
    auto element = plan.elements[index];
    auto initializer = selectElementInitializer(element, clauses);
    if (!initializer) {
      plan.valid = false;
      continue;
    }
    const auto elided = std::ranges::any_of(
        clauses, [](const PlacedClause& clause) { return clause.elided; });
    plan.initializedElements.push_back(
        {index, element, elementTypeAt(plan, index), initializer, elided});
  }
}

auto AggregateInitializerBuilder::build(const Type* aggregateType,
                                        BracedInitListAST* ast)
    -> std::optional<AggregateInitializerPlan> {
  AggregateInitializerPlan plan;
  if (!shapeOf(aggregateType, plan)) return std::nullopt;
  if (ast) {
    for (auto clause : ListView{ast->expressionList}) {
      if (!clause) continue;
      if (ast_cast<BracedInitListAST>(clause)) continue;
      if (ast_cast<DesignatedInitializerClauseAST>(clause)) continue;
      if (!clause->type) continue;
      if (isDependent(unit_, clause->type)) return std::nullopt;
    }
  }

  auto placements = placeClauses(plan, aggregateType, ast);
  recordInitializers(plan, placements);
  if (plan.isUnion && plan.initializedElements.size() > 1) {
    error(ast->lbraceLoc, "initializing multiple members of a union");
    plan.valid = false;
    plan.initializedElements.resize(1);
  }
  return plan;
}

struct ImmediateAggregateInitialization {
  TypeChecker& checker;
  std::vector<std::pair<FieldSymbol*, ExpressionAST*>> defaultInitializers;
  bool isImmediateInvocation = false;

  void useDefaultMemberInitializer(Symbol* element, ExpressionAST* initializer);
  void evaluate(BracedInitListAST* ast, const Type* type);
};

void ImmediateAggregateInitialization::useDefaultMemberInitializer(
    Symbol* element, ExpressionAST* initializer) {
  auto field = symbol_cast<FieldSymbol>(element);
  if (!field || !ast_cast<DefaultInitializerExpressionAST>(initializer)) return;
  defaultInitializers.emplace_back(field, initializer);
  if (checker.evaluateAggregateDefaultInitializer(initializer))
    isImmediateInvocation = true;
  if (field->hasImmediateEscalatingInitializer()) isImmediateInvocation = true;
}

void ImmediateAggregateInitialization::evaluate(BracedInitListAST* ast,
                                                const Type* type) {
  if (!isImmediateInvocation) return;
  checker.evaluateImmediateAggregateInitialization(ast, type,
                                                   defaultInitializers);
}

struct AggregateInitChecker {
  InitContext& ctx;
  ElementInitChecker& elemChecker;
  void checkUnion(ClassSymbol* classSymbol, BracedInitListAST* ast);
  void checkStruct(ClassSymbol* classSymbol, BracedInitListAST* ast);

  [[nodiscard]] auto makeEmptyListInitializer(const Type* type,
                                              SourceLocation location)
      -> ExpressionAST*;

  [[nodiscard]] auto makeValueInitialization(const Type* type,
                                             SourceLocation location)
      -> ExpressionAST*;

  [[nodiscard]] auto makeImplicitInitializer(const Type* type,
                                             InitializerForm form,
                                             SourceLocation location)
      -> ExpressionAST*;

  [[nodiscard]] auto makeImplicitElement(const Type* elementType,
                                         InitializerForm form,
                                         SourceLocation location)
      -> VariableSymbol*;

  template <typename Description>
  void checkElementInit(ExpressionAST*& expr, const Type* type,
                        const Description& description,
                        InitializationKind initializationKind =
                            InitializationKind::kCopyListInitialization);

  [[nodiscard]] auto checkParenthesizedAggregate(
      ClassSymbol* classSymbol, const Type* classType,
      List<ExpressionAST*>* expressionList, SourceLocation location)
      -> BracedInitListAST*;

 private:
  [[nodiscard]] static auto firstNonStaticField(ClassSymbol* symbol)
      -> FieldSymbol* {
    for (auto field : views::members(symbol) | views::non_static_fields)
      return field;
    return nullptr;
  }

  [[nodiscard]] auto defaultMemberInitializer(FieldSymbol* field,
                                              SourceLocation location)
      -> ExpressionAST*;
  [[nodiscard]] auto implicitElementInitializer(Symbol* element,
                                                InitializerForm form,
                                                SourceLocation location)
      -> ExpressionAST*;

  void checkElementInit(ExpressionAST*& expr, Symbol* element);
  void checkElementDestructor(Symbol* element, SourceLocation location);
  void checkAnonUnionFieldInit(ExpressionAST*& expr, const Type* fieldType);
  void initializeUnionByDefault(ClassSymbol* classSymbol,
                                BracedInitListAST* ast);
  void recordUnionInitializer(BracedInitListAST* ast, FieldSymbol* field,
                              const Type* type, ExpressionAST* initializer);

  [[nodiscard]] auto makeEmptyInitializerList(SourceLocation location)
      -> BracedInitListAST*;
};

struct DesignatedInitChecker {
  InitContext& ctx;
  AggregateInitChecker& aggregateChecker;

  void check(const Type* currentType, DesignatedInitializerClauseAST* ast);

  [[nodiscard]] auto resolveDotDesignator(const Type* type,
                                          DotDesignatorAST* dot) -> const Type*;

 private:
  [[nodiscard]] auto resolveDesignators(const Type* type,
                                        List<DesignatorAST*>* designatorList)
      -> const Type*;
  [[nodiscard]] auto resolveSubscriptDesignator(
      const Type* type, SubscriptDesignatorAST* subscript) -> const Type*;
};

auto DesignatedInitChecker::resolveDesignators(
    const Type* type, List<DesignatorAST*>* designatorList) -> const Type* {
  for (auto it = designatorList; it; it = it->next) {
    if (auto dot = ast_cast<DotDesignatorAST>(it->value))
      type = resolveDotDesignator(type, dot);
    else if (auto subscript = ast_cast<SubscriptDesignatorAST>(it->value))
      type = resolveSubscriptDesignator(type, subscript);
    if (!type) return nullptr;
  }
  return type;
}

auto DesignatedInitChecker::resolveDotDesignator(const Type* type,
                                                 DotDesignatorAST* dot)
    -> const Type* {
  auto classType = unqualified_cast<ClassType>(type);
  if (!classType || !classType->symbol()) {
    ctx.error(dot->firstSourceLocation(),
              std::format("member designator on non-aggregate type '{}'",
                          to_diag_string(
                              type, "", ctx.checker.diagnosticPrintOptions())));
    return nullptr;
  }

  auto member = qualifiedLookup(classType->symbol(), dot->identifier);
  auto field = symbol_cast<FieldSymbol>(member);
  if (!field) {
    auto designatedName = std::string{"<anonymous>"};
    if (dot->identifier) designatedName = dot->identifier->name();

    ctx.error(get_name_location(dot),
              std::format("field designator '{}' does not refer to a "
                          "non-static data member",
                          designatedName));
    return nullptr;
  }

  dot->symbol = field;
  return ctx.traits.remove_cv(field->type());
}

auto DesignatedInitChecker::resolveSubscriptDesignator(
    const Type* type, SubscriptDesignatorAST* subscript) -> const Type* {
  ctx.checker.check(&subscript->expression);
  ctx.checker.check(&subscript->upperExpression);
  if (!ctx.traits.is_array(type)) {
    ctx.error(subscript->firstSourceLocation(),
              std::format("array designator on non-array type '{}'",
                          to_diag_string(
                              type, "", ctx.checker.diagnosticPrintOptions())));
    return nullptr;
  }
  auto range = designatedArrayRange(ctx.unit, subscript);
  if (!range) {
    ctx.error(subscript->firstSourceLocation(),
              "array designator requires a nonnegative constant index and an "
              "ordered range");
    return nullptr;
  }
  if (auto bounded = unqualified_cast<BoundedArrayType>(type);
      bounded && *range->end > bounded->size()) {
    ctx.error(subscript->firstSourceLocation(),
              "array designator index exceeds array bounds");
    return nullptr;
  }
  return ctx.traits.remove_cv(ctx.traits.get_element_type(type));
}

void DesignatedInitChecker::check(const Type* currentType,
                                  DesignatedInitializerClauseAST* ast) {
  auto targetType = resolveDesignators(currentType, ast->designatorList);
  if (!targetType) return;
  if (!ast->initializer) return;
  if (isDependent(ctx.unit, targetType)) return;

  if (ctx.traits.is_class_or_union(targetType)) {
    auto location = ast->initializer->firstSourceLocation();
    ast->constructorSymbol = ctx.checker.check_class_initializer(
        targetType, ast->initializer, location);
    ast->type = targetType;
    return;
  }

  auto equal = ast_cast<EqualInitializerAST>(ast->initializer);
  auto& initializer = equal ? equal->expression : ast->initializer;
  if (initializer)
    aggregateChecker.checkElementInit(initializer, targetType,
                                      [] { return "designated element"; });

  ast->type = targetType;
}

auto AggregateInitChecker::defaultMemberInitializer(FieldSymbol* field,
                                                    SourceLocation location)
    -> ExpressionAST* {
  ASTRewriter::requireFieldInitializer(ctx.unit, field);
  auto initializer = field->initializer();
  if (!initializer) return nullptr;

  ctx.checker.checkTemporaryBoundToMember(
      field, initializer, "from a default member initializer", location);

  if (auto equal = ast_cast<EqualInitializerAST>(initializer))
    initializer = equal->expression;

  auto pool = ctx.unit->arena();
  initializer = initializer->clone(pool);
  auto fieldType = ctx.traits.remove_cv(field->type());

  if (auto constructor = field->constructor()) {
    auto arguments = constructorArguments(pool, initializer);

    initializer =
        makeClassConstruction(ctx.unit, fieldType, constructor, arguments);
  }

  return makeDefaultInitializer(
      ctx.unit, initializer,
      {.location = location, .scope = ctx.checker.scope(), .entity = field});
}

auto AggregateInitChecker::makeEmptyInitializerList(SourceLocation location)
    -> BracedInitListAST* {
  return makeInitializerList(ctx.unit->arena(), location, location);
}

auto AggregateInitChecker::makeEmptyListInitializer(const Type* type,
                                                    SourceLocation location)
    -> ExpressionAST* {
  auto braced = makeEmptyInitializerList(location);

  if (!type) return braced;

  if (ctx.traits.is_class_or_union(type)) {
    ExpressionAST* initializer = braced;
    ctx.checker.check_list_initialization(
        type, initializer, InitializationKind::kCopyListInitialization);
    return initializer;
  }

  ctx.checker.check_braced_init_list(
      type, braced, InitializationKind::kCopyListInitialization);
  return braced;
}

auto AggregateInitChecker::makeValueInitialization(const Type* type,
                                                   SourceLocation location)
    -> ExpressionAST* {
  if (auto arrayType = type_cast<BoundedArrayType>(type)) {
    auto braced = makeEmptyInitializerList(location);
    braced->type = type;
    braced->valueCategory = ValueCategory::kPrValue;
    braced->implicitElement =
        makeImplicitElement(ctx.traits.remove_cv(arrayType->elementType()),
                            InitializerForm::kParen, location);
    return braced;
  }

  if (!ctx.traits.is_class_or_union(type))
    return makeEmptyListInitializer(type, location);

  List<ExpressionAST*>* arguments = nullptr;
  ExpressionAST* initializer = nullptr;
  auto constructor = ctx.checker.check_class_initializer(type, initializer,
                                                         location, &arguments);

  auto braced = makeEmptyInitializerList(location);
  braced->expressionList = arguments;
  return makeClassConstruction(ctx.unit, type, constructor, braced);
}

auto AggregateInitChecker::makeImplicitInitializer(const Type* type,
                                                   InitializerForm form,
                                                   SourceLocation location)
    -> ExpressionAST* {
  if (form == InitializerForm::kParen)
    return makeValueInitialization(type, location);
  return makeEmptyListInitializer(type, location);
}

auto AggregateInitChecker::makeImplicitElement(const Type* elementType,
                                               InitializerForm form,
                                               SourceLocation location)
    -> VariableSymbol* {
  if (ctx.traits.is_trivially_constructible(elementType)) return nullptr;

  auto element = ctx.control->newVariableSymbol(nullptr, location);
  element->setType(elementType);
  element->setInitializer(makeImplicitInitializer(elementType, form, location));
  return element;
}

auto AggregateInitChecker::implicitElementInitializer(Symbol* element,
                                                      InitializerForm form,
                                                      SourceLocation location)
    -> ExpressionAST* {
  if (auto field = symbol_cast<FieldSymbol>(element)) {
    if (auto initializer = defaultMemberInitializer(field, location))
      return initializer;
  }

  auto type = ctx.traits.aggregate_element_type(element);

  if (type && ctx.traits.is_reference(type)) {
    ctx.error(location, std::format("reference {} is not initialized",
                                    describeAggregateElement(
                                        ctx.traits, element,
                                        ctx.checker.diagnosticPrintOptions())));
    return makeEmptyInitializerList(location);
  }

  return makeImplicitInitializer(type, form, location);
}

void AggregateInitChecker::checkElementDestructor(Symbol* element,
                                                  SourceLocation location) {
  auto type = ctx.traits.aggregate_element_type(element);
  if (!type) return;

  auto field = symbol_cast<FieldSymbol>(element);
  if (field && is_anonymous_union_member(field)) return;

  ctx.checker.checkPotentiallyInvokedDestructor(type, location);
}

void AggregateInitChecker::checkElementInit(ExpressionAST*& expr,
                                            Symbol* element) {
  auto type = ctx.traits.aggregate_element_type(element);
  if (!type) return;

  auto field = symbol_cast<FieldSymbol>(element);

  if (field && is_anonymous_union_member(field)) {
    checkAnonUnionFieldInit(expr, type);
    return;
  }

  checkElementInit(expr, type, [&] {
    return describeAggregateElement(ctx.traits, element,
                                    ctx.checker.diagnosticPrintOptions());
  });
}

template <typename Description>
void AggregateInitChecker::checkElementInit(
    ExpressionAST*& expr, const Type* type, const Description& description,
    InitializationKind initializationKind) {
  elemChecker.initializeElement(expr, type, description, initializationKind);
}

auto AggregateInitChecker::checkParenthesizedAggregate(
    ClassSymbol* classSymbol, const Type* classType,
    List<ExpressionAST*>* expressionList, SourceLocation location)
    -> BracedInitListAST* {
  AggregateInitGuard guard{ctx.checker, classSymbol};
  if (!guard) return nullptr;

  auto elements = ctx.traits.aggregate_elements(classSymbol);

  auto pool = ctx.unit->arena();
  auto normalized = makeInitializerList(pool, location, location, classType);
  normalized->initialization.isParenthesizedAggregate = true;
  ExpressionListBuilder list{pool, normalized->expressionList};
  std::size_t elementIndex = 0;

  for (auto it = expressionList; it; it = it->next) {
    if (ast_cast<DefaultInitializerExpressionAST>(it->value)) break;
    if (ast_cast<DesignatedInitializerClauseAST>(it->value)) {
      ctx.error(it->value->firstSourceLocation(),
                "designators are not permitted in a parenthesized "
                "initializer of an aggregate");
      return nullptr;
    }

    if (elementIndex >= elements.size()) {
      ctx.error(it->value->firstSourceLocation(),
                "excess elements in struct initializer");
      return nullptr;
    }

    auto element = elements[elementIndex];
    checkElementInit(
        it->value, ctx.traits.aggregate_element_type(element),
        [&] {
          return describeAggregateElement(ctx.traits, element,
                                          ctx.checker.diagnosticPrintOptions());
        },
        InitializationKind::kCopyInitialization);
    checkElementDestructor(element, it->value->firstSourceLocation());
    list.append(it->value);
    ++elementIndex;
  }

  ImmediateAggregateInitialization immediate{ctx.checker};
  for (; elementIndex < elements.size(); ++elementIndex) {
    checkElementDestructor(elements[elementIndex], location);
    auto initializer = implicitElementInitializer(
        elements[elementIndex], InitializerForm::kParen, location);
    immediate.useDefaultMemberInitializer(elements[elementIndex], initializer);
    list.append(initializer);
  }

  immediate.evaluate(normalized, classType);
  return normalized;
}

void AggregateInitChecker::checkAnonUnionFieldInit(ExpressionAST*& expr,
                                                   const Type* fieldType) {
  auto classType = type_cast<ClassType>(fieldType);
  if (!classType || !classType->symbol() || !classType->symbol()->isUnion()) {
    return;
  }

  if (auto nested = ast_cast<BracedInitListAST>(expr)) {
    ctx.checker.check_braced_init_list(
        fieldType, nested, InitializationKind::kCopyListInitialization);
    return;
  }

  auto first = firstNonStaticField(classType->symbol());
  if (!first) {
    ctx.error(expr->firstSourceLocation(), "union has no named members");
    return;
  }
  auto firstType = ctx.traits.remove_cv(first->type());
  elemChecker.check(expr, firstType, [&](const Type* sourceType) {
    return std::format(
        "cannot initialize anonymous union member '{}' of "
        "type '{}' with expression of type '{}'",
        to_diag_string(first->name()),
        to_diag_string(firstType, "", ctx.checker.diagnosticPrintOptions()),
        to_diag_string(sourceType, "", ctx.checker.diagnosticPrintOptions()));
  });
}

void AggregateInitChecker::initializeUnionByDefault(ClassSymbol* classSymbol,
                                                    BracedInitListAST* ast) {
  auto pool = ctx.unit->arena();
  auto firstField = firstNonStaticField(classSymbol);
  if (!firstField) return;

  FieldSymbol* variantMember = nullptr;
  for (auto field : views::members(classSymbol) | views::non_static_fields) {
    if (!field->hasInitializer()) continue;
    variantMember = field;
    break;
  }

  if (!variantMember) {
    auto initializer = makeEmptyListInitializer(
        ctx.traits.remove_cv(firstField->type()), ast->lbraceLoc);
    (*initializerExpressionListSlot(ast)) =
        make_list_node<ExpressionAST>(pool, initializer);
    return;
  }

  auto initializer = defaultMemberInitializer(variantMember, ast->lbraceLoc);
  if (!initializer) return;

  ImmediateAggregateInitialization immediate{ctx.checker};
  immediate.useDefaultMemberInitializer(variantMember, initializer);

  if (variantMember == firstField) {
    (*initializerExpressionListSlot(ast)) =
        make_list_node<ExpressionAST>(pool, initializer);
  } else {
    recordUnionInitializer(ast, variantMember,
                           ctx.traits.remove_cv(variantMember->type()),
                           initializer);
  }

  immediate.evaluate(ast, ctx.control->getClassType(classSymbol));
}

void AggregateInitChecker::checkUnion(ClassSymbol* classSymbol,
                                      BracedInitListAST* ast) {
  AggregateInitGuard guard{ctx.checker, classSymbol};
  if (!guard) return;

  if (!(*initializerExpressionListSlot(ast))) {
    initializeUnionByDefault(classSymbol, ast);
    return;
  }

  auto classType = ctx.control->getClassType(classSymbol);
  auto plan = resolveAggregateInitialization(ctx, classType, ast);
  if (!plan || plan->initializedElements.empty()) return;

  const auto& initialized = plan->initializedElements.front();
  auto initializer = initialized.initializer;
  if (!initializer) return;

  checkElementInit(initializer, initialized.element);

  auto pool = ctx.unit->arena();

  if (initialized.index == 0) {
    (*initializerExpressionListSlot(ast)) =
        make_list_node<ExpressionAST>(pool, initializer);
    return;
  }

  auto field = symbol_cast<FieldSymbol>(initialized.element);
  recordUnionInitializer(ast, field, initialized.type, initializer);
}

void AggregateInitChecker::recordUnionInitializer(BracedInitListAST* ast,
                                                  FieldSymbol* field,
                                                  const Type* type,
                                                  ExpressionAST* initializer) {
  auto pool = ctx.unit->arena();
  auto dot = DotDesignatorAST::create(pool);
  dot->identifier = name_cast<Identifier>(field->name());
  dot->symbol = field;

  auto clause = DesignatedInitializerClauseAST::create(pool);
  clause->designatorList = make_list_node<DesignatorAST>(pool, dot);
  clause->initializer = initializer;
  clause->type = type;

  (*initializerExpressionListSlot(ast)) =
      make_list_node<ExpressionAST>(pool, clause);
}

void AggregateInitChecker::checkStruct(ClassSymbol* classSymbol,
                                       BracedInitListAST* ast) {
  AggregateInitGuard guard{ctx.checker, classSymbol};
  if (!guard) return;

  if (hasUnexpandedPackExpansion(ast)) return;

  auto classType = ctx.control->getClassType(classSymbol);
  auto plan = resolveAggregateInitialization(ctx, classType, ast);
  if (!plan) return;

  std::vector<ExpressionAST*> initializers(plan->elements.size(), nullptr);

  for (const auto& initialized : plan->initializedElements) {
    auto initializer = initialized.initializer;
    if (!initializer) continue;
    if (ast_cast<DefaultInitializerExpressionAST>(initializer)) continue;
    checkElementInit(initializer, initialized.element);
    initializers[initialized.index] = initializer;
  }

  auto pool = ctx.unit->arena();
  List<ExpressionAST*>* normalized = nullptr;
  ExpressionListBuilder list{pool, normalized};
  ImmediateAggregateInitialization immediate{ctx.checker};

  for (std::size_t i = 0; i < plan->elements.size(); ++i) {
    auto initializer = initializers[i];
    auto location =
        initializer ? initializer->firstSourceLocation() : ast->lbraceLoc;
    if (!initializer) {
      initializer = implicitElementInitializer(
          plan->elements[i], InitializerForm::kList, ast->lbraceLoc);
      immediate.useDefaultMemberInitializer(plan->elements[i], initializer);
    }

    checkElementDestructor(plan->elements[i], location);
    list.append(initializer);
  }

  (*initializerExpressionListSlot(ast)) = normalized;
  immediate.evaluate(ast, classType);
}

struct ListInitChecker {
  InitContext& ctx;
  ElementInitChecker& elemChecker;
  DesignatedInitChecker& desigChecker;
  AggregateInitChecker& aggregateChecker;

  [[nodiscard]] auto computeBullet(const Type* targetType,
                                   BracedInitListAST* ast,
                                   InitializationKind initializationKind) const
      -> ListInitializationBullet;

  void aggregateInit(const Type* type, BracedInitListAST* ast);

  void singleElementInit(const Type* type, BracedInitListAST* ast,
                         InitializationKind initializationKind);

  void enumerationFromScalar(const Type* type, BracedInitListAST* ast);

  [[nodiscard]] auto referenceFromPrvalue(const Type* type,
                                          BracedInitListAST* ast)
      -> ExpressionAST*;

  void diagnoseIllFormed(const Type* type, BracedInitListAST* ast);

  [[nodiscard]] static auto hasDesignators(BracedInitListAST* ast) -> bool;

  void checkArrayElements(const Type* type, const Type* elementType,
                          BracedInitListAST* ast);

 private:
  [[nodiscard]] auto hasDefaultConstructor(const Type* type) const -> bool;

  [[nodiscard]] auto isLaneAggregate(const Type* type) const -> bool;
  [[nodiscard]] auto initializesLanesFromValue(const Type* type,
                                               ExpressionAST* element) const
      -> bool;
  [[nodiscard]] auto initializesFixedUnderlyingTypeEnumeration(
      const Type* type, ExpressionAST* element) const -> bool;
};

auto ListInitChecker::hasDesignators(BracedInitListAST* ast) -> bool {
  for (auto it = (*initializerExpressionListSlot(ast)); it; it = it->next)
    if (ast_cast<DesignatedInitializerClauseAST>(it->value)) return true;
  return false;
}

auto ListInitChecker::hasDefaultConstructor(const Type* type) const -> bool {
  auto classType = unqualified_cast<ClassType>(type);
  if (!classType || !classType->symbol()) return false;
  return OverloadResolution{ctx.unit}.hasDefaultConstructor(
      classType->symbol()->resolvedDefinition());
}

auto ListInitChecker::initializesFixedUnderlyingTypeEnumeration(
    const Type* type, ExpressionAST* element) const -> bool {
  auto enumType = type_cast<ScopedEnumType>(type);
  if (!enumType) return false;
  auto underlyingType = enumType->underlyingType();
  if (!underlyingType) return false;
  if (!element || !element->type) return false;
  if (!ctx.traits.is_scalar(element->type)) return false;
  return bool(ctx.checker.checkImplicitConversion(element, underlyingType));
}

auto ListInitChecker::isLaneAggregate(const Type* type) const -> bool {
  return ctx.traits.is_vector(type) || ctx.traits.is_complex(type);
}

auto ListInitChecker::initializesLanesFromValue(const Type* type,
                                                ExpressionAST* element) const
    -> bool {
  if (!isLaneAggregate(type) || !element || !element->type) return false;
  auto elementType = ctx.traits.remove_cvref(element->type);
  if (ctx.traits.is_vector(type) != ctx.traits.is_vector(elementType))
    return false;
  if (ctx.traits.is_complex(type) != ctx.traits.is_complex(elementType))
    return false;
  return bool(ctx.checker.checkImplicitConversion(element, type));
}

auto ListInitChecker::computeBullet(const Type* targetType,
                                    BracedInitListAST* ast,
                                    InitializationKind initializationKind) const
    -> ListInitializationBullet {
  const auto designated = hasDesignators(ast);
  auto element = singleInitializerClause(ast);

  if (ctx.traits.is_reference(targetType)) {
    auto referencedType = ctx.traits.remove_reference(targetType);
    if (listReferenceBindingElement(ctx.traits, referencedType, ast))
      return ListInitializationBullet::kSingleElement;
    return ListInitializationBullet::kReferenceToPrvalue;
  }

  const auto type = ctx.traits.remove_cv(targetType);
  if (designated) {
    if (!ctx.traits.is_aggregate(type)) return ListInitializationBullet::kNone;
    return ListInitializationBullet::kDesignatedAggregate;
  }

  if (ctx.traits.is_class_or_union(type) && ctx.traits.is_aggregate(type) &&
      element && element->type) {
    auto elementType = ctx.traits.remove_cvref(element->type);
    if (ctx.traits.is_same(elementType, type) ||
        ctx.traits.is_base_of(type, elementType))
      return ListInitializationBullet::kAggregateFromSameOrDerivedElement;
  }

  if (stringLiteralInitialization(ctx.traits, type, element))
    return ListInitializationBullet::kCharacterArrayFromStringLiteral;

  if (initializesLanesFromValue(type, element))
    return ListInitializationBullet::kSingleElement;

  if (ctx.traits.is_aggregate(type))
    return ListInitializationBullet::kAggregate;

  if (!(*initializerExpressionListSlot(ast)) &&
      ctx.traits.is_class_or_union(type) && hasDefaultConstructor(type))
    return ListInitializationBullet::kEmptyListDefaultConstructor;

  if (ctx.traits.initializer_list_element_type(type))
    return ListInitializationBullet::kInitializerList;

  if (ctx.traits.is_class_or_union(type))
    return ListInitializationBullet::kConstructor;

  if (isDirectInitialization(initializationKind) &&
      initializesFixedUnderlyingTypeEnumeration(type, element))
    return ListInitializationBullet::kEnumerationWithFixedUnderlyingType;

  if (element) return ListInitializationBullet::kSingleElement;

  if (!(*initializerExpressionListSlot(ast)))
    return ListInitializationBullet::kEmptyListValueInitialization;

  return ListInitializationBullet::kNone;
}

void ListInitChecker::aggregateInit(const Type* type, BracedInitListAST* ast) {
  if (auto classType = unqualified_cast<ClassType>(type)) {
    if (!classType->symbol()) return;
    if (classType->isUnion())
      aggregateChecker.checkUnion(classType->symbol(), ast);
    else
      aggregateChecker.checkStruct(classType->symbol(), ast);
    return;
  }

  auto elementType = ctx.traits.remove_cv(ctx.traits.get_element_type(type));
  checkArrayElements(type, elementType, ast);
}

void ListInitChecker::checkArrayElements(const Type* type,
                                         const Type* elementType,
                                         BracedInitListAST* ast) {
  auto plan = resolveAggregateInitialization(ctx, type, ast);
  if (!plan) return;

  ctx.checker.checkPotentiallyInvokedDestructor(elementType, ast->lbraceLoc);

  List<ExpressionAST*>* rebuilt = nullptr;
  ExpressionListBuilder list{ctx.unit->arena(), rebuilt};
  for (const auto& initialized : plan->initializedElements) {
    auto initializer = initialized.initializer;
    if (!initializer) continue;

    if (ast_cast<PackExpansionExpressionAST>(initializer)) {
      list.append(initializer);
      continue;
    }

    if (auto designated =
            ast_cast<DesignatedInitializerClauseAST>(initializer)) {
      desigChecker.check(type, designated);
    } else {
      aggregateChecker.checkElementInit(initializer, elementType, [&] {
        if (ctx.traits.is_vector(type)) return std::string("vector element");
        if (ctx.traits.is_complex(type))
          return std::string("complex component");
        return std::string("array element");
      });
    }

    list.append(initializer);
  }

  (*initializerExpressionListSlot(ast)) = rebuilt;
  ast->implicitElement = nullptr;

  auto bounded = type_cast<BoundedArrayType>(type);
  if (!bounded && !type_cast<UnresolvedBoundedArrayType>(type)) return;
  if (hasUnexpandedPackExpansion(ast)) return;
  auto elementCount = bounded ? std::optional{bounded->size()} : std::nullopt;
  if (implicitlyInitializedElements(ctx.unit, ast, elementCount).empty())
    return;

  ast->implicitElement = aggregateChecker.makeImplicitElement(
      elementType, InitializerForm::kList, ast->lbraceLoc);
}

void ListInitChecker::singleElementInit(const Type* type,
                                        BracedInitListAST* ast,
                                        InitializationKind initializationKind) {
  auto& expr = (*initializerExpressionListSlot(ast))->value;

  elemChecker.check(
      expr, ctx.traits.remove_cv(type),
      [&](const Type* sourceType) {
        return std::format(
            "cannot initialize type '{}' with "
            "expression of type '{}'",
            to_diag_string(type, "", ctx.checker.diagnosticPrintOptions()),
            to_diag_string(sourceType, "",
                           ctx.checker.diagnosticPrintOptions()));
      },
      initializationKind);
}

void ListInitChecker::enumerationFromScalar(const Type* type,
                                            BracedInitListAST* ast) {
  auto enumType = type_cast<ScopedEnumType>(type);
  auto underlyingType = enumType->underlyingType();
  auto& expr = (*initializerExpressionListSlot(ast))->value;

  auto source = expr;

  if (!ctx.checker.implicit_conversion(
          expr, underlyingType, InitializationKind::kDirectInitialization)) {
    ctx.error(
        expr->firstSourceLocation(),
        std::format(
            "cannot initialize type '{}' with expression of "
            "type '{}'",
            to_diag_string(type, "", ctx.checker.diagnosticPrintOptions()),
            to_diag_string(source->type, "",
                           ctx.checker.diagnosticPrintOptions())));
    return;
  }

  diagnoseNarrowingListElement(ctx, source, underlyingType);

  auto cast = ImplicitCastExpressionAST::create(ctx.unit->arena());
  cast->expression = expr;
  cast->castKind = ImplicitCastKind::kIntegralConversion;
  cast->type = type;
  cast->valueCategory = ValueCategory::kPrValue;
  expr = cast;
}

auto ListInitChecker::referenceFromPrvalue(const Type* type,
                                           BracedInitListAST* ast)
    -> ExpressionAST* {
  if (isUntypedAfterError(singleInitializerClause(ast))) return ast;

  auto referencedType = ctx.traits.remove_reference(type);

  if (auto unbounded =
          type_cast<UnboundedArrayType>(ctx.traits.remove_cv(referencedType))) {
    std::size_t elementCount = 0;
    if (auto stringInit = stringLiteralInitialization(
            ctx.traits, unbounded, singleInitializerClause(ast));
        stringInit && stringInit->compatible) {
      elementCount = stringInit->elementCount;
    } else if (auto plan =
                   planAggregateInitialization(ctx.unit, unbounded, ast)) {
      elementCount = plan->elementCount.value_or(0);
    }
    referencedType =
        ctx.traits.add_cv(ctx.control->getBoundedArrayType(
                              unbounded->elementType(), elementCount),
                          cv_qualifiers(referencedType));
  }

  StandardConversion conversions{ctx.unit, !ctx.isCxx()};
  conversions.setTypeChecker(&ctx.checker);
  auto binding = conversions.referenceBinding(type, referencedType,
                                              ValueCategory::kPrValue,
                                              NonAddressableDesignation::kNone);

  if (!binding || !*binding) {
    ctx.error(ast->firstSourceLocation(),
              std::format("non-const lvalue reference of type '{}' cannot "
                          "bind to an initializer list temporary",
                          to_diag_string(
                              type, "", ctx.checker.diagnosticPrintOptions())));
    return ast;
  }

  ExpressionAST* temporary = ast;
  ctx.checker.check_list_initialization(
      referencedType, temporary, InitializationKind::kCopyListInitialization);
  temporary->type = referencedType;
  temporary->valueCategory = ValueCategory::kPrValue;
  return temporary;
}

void ListInitChecker::diagnoseIllFormed(const Type* type,
                                        BracedInitListAST* ast) {
  auto it = (*initializerExpressionListSlot(ast));
  if (!it) return;

  if (ast_cast<DesignatedInitializerClauseAST>(it->value)) {
    ctx.error(it->value->firstSourceLocation(),
              "designator in initializer for scalar type");
    return;
  }

  ctx.error(it->next ? it->next->value->firstSourceLocation()
                     : it->value->firstSourceLocation(),
            "excess elements in scalar initializer");
}

struct ClassInitChecker {
  InitContext& ctx;
  ElementInitChecker& elemChecker;
  AggregateInitChecker& aggregateChecker;

  struct Target {
    const Type* type = nullptr;
    ExpressionAST* initializer = nullptr;
    SourceLocation location;
    ClassSymbol* objectClass = nullptr;
    FunctionSymbol* constructor = nullptr;
    ExpressionAST* initializingElement = nullptr;
    List<ExpressionAST*>** argumentList = nullptr;
    bool diagnoseUnresolved = false;
    InitializationKind initializationKind =
        InitializationKind::kDirectInitialization;
    InitializationBullet bullet = InitializationBullet::kNone;
    ListInitializationBullet listBullet = ListInitializationBullet::kNone;
    InitializationStatus status = InitializationStatus::kComplete;

    [[nodiscard]] auto arguments() const -> std::vector<ExpressionAST*> {
      if (initializer) return Initializer{initializer}.arguments();
      std::vector<ExpressionAST*> args;
      if (!argumentList) return args;
      for (auto argument : ListView{*argumentList}) args.push_back(argument);
      return args;
    }

    [[nodiscard]] auto form() const -> InitializerForm {
      if (initializer) return Initializer{initializer}.form();
      return argumentList ? InitializerForm::kParen : InitializerForm::kNone;
    }
  };

  void checkClassInit(Target& target);

 private:
  void checkParenthesizedAggregateInit(Target& target,
                                       ClassSymbol* classSymbol);

  void checkAggregateInit(Target& target);
  void checkUserDefinedConversionInit(Target& target);
  [[nodiscard]] auto checkConstructorInit(Target& target,
                                          ClassSymbol* classSymbol,
                                          bool diagnoseUnresolved)
      -> InitializationStatus;

  void checkNarrowingArguments(const std::vector<ExpressionAST*>& args,
                               FunctionSymbol* constructor);

  [[nodiscard]] auto appendDefaultArguments(Target& target,
                                            FunctionSymbol* constructor)
      -> bool;

  [[nodiscard]] auto argumentListSlot(Target& target, Arena* arena)
      -> List<ExpressionAST*>**;

  void checkInitializerListElements(Target& target,
                                    BracedInitListAST* bracedInitList,
                                    FunctionSymbol* constructor);

  void diagnoseConstructorSelection(const ConstructorResult& resolution,
                                    ClassSymbol* classSymbol,
                                    SourceLocation location,
                                    bool diagnoseUnresolved);
};

void ClassInitChecker::checkClassInit(Target& target) {
  if (!ctx.unit->config().checkTypes) return;

  auto targetType = ctx.traits.remove_cv(target.type);
  auto classType = unqualified_cast<ClassType>(targetType);
  if (!classType || !classType->symbol()) return;
  auto classSymbol = classType->definition();

  const auto isAggregate = ctx.traits.is_aggregate(classType);
  const auto diagnoseUnresolved = !isAggregate && target.diagnoseUnresolved;

  switch (target.bullet) {
    case InitializationBullet::kSameTypePrvalue:
      return;

    case InitializationBullet::kListInitialization: {
      auto diagnose = target.diagnoseUnresolved;
      if (target.listBullet ==
          ListInitializationBullet::kAggregateFromSameOrDerivedElement)
        diagnose = false;
      target.status = checkConstructorInit(target, classSymbol, diagnose);
      return;
    }

    case InitializationBullet::kDefaultInitialization:
    case InitializationBullet::kValueInitializationFromParens:
      target.status =
          checkConstructorInit(target, classSymbol, diagnoseUnresolved);
      return;

    case InitializationBullet::kConstructor:
      target.status =
          checkConstructorInit(target, classSymbol, diagnoseUnresolved);
      if (target.status == InitializationStatus::kDeferred) return;
      if (target.constructor || !isAggregate) return;
      target.status = InitializationStatus::kComplete;
      if (target.form() == InitializerForm::kParen)
        checkParenthesizedAggregateInit(target, classSymbol);
      else
        checkAggregateInit(target);
      return;

    case InitializationBullet::kUserDefinedConversion:
      checkUserDefinedConversionInit(target);
      return;

    default:
      return;
  }
}

void ClassInitChecker::checkParenthesizedAggregateInit(
    Target& target, ClassSymbol* classSymbol) {
  auto slot = initializerExpressionListSlot(target.initializer);
  if (!target.initializer) slot = target.argumentList;
  if (!slot) return;

  auto normalized = aggregateChecker.checkParenthesizedAggregate(
      classSymbol, ctx.traits.remove_cv(target.type), *slot, target.location);
  if (!normalized) return;

  if (target.argumentList && !target.initializer) {
    *target.argumentList = normalized->expressionList;
    return;
  }

  target.initializer = normalized;
}

void ClassInitChecker::checkAggregateInit(Target& target) {
  auto targetType = ctx.traits.remove_cv(target.type);
  auto bracedInitList = Initializer{target.initializer}.bracedInitList();

  if (bracedInitList) {
    ctx.checker.check_braced_init_list(
        targetType, bracedInitList,
        Initializer{target.initializer}.initializationKind());
    return;
  }

  if (auto equal = ast_cast<EqualInitializerAST>(target.initializer);
      equal && equal->expression) {
    elemChecker.check(
        equal->expression, targetType,
        [&](const Type* sourceType) {
          return std::format(
              "cannot initialize type '{}' with expression of type '{}'",
              to_diag_string(targetType, "",
                             ctx.checker.diagnosticPrintOptions()),
              to_diag_string(sourceType, "",
                             ctx.checker.diagnosticPrintOptions()));
        },
        InitializationKind::kCopyInitialization);
  }
}

void ClassInitChecker::checkUserDefinedConversionInit(Target& target) {
  auto initializer = Initializer{target.initializer};
  auto source = initializer.singleExpression();
  if (!source || !source->type) return;
  if (isDependent(ctx.unit, source->type)) return;
  if (isDependent(ctx.unit, target.type)) return;

  InitializerOperand operand{target.initializer, source};

  auto targetType = ctx.traits.remove_cv(target.type);
  auto sequence =
      ctx.checker.checkImplicitConversion(operand.operand(), targetType);

  if (!sequence) {
    if (target.diagnoseUnresolved) {
      auto location = target.location;
      if (!location) location = source->firstSourceLocation();
      diagnoseConversionFailure(
          ctx, InitializedEntity::temporary(targetType, location), source);
    }
    return;
  }

  if (target.diagnoseUnresolved)
    ctx.checker.diagnoseAmbiguousConversion(sequence, operand.operand());

  ctx.checker.applyImplicitConversion(sequence, operand.operand());

  target.initializer = operand.result();

  propagateInitializerType(target.initializer);
}

auto ClassInitChecker::checkConstructorInit(Target& target,
                                            ClassSymbol* classSymbol,
                                            bool diagnoseUnresolved)
    -> InitializationStatus {
  auto args = target.arguments();

  const auto inTemplate = isEnclosedInDependentTemplate(
      ctx.unit, ctx.checker.scope(), /*stopAtConcreteSpecialization=*/true);

  if (inTemplate) {
    if (isEnclosedInDependentTemplate(ctx.unit, classSymbol,
                                      /*stopAtConcreteSpecialization=*/true))
      return InitializationStatus::kDeferred;
    if (target.type && isDependent(ctx.unit, target.type))
      return InitializationStatus::kDeferred;
  }

  for (auto arg : args) {
    if (!arg) continue;
    if (!arg->type) {
      if (inTemplate && !hasConcreteType(ctx.unit, arg))
        return InitializationStatus::kDeferred;
      if (isUntypedAfterError(arg)) return InitializationStatus::kFailed;
      continue;
    }
    if (isDependent(ctx.unit, arg->type))
      return InitializationStatus::kDeferred;
  }

  OverloadResolution overloadRes(ctx.unit);

  auto location = target.location;
  if (!location && target.initializer)
    location = target.initializer->firstSourceLocation();
  if (!location) location = classSymbol->location();

  auto bracedInitList = Initializer{target.initializer}.bracedInitList();

  auto resolution =
      bracedInitList
          ? overloadRes.selectListConstructor(classSymbol, bracedInitList, args,
                                              target.initializationKind)
          : overloadRes.resolveConstructor(classSymbol, args,
                                           target.initializationKind);

  if (resolution.initializingElement) {
    target.constructor = nullptr;
    target.initializingElement = resolution.initializingElement;
    return InitializationStatus::kComplete;
  }

  if (!resolution) {
    diagnoseConstructorSelection(resolution, classSymbol, location,
                                 diagnoseUnresolved);
    return InitializationStatus::kFailed;
  }

  if (address_space(target.type)) {
    ctx.error(location,
              "constructor cannot initialize an object with an address space "
              "qualifier");
    return InitializationStatus::kFailed;
  }

  target.constructor = resolution.selected();
  ctx.checker.checkConstructorAccess(
      target.constructor, target.objectClass ? target.objectClass : classSymbol,
      target.location);
  ctx.checker.useFunction(target.constructor, target.location);

  if (resolution.fromInitializerListConstructor) {
    checkInitializerListElements(target, bracedInitList, target.constructor);
    if (!appendDefaultArguments(target, target.constructor))
      return InitializationStatus::kFailed;
    return InitializationStatus::kComplete;
  }

  if (bracedInitList) checkNarrowingArguments(args, target.constructor);
  applyInitializerConversions(ctx.checker, target.initializer,
                              target.argumentList,
                              resolution.best->conversions);
  if (!appendDefaultArguments(target, target.constructor))
    return InitializationStatus::kFailed;
  return InitializationStatus::kComplete;
}

void ClassInitChecker::diagnoseConstructorSelection(
    const ConstructorResult& resolution, ClassSymbol* classSymbol,
    SourceLocation location, bool diagnoseUnresolved) {
  switch (resolution.failure) {
    case ConstructorSelectionFailure::kNoViableConstructor:
      if (!diagnoseUnresolved) return;
      ctx.error(
          location,
          std::format("no matching constructor for initialization of '{}'",
                      to_diag_string(classSymbol->type(), "",
                                     ctx.checker.diagnosticPrintOptions())));
      reportRejectedConstructors(ctx, resolution);
      return;

    case ConstructorSelectionFailure::kAmbiguous:
      ctx.error(
          location,
          std::format("call to constructor of '{}' is ambiguous",
                      to_diag_string(classSymbol->type(), "",
                                     ctx.checker.diagnosticPrintOptions())));
      for (const auto& candidate : resolution.candidates) {
        if (!candidate.viable || !candidate.symbol) continue;
        ctx.checker.note(
            candidate.symbol->location(),
            std::format("candidate constructor '{}'",
                        to_diag_string(candidate.symbol->type(), "",
                                       ctx.checker.diagnosticPrintOptions())));
      }
      return;

    case ConstructorSelectionFailure::kExplicitInCopyInitialization:
      ctx.error(location,
                "chosen constructor is explicit in copy-initialization");
      ctx.checker.note(resolution.best->symbol->location(),
                       "explicit constructor declared here");
      return;

    case ConstructorSelectionFailure::kNone:
      return;
  }
}

void ClassInitChecker::checkNarrowingArguments(
    const std::vector<ExpressionAST*>& args, FunctionSymbol* constructor) {
  auto parameters = constructor->parameters();

  std::size_t index = 0;
  for (auto argument : args) {
    if (index >= parameters.size()) break;
    diagnoseNarrowingListElement(ctx, argument, parameters[index]->type());
    ++index;
  }
}

auto ClassInitChecker::appendDefaultArguments(Target& target,
                                              FunctionSymbol* constructor)
    -> bool {
  auto params = constructor->parameters();
  if (params.empty()) return true;

  const auto argCount = static_cast<int>(target.arguments().size());
  const auto parameterCount = static_cast<int>(params.size());
  if (argCount >= parameterCount) return true;
  if (required_parameter_count(constructor, parameterCount) > argCount)
    return true;

  auto tail = argumentListSlot(target, ctx.unit->arena());
  if (!tail) return true;

  return ctx.checker.append_default_arguments(constructor, tail,
                                              target.location);
}

auto ClassInitChecker::argumentListSlot(Target& target, Arena* arena)
    -> List<ExpressionAST*>** {
  if (!target.initializer && target.argumentList) return target.argumentList;

  auto initializer = stripImplicitCasts(target.initializer);

  if (auto equal = ast_cast<EqualInitializerAST>(initializer)) {
    if (!equal->expression) return nullptr;
    auto unwrapped = stripImplicitCasts(equal->expression);
    if (auto braced = ast_cast<BracedInitListAST>(unwrapped))
      return braced->initialization.arguments
                 ? &*braced->initialization.arguments
                 : &braced->expressionList;
    target.initializer = makeParenInitializer(
        arena, target.location,
        make_list_node<ExpressionAST>(arena, equal->expression));
    return &ast_cast<ParenInitializerAST>(target.initializer)->expressionList;
  }

  if (auto paren = ast_cast<ParenInitializerAST>(initializer))
    return paren->initialization.arguments ? &*paren->initialization.arguments
                                           : &paren->expressionList;

  if (auto braced = ast_cast<BracedInitListAST>(initializer))
    return braced->initialization.arguments ? &*braced->initialization.arguments
                                            : &braced->expressionList;

  if (initializer) return nullptr;

  target.initializer = makeParenInitializer(arena, target.location, nullptr);
  return &ast_cast<ParenInitializerAST>(target.initializer)->expressionList;
}

void ClassInitChecker::checkInitializerListElements(
    Target& target, BracedInitListAST* bracedInitList,
    FunctionSymbol* constructor) {
  auto ctorParamType = constructor->parameters().front()->type();
  elemChecker.checkInitializerList(ctorParamType, bracedInitList);

  target.initializer = makeParenInitializer(
      ctx.unit->arena(), target.location,
      make_list_node<ExpressionAST>(ctx.unit->arena(), bracedInitList));
}

struct ScalarInitChecker {
  InitContext& ctx;
  ElementInitChecker& elemChecker;

  [[nodiscard]] auto check(ExpressionAST* initializer, const Type* declaredType)
      -> ExpressionAST*;
};

auto ScalarInitChecker::check(ExpressionAST* initializer,
                              const Type* declaredType) -> ExpressionAST* {
  if (!initializer) return initializer;

  if (auto bracedInitList = Initializer{initializer}.bracedInitList()) {
    ctx.checker.check_braced_init_list(
        declaredType, bracedInitList,
        Initializer{initializer}.initializationKind());
    return initializer;
  }

  auto initExpr = Initializer{initializer}.singleExpression();
  if (!initExpr) return initializer;

  InitializerOperand operand{initializer, initExpr};

  auto conversionTargetType = ctx.traits.remove_cv(declaredType);

  elemChecker.check(
      operand.operand(), conversionTargetType,
      [&](const Type* sourceType) {
        return std::format(
            "cannot initialize type '{}' with expression of type '{}'",
            to_diag_string(conversionTargetType, "",
                           ctx.checker.diagnosticPrintOptions()),
            to_diag_string(sourceType, "",
                           ctx.checker.diagnosticPrintOptions()));
      },
      Initializer{initializer}.initializationKind());

  propagateInitializerType(initializer);

  return operand.result();
}

struct ReferenceInitChecker {
  InitContext& ctx;

  [[nodiscard]] auto check(const Type* targetType, ExpressionAST* initializer,
                           SourceLocation location) -> ExpressionAST*;
};

auto ReferenceInitChecker::check(const Type* targetType,
                                 ExpressionAST* initializer,
                                 SourceLocation location) -> ExpressionAST* {
  if (isDependent(ctx.unit, targetType)) return initializer;

  if (!initializer) {
    ctx.error(
        location,
        std::format("reference variable of type '{}' must be initialized",
                    to_diag_string(targetType, "",
                                   ctx.checker.diagnosticPrintOptions())));
    return initializer;
  }

  auto initExpr = Initializer{initializer}.singleExpression();
  if (!initExpr) {
    ctx.error(initializer->firstSourceLocation(),
              "reference initializer must be a single expression");
    return initializer;
  }
  if (isUntypedAfterError(initExpr)) return initializer;

  InitializerOperand operand{initializer, initExpr};

  auto seq = ctx.checker.checkImplicitConversion(operand.operand(), targetType);
  if (!seq) {
    if (initExpr->type && isDependent(ctx.unit, initExpr->type))
      return initializer;

    ctx.error(
        initExpr->firstSourceLocation(),
        std::format("invalid initialization of reference of type '{}' from "
                    "expression of type '{}'",
                    to_diag_string(targetType, "",
                                   ctx.checker.diagnosticPrintOptions()),
                    to_diag_string(initExpr->type, "",
                                   ctx.checker.diagnosticPrintOptions())));
    return initializer;
  }

  ctx.checker.convertInitializer(seq, operand.operand());
  return operand.result();
}

struct InitializationEngine {
  InitContext& ctx;
  ElementInitChecker elemChecker;
  AggregateInitChecker aggregateChecker;
  DesignatedInitChecker desigChecker;
  ClassInitChecker classChecker;
  ListInitChecker listChecker;
  ScalarInitChecker scalarChecker;
  ReferenceInitChecker refChecker;

  explicit InitializationEngine(InitContext& ctx)
      : ctx(ctx),
        elemChecker(ctx),
        aggregateChecker{ctx, elemChecker},
        desigChecker{ctx, aggregateChecker},
        classChecker{ctx, elemChecker, aggregateChecker},
        listChecker{ctx, elemChecker, desigChecker, aggregateChecker},
        scalarChecker{ctx, elemChecker},
        refChecker{ctx} {}

  [[nodiscard]] auto compute(const InitializedEntity& entity,
                             InitializationKind kind, ExpressionAST* expression,
                             List<ExpressionAST*>** arguments)
      -> InitializationSequence;

  [[nodiscard]] auto initialize(const InitializedEntity& entity,
                                InitializationKind kind,
                                ExpressionAST*& expression,
                                List<ExpressionAST*>** arguments = nullptr)
      -> InitializationResult;

  [[nodiscard]] auto apply(InitializationSequence& sequence,
                           const InitializedEntity& entity,
                           ExpressionAST* expression,
                           List<ExpressionAST*>** arguments) -> ExpressionAST*;

  [[nodiscard]] auto diagnose(const InitializationSequence& sequence,
                              const InitializedEntity& entity) -> bool;

  void adoptSingleElement(BracedInitListAST* list);
  void listInitialize(ClassInitChecker::Target& target,
                      BracedInitListAST* list);

 private:
  [[nodiscard]] auto considersConstructors(const Type* destinationType,
                                           InitializationKind kind,
                                           const Initializer& initializer) const
      -> bool;

  [[nodiscard]] auto defaultInitializesNonConstDefaultConstructible(
      const Type* type) const -> bool;

  [[nodiscard]] auto applyClassInitialization(InitializationSequence& sequence,
                                              const InitializedEntity& entity,
                                              ExpressionAST* expression,
                                              List<ExpressionAST*>** arguments)
      -> ExpressionAST*;

  [[nodiscard]] auto applyArrayFromExpressionList(
      InitializationSequence& sequence, const InitializedEntity& entity,
      ExpressionAST* expression) -> ExpressionAST*;

  [[nodiscard]] auto elementwiseConstructor(InitializationKind kind,
                                            const InitializedEntity& entity,
                                            ExpressionAST* source)
      -> FunctionSymbol*;

  [[nodiscard]] auto applyArrayDefaultInitialization(
      InitializationSequence& sequence, const InitializedEntity& entity,
      ExpressionAST* expression) -> ExpressionAST*;
};

auto InitializationEngine::defaultInitializesNonConstDefaultConstructible(
    const Type* type) const -> bool {
  if (!ctx.traits.is_const(type)) return false;
  if (isDependent(ctx.unit, type)) return false;
  return !ctx.traits.is_const_default_constructible(type);
}

auto InitializationEngine::considersConstructors(
    const Type* destinationType, InitializationKind kind,
    const Initializer& initializer) const -> bool {
  if (isDirectInitialization(kind)) return true;
  if (initializer.form() == InitializerForm::kParen) return true;

  auto source = initializer.singleExpression();
  if (!source || !source->type) return false;

  auto sourceType = ctx.traits.remove_cvref(source->type);
  return ctx.traits.is_same(sourceType, destinationType) ||
         ctx.traits.is_base_of(destinationType, sourceType);
}

auto InitializationEngine::compute(const InitializedEntity& entity,
                                   InitializationKind kind,
                                   ExpressionAST* expression,
                                   List<ExpressionAST*>** arguments)
    -> InitializationSequence {
  Initializer initializer{expression};
  InitializationSequence sequence;
  sequence.kind = kind;

  if (ctx.isTargetTypeUnresolved(entity.type())) {
    sequence.failure = InitializationFailure::kUnresolvedDestinationType;
    return sequence;
  }

  if (auto source = initializer.singleExpression();
      source && source->type && isDependent(ctx.unit, source->type)) {
    sequence.failure = InitializationFailure::kDependent;
    return sequence;
  }

  if (!expression && !arguments) {
    if (ctx.traits.is_reference(entity.type())) {
      sequence.failure = InitializationFailure::kReferenceWithoutInitializer;
      return sequence;
    }
    if (ctx.isCxx() &&
        defaultInitializesNonConstDefaultConstructible(entity.type())) {
      sequence.failure = InitializationFailure::kNotConstDefaultConstructible;
      return sequence;
    }
    sequence.bullet = InitializationBullet::kDefaultInitialization;
    sequence.kind = InitializationKind::kDirectInitialization;
    return sequence;
  }

  if (initializer.bracedInitList()) {
    sequence.bullet = InitializationBullet::kListInitialization;
    sequence.kind = asListInitialization(kind);
    return sequence;
  }

  if (ctx.traits.is_reference(entity.type())) {
    sequence.bullet = InitializationBullet::kReferenceBinding;
    return sequence;
  }

  const auto destinationType = ctx.traits.remove_cv(entity.type());

  if (stringLiteralInitialization(ctx.traits, destinationType,
                                  initializer.singleExpression())) {
    sequence.bullet = InitializationBullet::kCharacterArrayFromStringLiteral;
    return sequence;
  }

  const auto form = expression ? initializer.form() : InitializerForm::kParen;
  const auto empty = expression ? initializer.arguments().empty() : !*arguments;
  if (form == InitializerForm::kParen && empty) {
    sequence.bullet = InitializationBullet::kValueInitializationFromParens;
    sequence.kind = InitializationKind::kDirectInitialization;
    return sequence;
  }

  if (ctx.traits.is_array(destinationType)) {
    sequence.bullet = InitializationBullet::kArrayFromExpressionList;
    return sequence;
  }

  if (ctx.traits.is_class_or_union(destinationType)) {
    auto source = expression ? initializer.singleExpression()
                             : initializingPrvalue(ctx.traits, destinationType,
                                                   *arguments);
    if (!entity.isPotentiallyOverlapping() && !entity.isDelegating() &&
        initializesFromSameTypePrvalue(ctx.traits, source, destinationType)) {
      sequence.bullet = InitializationBullet::kSameTypePrvalue;
      return sequence;
    }

    if ((!expression && arguments) ||
        considersConstructors(destinationType, kind, initializer)) {
      sequence.bullet = InitializationBullet::kConstructor;
      return sequence;
    }

    sequence.bullet = InitializationBullet::kUserDefinedConversion;
    return sequence;
  }

  sequence.bullet = InitializationBullet::kStandardConversion;
  return sequence;
}

void InitializationEngine::adoptSingleElement(BracedInitListAST* list) {
  auto element = singleInitializerClause(list);
  if (!element || !element->type) return;
  list->type = element->type;
  list->valueCategory = element->valueCategory;
}

void InitializationEngine::listInitialize(ClassInitChecker::Target& target,
                                          BracedInitListAST* list) {
  auto type = target.type;
  prepareInitializerList(ctx.unit->arena(), list);
  list->type = type;
  if (type && isDependent(ctx.unit, type)) return;
  if (isDependent(ctx.unit, list)) return;

  const auto initializationKind = target.initializationKind;

  target.listBullet = listChecker.computeBullet(type, list, initializationKind);

  const auto objectType =
      ctx.traits.remove_cv(ctx.traits.remove_reference(type));

  switch (target.listBullet) {
    case ListInitializationBullet::kDesignatedAggregate:
    case ListInitializationBullet::kAggregate:
      listChecker.aggregateInit(objectType, list);
      return;

    case ListInitializationBullet::kCharacterArrayFromStringLiteral:
      (void)checkStringLiteralInitialization(ctx, objectType,
                                             singleInitializerClause(list));
      return;

    case ListInitializationBullet::kAggregateFromSameOrDerivedElement:
      classChecker.checkClassInit(target);
      if (!target.constructor && !target.initializingElement) {
        target.status = InitializationStatus::kComplete;
        listChecker.aggregateInit(objectType, list);
      }
      return;

    case ListInitializationBullet::kInitializerList:
      elemChecker.checkInitializerList(objectType, list);
      return;

    case ListInitializationBullet::kEmptyListDefaultConstructor:
    case ListInitializationBullet::kConstructor:
      classChecker.checkClassInit(target);
      return;

    case ListInitializationBullet::kEnumerationWithFixedUnderlyingType:
      listChecker.enumerationFromScalar(objectType, list);
      return;

    case ListInitializationBullet::kSingleElement:
      listChecker.singleElementInit(type, list, initializationKind);
      if (ctx.traits.is_reference(type)) adoptSingleElement(list);
      return;

    case ListInitializationBullet::kReferenceToPrvalue: {
      InitializerOperand operand{target.initializer, list};
      operand.operand() = listChecker.referenceFromPrvalue(type, list);
      target.initializer = operand.result();
      return;
    }

    case ListInitializationBullet::kEmptyListValueInitialization:
      return;

    case ListInitializationBullet::kNone:
      listChecker.diagnoseIllFormed(type, list);
      return;
  }
}

auto InitializationEngine::applyClassInitialization(
    InitializationSequence& sequence, const InitializedEntity& entity,
    ExpressionAST* expression, List<ExpressionAST*>** arguments)
    -> ExpressionAST* {
  ClassInitChecker::Target target{.type = entity.type(),
                                  .initializer = expression,
                                  .location = entity.location(),
                                  .objectClass = entity.objectClass(),
                                  .argumentList = arguments,
                                  .diagnoseUnresolved = true,
                                  .initializationKind = sequence.kind,
                                  .bullet = sequence.bullet};
  classChecker.checkClassInit(target);
  sequence.constructor = target.constructor;
  sequence.status = target.status;
  return target.initializer;
}

auto InitializationEngine::applyArrayDefaultInitialization(
    InitializationSequence& sequence, const InitializedEntity& entity,
    ExpressionAST* expression) -> ExpressionAST* {
  auto elementType =
      ctx.traits.remove_cv(ctx.traits.remove_all_extents(entity.type()));
  if (!ctx.traits.is_class_or_union(elementType)) return expression;

  auto element =
      InitializedEntity::arrayElement(elementType, entity.location());
  return applyClassInitialization(sequence, element, expression, nullptr);
}

auto InitializationEngine::elementwiseConstructor(
    InitializationKind kind, const InitializedEntity& entity,
    ExpressionAST* source) -> FunctionSymbol* {
  auto sourceElementType = ctx.traits.remove_all_extents(source->type);
  auto elementType = ctx.traits.remove_cv(sourceElementType);
  if (!ctx.traits.is_class_or_union(elementType)) return nullptr;

  auto element =
      InitializedEntity::arrayElement(elementType, entity.location());
  auto arena = ctx.unit->arena();
  auto arguments = make_list_node<ExpressionAST>(
      arena, ThisExpressionAST::create(arena, source->valueCategory,
                                       sourceElementType));
  ExpressionAST* initializer = nullptr;
  auto constructor =
      initialize(element, kind, initializer, &arguments).constructor;
  for (auto argument : ListView{arguments})
    ASTRewriter::requireDefinitionsNamedBy(ctx.unit, argument);
  return constructor;
}

auto InitializationEngine::applyArrayFromExpressionList(
    InitializationSequence& sequence, const InitializedEntity& entity,
    ExpressionAST* node) -> ExpressionAST* {
  Initializer initializer{node};
  auto arrayType = ctx.traits.remove_cv(entity.type());
  auto elementType =
      ctx.traits.remove_cv(ctx.traits.get_element_type(arrayType));

  auto source = initializer.singleExpression();
  if (entity.arrayCopyPolicy() == ArrayCopyPolicy::kElementwiseCopyAllowed &&
      isWholeArrayCopy(ctx.traits, source, arrayType)) {
    sequence.constructor =
        elementwiseConstructor(sequence.kind, entity, source);
    InitializerOperand operand{node, source};
    ctx.checker.applyImplicitConversion(
        ctx.checker.checkImplicitConversion(operand.operand(), arrayType),
        operand.operand());
    return operand.result();
  }

  if (initializer.form() != InitializerForm::kParen) {
    ctx.error(node->firstSourceLocation(),
              "array initializer must be an initializer list");
    return node;
  }

  auto slot = initializerExpressionListSlot(node);
  if (!slot) return node;

  for (auto it = *slot; it; it = it->next) {
    if (isDependent(ctx.unit, it->value)) {
      sequence.status = InitializationStatus::kDeferred;
      return node;
    }
  }

  std::size_t elementCount = 0;
  for (auto it = *slot; it; it = it->next) ++elementCount;

  auto bounded = type_cast<BoundedArrayType>(arrayType);
  if (bounded && elementCount > bounded->size()) {
    ctx.error(node->firstSourceLocation(),
              "excess elements in array initializer");
    return node;
  }

  auto pool = ctx.unit->arena();
  auto normalized =
      makeInitializerList(pool, node->firstSourceLocation(),
                          node->lastSourceLocation(), entity.type());
  normalized->initialization.isParenthesizedAggregate = true;
  ExpressionListBuilder list{pool, normalized->expressionList};

  auto element =
      InitializedEntity::arrayElement(elementType, entity.location());

  ctx.checker.checkPotentiallyInvokedDestructor(elementType,
                                                normalized->lbraceLoc);

  for (auto it = *slot; it; it = it->next) {
    aggregateChecker.checkElementInit(
        it->value, elementType, [&] { return element.description(); },
        InitializationKind::kCopyInitialization);
    list.append(it->value);
  }

  if ((bounded && elementCount < bounded->size()) ||
      type_cast<UnresolvedBoundedArrayType>(arrayType)) {
    normalized->implicitElement = aggregateChecker.makeImplicitElement(
        elementType, InitializerForm::kParen, normalized->lbraceLoc);
  }

  return normalized;
}

auto InitializationEngine::apply(InitializationSequence& sequence,
                                 const InitializedEntity& entity,
                                 ExpressionAST* node,
                                 List<ExpressionAST*>** arguments)
    -> ExpressionAST* {
  Initializer initializer{node};
  if (!sequence) return node;

  const auto destinationType = ctx.traits.remove_cv(entity.type());
  const auto initializesClass = ctx.traits.is_class_or_union(destinationType);

  switch (sequence.bullet) {
    case InitializationBullet::kNone:
      return node;

    case InitializationBullet::kReferenceBinding:
      return refChecker.check(entity.type(), node, entity.location());

    case InitializationBullet::kCharacterArrayFromStringLiteral:
      (void)checkStringLiteralInitialization(ctx, entity.type(),
                                             initializer.singleExpression());
      propagateInitializerType(node);
      return node;

    case InitializationBullet::kArrayFromExpressionList:
      return applyArrayFromExpressionList(sequence, entity, node);

    case InitializationBullet::kListInitialization: {
      ClassInitChecker::Target target{
          .type = initializesClass ? destinationType : entity.type(),
          .initializer = node,
          .location = entity.location(),
          .objectClass = entity.objectClass(),
          .argumentList = arguments,
          .diagnoseUnresolved = true,
          .initializationKind = sequence.kind,
          .bullet = sequence.bullet};
      listInitialize(target, initializer.bracedInitList());
      sequence.constructor = target.constructor;
      sequence.status = target.status;
      return target.initializer;
    }

    case InitializationBullet::kDefaultInitialization:
      if (ctx.traits.is_array(destinationType))
        return applyArrayDefaultInitialization(sequence, entity, node);
      if (initializesClass)
        return applyClassInitialization(sequence, entity, node, arguments);
      return node;

    case InitializationBullet::kSameTypePrvalue:
    case InitializationBullet::kConstructor:
    case InitializationBullet::kUserDefinedConversion:
      if (initializesClass)
        return applyClassInitialization(sequence, entity, node, arguments);
      return node;

    case InitializationBullet::kValueInitializationFromParens:
      if (ctx.traits.is_array(destinationType))
        return applyArrayDefaultInitialization(sequence, entity, node);
      if (initializesClass)
        return applyClassInitialization(sequence, entity, node, arguments);
      return node;

    case InitializationBullet::kStandardConversion:
      return scalarChecker.check(node, entity.type());
  }

  return node;
}

auto InitializationEngine::diagnose(const InitializationSequence& sequence,
                                    const InitializedEntity& entity) -> bool {
  switch (sequence.failure) {
    case InitializationFailure::kReferenceWithoutInitializer:
      ctx.error(
          entity.location(),
          std::format("reference variable of type '{}' must be "
                      "initialized",
                      to_diag_string(entity.type(), "",
                                     ctx.checker.diagnosticPrintOptions())));
      return true;
    case InitializationFailure::kNotConstDefaultConstructible:
      ctx.error(
          entity.location(),
          std::format("default-initialization of an object of "
                      "const-qualified type '{}' that is not "
                      "const-default-constructible",
                      to_diag_string(entity.type(), "",
                                     ctx.checker.diagnosticPrintOptions())));
      return true;
    default:
      return false;
  }
}

auto InitializationEngine::initialize(const InitializedEntity& entity,
                                      InitializationKind kind,
                                      ExpressionAST*& expression,
                                      List<ExpressionAST*>** arguments)
    -> InitializationResult {
  prepareInitializerList(ctx.unit->arena(), expression);
  auto sequence = compute(entity, kind, expression, arguments);
  if (!sequence) {
    if (diagnose(sequence, entity)) return {InitializationStatus::kFailed};
    return {InitializationStatus::kDeferred};
  }
  auto written = expression;
  expression = apply(sequence, entity, expression, arguments);
  propagateInitializerType(written);
  return {sequence.status, sequence.constructor};
}

[[nodiscard]] auto resolveAggregateInitialization(
    InitContext& ctx, const Type* aggregateType,
    BracedInitListAST* bracedInitList)
    -> std::optional<AggregateInitializerPlan> {
  AggregateInitializerBuilder builder{ctx.unit, &ctx};
  return builder.build(aggregateType, bracedInitList);
}

void reportRejectedConstructors(InitContext& ctx,
                                const ConstructorResult& resolution) {
  std::vector<std::pair<SourceLocation, std::string>> reported;

  for (const auto& [symbol, rejection] : resolution.rejected) {
    if (!symbol) continue;

    auto reason =
        to_diag_string(rejection, ctx.checker.diagnosticPrintOptions(), symbol);
    std::pair entry{symbol->location(), reason};
    if (std::ranges::contains(reported, entry)) continue;
    reported.push_back(entry);

    ctx.checker.note(
        symbol->location(),
        std::format("candidate constructor not viable: {}", reason));
  }
}
}  // namespace

auto InitializedEntity::variable(const Type* type, Symbol* symbol,
                                 SourceLocation location) -> InitializedEntity {
  return {Kind::kVariable, type, location, symbol};
}

auto InitializedEntity::member(const Type* type, Symbol* symbol,
                               SourceLocation location) -> InitializedEntity {
  return {Kind::kMember, type, location, symbol};
}

auto InitializedEntity::baseClass(const Type* type, ClassSymbol* objectClass,
                                  SourceLocation location)
    -> InitializedEntity {
  InitializedEntity entity{Kind::kBaseClass, type, location};
  entity.objectClass_ = objectClass;
  return entity;
}

auto InitializedEntity::parameter(const Type* type, Symbol* symbol,
                                  SourceLocation location)
    -> InitializedEntity {
  return {Kind::kParameter, type, location, symbol};
}

auto InitializedEntity::arrayElement(const Type* type, SourceLocation location)
    -> InitializedEntity {
  return {Kind::kArrayElement, type, location};
}

auto InitializedEntity::returnObject(const Type* type, SourceLocation location)
    -> InitializedEntity {
  return {Kind::kReturnObject, type, location};
}

PreparedInitialization::PreparedInitialization(TranslationUnit* unit,
                                               ScopeSymbol* scope,
                                               const Type* type,
                                               ExpressionAST* initializer,
                                               InitializationKind kind)
    : type_(type), initializer_(initializer) {
  VariableSymbol object{nullptr};
  object.setType(type);
  SilentDiagnosticsScope silent{unit};
  TypeChecker checker{unit};
  checker.setScope(scope ? scope : unit->globalScope());
  InitContext context{checker};
  auto entity = InitializedEntity::variable(type, &object, {});
  auto sequence = initialize(context, entity, kind, initializer_);
  valid_ =
      !silent.hadError() && sequence.status == InitializationStatus::kComplete;
  constructor_ = sequence.constructor;
}

auto PreparedInitialization::value(ASTInterpreter* interpreter)
    -> std::optional<ConstValue> {
  if (!valid_) return std::nullopt;
  return interpreter->initializationValue(type_, constructor_, initializer_);
}

auto InitializedEntity::exceptionObject(const Type* type,
                                        SourceLocation location)
    -> InitializedEntity {
  return {Kind::kExceptionObject, type, location};
}

auto InitializedEntity::temporary(const Type* type, SourceLocation location)
    -> InitializedEntity {
  return {Kind::kTemporary, type, location};
}

auto InitializedEntity::delegating(const Type* type, SourceLocation location)
    -> InitializedEntity {
  return {Kind::kDelegating, type, location};
}

auto InitializedEntity::isPotentiallyOverlapping() const -> bool {
  if (kind_ == Kind::kBaseClass) return true;
  if (kind_ != Kind::kMember) return false;
  return is_potentially_overlapping_subobject(symbol_);
}

auto InitializedEntity::description() const -> std::string {
  switch (kind_) {
    case Kind::kVariable:
      if (symbol_ && symbol_->name())
        return std::format("variable '{}'", to_diag_string(symbol_->name()));
      return "variable";
    case Kind::kParameter:
      if (symbol_ && symbol_->name())
        return std::format("parameter '{}'", to_diag_string(symbol_->name()));
      return "parameter";
    case Kind::kMember:
      if (symbol_ && symbol_->name())
        return std::format("member '{}'", to_diag_string(symbol_->name()));
      return "anonymous member";
    case Kind::kBaseClass:
      return std::format("base class '{}'", to_diag_string(type_));
    case Kind::kArrayElement:
      return "array element";
    case Kind::kReturnObject:
      return "return value";
    case Kind::kExceptionObject:
      return "exception object";
    case Kind::kDelegating:
      return "delegating constructor";
    case Kind::kTemporary:
      break;
  }
  return std::format("temporary of type '{}'", to_diag_string(type_));
}

Initializer::Initializer(ExpressionAST* node) : node_(node) {}

Initializer::Initializer(NewInitializerAST* node) : node_(node) {}

auto Initializer::unwrapEqual() const -> ExpressionAST* {
  if (auto braced = ast_cast<NewBracedInitializerAST>(node_))
    return braced->bracedInitList;
  auto expr = stripInitializerWrappers(ast_cast<ExpressionAST>(node_));
  if (auto equal = ast_cast<EqualInitializerAST>(expr))
    return stripImplicitCasts(equal->expression);
  return expr;
}

auto Initializer::form() const -> InitializerForm {
  if (!node_) return InitializerForm::kNone;
  if (ast_cast<NewParenInitializerAST>(node_)) return InitializerForm::kParen;
  if (ast_cast<NewBracedInitializerAST>(node_)) return InitializerForm::kList;
  auto expr = stripInitializerWrappers(ast_cast<ExpressionAST>(node_));
  if (ast_cast<ParenInitializerAST>(expr)) return InitializerForm::kParen;
  if (ast_cast<BracedInitListAST>(expr)) return InitializerForm::kList;
  if (auto equal = ast_cast<EqualInitializerAST>(expr)) {
    if (ast_cast<BracedInitListAST>(stripImplicitCasts(equal->expression)))
      return InitializerForm::kList;
    return InitializerForm::kEqual;
  }
  return InitializerForm::kExpression;
}

auto Initializer::clause() const -> ExpressionAST* {
  if (auto braced = ast_cast<NewBracedInitializerAST>(node_))
    return braced->bracedInitList;
  if (auto equal = ast_cast<EqualInitializerAST>(node_))
    return equal->expression;
  return ast_cast<ExpressionAST>(node_);
}

auto Initializer::bracedInitList() const -> BracedInitListAST* {
  if (!node_) return nullptr;
  return ast_cast<BracedInitListAST>(unwrapEqual());
}

auto Initializer::initializationKind() const -> InitializationKind {
  switch (form()) {
    case InitializerForm::kParen:
      return InitializationKind::kDirectInitialization;
    case InitializerForm::kList:
      if (ast_cast<NewBracedInitializerAST>(node_) ||
          ast_cast<BracedInitListAST>(
              stripInitializerWrappers(ast_cast<ExpressionAST>(node_))))
        return InitializationKind::kDirectListInitialization;
      return InitializationKind::kCopyListInitialization;
    case InitializerForm::kNone:
    case InitializerForm::kEqual:
    case InitializerForm::kExpression:
      break;
  }
  return InitializationKind::kCopyInitialization;
}

auto Initializer::singleExpression() const -> ExpressionAST* {
  if (!node_) return nullptr;
  if (auto paren = ast_cast<NewParenInitializerAST>(node_)) {
    auto list = paren->expressionList;
    if (list && !list->next) return list->value;
    return nullptr;
  }
  auto expr = unwrapEqual();
  if (auto paren = ast_cast<ParenInitializerAST>(expr)) {
    auto list = Initializer{paren}.expressionList();
    if (list && !list->next) return list->value;
    return nullptr;
  }
  if (ast_cast<BracedInitListAST>(expr)) return nullptr;
  return expr;
}

auto Initializer::expressionList() const -> List<ExpressionAST*>* {
  if (auto paren = ast_cast<NewParenInitializerAST>(node_))
    return paren->expressionList;
  if (auto braced = ast_cast<NewBracedInitializerAST>(node_))
    return Initializer{braced->bracedInitList}.expressionList();
  auto slot = initializerExpressionListSlot(ast_cast<ExpressionAST>(node_));
  return slot ? *slot : nullptr;
}

auto Initializer::arguments() const -> std::vector<ExpressionAST*> {
  std::vector<ExpressionAST*> args;
  if (auto paren = ast_cast<NewParenInitializerAST>(node_)) {
    for (auto argument : ListView{paren->expressionList})
      args.push_back(argument);
    return args;
  }
  if (auto braced = ast_cast<NewBracedInitializerAST>(node_))
    return Initializer{braced->bracedInitList}.arguments();
  auto expr = unwrapEqual();
  auto slot = initializerExpressionListSlot(expr);
  if (!slot) return expr ? std::vector<ExpressionAST*>{expr} : args;
  for (auto argument : ListView{*slot}) args.push_back(argument);
  return args;
}

auto initializerListSlot(Arena* arena, ExpressionAST* initializer)
    -> List<ExpressionAST*>** {
  auto info = initializerInfo(initializer);
  if (!info) return nullptr;
  if (!info->arguments) {
    auto written = Initializer{initializer}.expressionList();
    info->arguments = nullptr;
    auto tail = &*info->arguments;
    for (auto expression : ListView{written}) {
      *tail = make_list_node(arena, expression);
      tail = &(*tail)->next;
    }
  }
  return &*info->arguments;
}

auto makeDefaultInitializer(TranslationUnit* unit, ExpressionAST* expression,
                            DefaultInitializerContext context)
    -> ExpressionAST* {
  if (!expression) return nullptr;
  auto result = DefaultInitializerExpressionAST::create(unit->arena());
  result->expression = expression;
  result->context = context;
  result->type = expression->type;
  result->valueCategory = expression->valueCategory;
  return result;
}

auto memInitializerClause(Arena* arena, MemInitializerAST* memInitializer)
    -> ExpressionAST* {
  if (memInitializer->initialization.expression)
    return memInitializer->initialization.expression;
  if (auto braced = ast_cast<BracedMemInitializerAST>(memInitializer))
    return braced->bracedInitList;
  auto paren = ast_cast<ParenMemInitializerAST>(memInitializer);
  if (!paren) return nullptr;
  return ParenInitializerAST::create(arena, paren->lparenLoc,
                                     paren->expressionList, paren->rparenLoc,
                                     {}, ValueCategory::kPrValue, nullptr);
}

auto memInitializerListSlot(MemInitializerAST* memInitializer)
    -> List<ExpressionAST*>** {
  if (memInitializer->initialization.expression)
    return initializerExpressionListSlot(
        memInitializer->initialization.expression);
  if (auto paren = ast_cast<ParenMemInitializerAST>(memInitializer))
    return &paren->expressionList;
  if (auto braced = ast_cast<BracedMemInitializerAST>(memInitializer);
      braced && braced->bracedInitList)
    return initializerExpressionListSlot(braced->bracedInitList);
  return nullptr;
}

auto memInitializerArgumentSlots(MemInitializerAST* memInitializer)
    -> std::vector<ExpressionAST**> {
  std::vector<ExpressionAST**> args;
  auto slot = memInitializerListSlot(memInitializer);
  if (!slot) return args;
  for (auto it = *slot; it; it = it->next) args.push_back(&it->value);
  return args;
}

auto memInitializerId(MemInitializerAST* memInitializer) -> UnqualifiedIdAST* {
  if (auto paren = ast_cast<ParenMemInitializerAST>(memInitializer))
    return paren->unqualifiedId;
  if (auto braced = ast_cast<BracedMemInitializerAST>(memInitializer))
    return braced->unqualifiedId;
  return nullptr;
}

auto constantExpressionTarget(ExpressionAST*& initializer) -> ExpressionAST** {
  if (!initializer) return nullptr;
  if (auto equal = ast_cast<EqualInitializerAST>(initializer))
    return &equal->expression;
  if (ast_cast<ParenInitializerAST>(initializer)) return nullptr;
  if (ast_cast<BracedInitListAST>(initializer)) return nullptr;
  return &initializer;
}

auto materializedTemporaryInitializer(const TypeTraits& traits,
                                      ExpressionAST*& initializer)
    -> ExpressionAST** {
  auto slot = &initializer;
  while (auto expression = *slot) {
    if (auto equal = ast_cast<EqualInitializerAST>(expression)) {
      slot = &equal->expression;
      continue;
    }
    if (ast_cast<ParenInitializerAST>(expression) ||
        listInitializedElement(traits, expression)) {
      auto arguments = initializerExpressionListSlot(expression);
      if (!arguments || !*arguments || (*arguments)->next) return nullptr;
      slot = &(*arguments)->value;
      continue;
    }
    if (auto nested = ast_cast<NestedExpressionAST>(expression)) {
      slot = &nested->expression;
      continue;
    }
    if (!is_glvalue(expression)) return slot;
    auto cast = ast_cast<ImplicitCastExpressionAST>(expression);
    if (!cast) return nullptr;
    if (cast->castKind == ImplicitCastKind::kTemporaryMaterializationConversion)
      return &cast->expression;
    if (cast->castKind != ImplicitCastKind::kQualificationConversion &&
        cast->castKind != ImplicitCastKind::kIdentity)
      return nullptr;
    slot = &cast->expression;
  }
  return nullptr;
}

InitContext::InitContext(TypeChecker& checker)
    : checker(checker),
      unit(checker.translationUnit()),
      control(checker.translationUnit()->control()),
      traits(checker.translationUnit()->typeTraits()) {}

auto InitContext::isCxx() const -> bool {
  return unit->language() == LanguageKind::kCXX;
}

void InitContext::error(SourceLocation loc, std::string message) {
  checker.error(loc, std::move(message));
}

void InitContext::warning(SourceLocation loc, std::string message) {
  checker.warning(loc, std::move(message));
}

auto InitContext::isTargetTypeUnresolved(const Type* type) const -> bool {
  if (!type) return true;
  if (isDependent(unit, type)) return true;
  return containsPlaceholderType(type);
}

auto isWholeArrayCopy(const TypeTraits& traits, ExpressionAST* expression,
                      const Type* arrayType) -> bool {
  if (!expression || !expression->type) return false;
  if (!traits.is_array(arrayType)) return false;
  if (ast_cast<BracedInitListAST>(Initializer{expression}.clause()))
    return false;
  if (stringLiteralInitialization(traits, arrayType,
                                  Initializer{expression}.clause()))
    return false;
  return traits.remove_cv(expression->type) == traits.remove_cv(arrayType);
}

namespace {

struct MaterializedTemporaryCollector {
  const TypeTraits& traits;
  std::vector<ExpressionAST*> temporaries;

  void collect(ExpressionAST* expression) {
    if (!expression || !expression->type) return;
    if (auto element = listInitializedElement(traits, expression)) {
      collect(element);
      return;
    }
    if (is_prvalue(expression)) {
      temporaries.push_back(expression);
      return;
    }
    visit(*this, expression);
  }

  template <typename AST>
  void operator()(AST*) {}

  void operator()(ImplicitCastExpressionAST* expression) {
    if (expression->castKind == ImplicitCastKind::kUserDefinedConversion)
      return;
    collect(expression->expression);
  }

  void operator()(NestedExpressionAST* expression) {
    collect(expression->expression);
  }

  void operator()(SubscriptExpressionAST* expression) {
    if (expression->symbol) return;
    auto base = expression->baseExpression;
    if (!base || !traits.is_array(traits.remove_reference(base->type))) return;
    collect(base);
  }

  void operator()(MemberExpressionAST* expression) {
    if (expression->accessOp != TokenKind::T_DOT) return;
    auto field = symbol_cast<FieldSymbol>(expression->symbol);
    if (!field || traits.is_reference(field->type())) return;
    collect(expression->baseExpression);
  }

  void operator()(CppCastExpressionAST* expression) {
    collect(expression->expression);
  }

  void operator()(CastExpressionAST* expression) {
    collect(expression->expression);
  }

  void operator()(ConditionalExpressionAST* expression) {
    collect(expression->iftrueExpression);
    collect(expression->iffalseExpression);
  }

  void operator()(BinaryExpressionAST* expression) {
    if (expression->symbol) return;
    if (expression->op == TokenKind::T_COMMA) {
      collect(expression->rightExpression);
      return;
    }
    if (expression->op != TokenKind::T_DOT_STAR) return;
    if (traits.is_reference(expression->type)) return;
    collect(expression->leftExpression);
  }
};

}  // namespace

auto initializingPrvalue(const TypeTraits& traits, const Type* type,
                         List<ExpressionAST*>* arguments) -> ExpressionAST* {
  if (!arguments || arguments->next) return nullptr;
  if (!initializesFromSameTypePrvalue(traits, arguments->value,
                                      traits.remove_cv(type)))
    return nullptr;
  return arguments->value;
}

auto listInitializedElement(const TypeTraits& traits,
                            ExpressionAST* initializer) -> ExpressionAST* {
  auto list = ast_cast<BracedInitListAST>(initializer);
  if (!list || !list->type) return nullptr;
  auto element = singleInitializerClause(list);
  if (!element || !element->type) return nullptr;
  if (ast_cast<DesignatedInitializerClauseAST>(element)) return nullptr;
  if (element->valueCategory != list->valueCategory) return nullptr;
  if (!traits.is_same(traits.remove_cv(element->type),
                      traits.remove_cv(list->type)))
    return nullptr;
  return element;
}

auto materializedTemporaries(const TypeTraits& traits,
                             ExpressionAST* initializer)
    -> std::vector<ExpressionAST*> {
  MaterializedTemporaryCollector collector{traits};
  collector.collect(initializer);
  return std::move(collector.temporaries);
}

namespace {

struct LifetimeExtendedObjectCollector {
  TypeTraits traits;
  LifetimeExtendedObjects objects;

  void collect(ExpressionAST* expression) {
    if (!expression) return;
    if (is_prvalue(expression)) {
      visit(*this, expression);
      return;
    }
    for (auto temporary : materializedTemporaries(traits, expression)) {
      objects.temporaries.push_back(temporary);
      collect(temporary);
    }
  }

  void collectPrvalue(ExpressionAST* expression) {
    if (expression && is_prvalue(expression)) collect(expression);
  }

  template <typename AST>
  void operator()(AST*) {}

  void operator()(EqualInitializerAST* ast) { collect(ast->expression); }

  void operator()(ConditionalExpressionAST* ast) {
    collect(ast->iftrueExpression);
    collect(ast->iffalseExpression);
  }

  void operator()(BinaryExpressionAST* ast) {
    if (!ast->symbol && ast->op == TokenKind::T_COMMA)
      collect(ast->rightExpression);
  }

  void operator()(DesignatedInitializerClauseAST* ast) {
    collect(ast->initializer);
  }

  void operator()(NestedExpressionAST* ast) { collect(ast->expression); }

  void operator()(CppCastExpressionAST* ast) {
    collectPrvalue(ast->expression);
  }

  void operator()(CastExpressionAST* ast) { collectPrvalue(ast->expression); }

  void operator()(ImplicitCastExpressionAST* ast) {
    if (ast->castKind == ImplicitCastKind::kUserDefinedConversion) return;
    collectPrvalue(ast->expression);
  }

  void operator()(BracedTypeConstructionAST* ast) {
    if (ast->constructorSymbol) return;
    collect(ast->bracedInitList);
  }

  void operator()(BracedInitListAST* ast) {
    if (!ast->type || ast->initialization.isParenthesizedAggregate) return;
    auto elements = Initializer{ast}.expressionList();
    if (traits.initializer_list_element_type(ast->type)) {
      objects.backingArrays.push_back(elements);
    } else if (!traits.is_aggregate(traits.remove_cv(ast->type))) {
      return;
    }
    for (auto element : ListView{elements}) collect(element);
  }
};

}  // namespace

auto lifetimeExtendedObjects(const TypeTraits& traits,
                             ExpressionAST* initializer)
    -> LifetimeExtendedObjects {
  LifetimeExtendedObjectCollector collector{traits};
  collector.collect(initializer);
  return std::move(collector.objects);
}

auto designatedArrayRange(TranslationUnit* unit,
                          SubscriptDesignatorAST* subscript)
    -> std::optional<ArrayElementRange> {
  if (!subscript || !subscript->expression) return std::nullopt;
  auto traits = unit->typeTraits();
  if (!traits.is_integral_or_enum(subscript->expression->type))
    return std::nullopt;
  if (subscript->upperExpression &&
      !traits.is_integral_or_enum(subscript->upperExpression->type))
    return std::nullopt;
  ASTInterpreter interp{unit};
  auto first = interp.evaluate(subscript->expression);
  auto last = subscript->upperExpression
                  ? interp.evaluate(subscript->upperExpression)
                  : first;
  if (!first || !last) return std::nullopt;
  auto begin = interp.toInt(*first);
  auto upper = interp.toInt(*last);
  if (!begin || !upper || *begin < 0 || *upper < *begin) return std::nullopt;
  if (static_cast<std::uintmax_t>(*upper) >=
      std::numeric_limits<std::size_t>::max())
    return std::nullopt;
  return ArrayElementRange{static_cast<std::size_t>(*begin),
                           static_cast<std::size_t>(*upper) + 1};
}

auto implicitlyInitializedElements(TranslationUnit* unit,
                                   BracedInitListAST* list,
                                   std::optional<std::size_t> elementCount)
    -> std::vector<ArrayElementRange> {
  std::vector<ArrayElementRange> explicitRanges;
  std::size_t index = 0;
  for (auto node : ListView{Initializer{list}.expressionList()}) {
    ArrayElementRange range{index, index + 1};
    if (auto designated = ast_cast<DesignatedInitializerClauseAST>(node);
        designated && designated->designatorList) {
      auto subscript =
          ast_cast<SubscriptDesignatorAST>(designated->designatorList->value);
      if (auto designatedRange = designatedArrayRange(unit, subscript))
        range = *designatedRange;
    }
    explicitRanges.push_back(range);
    index = *range.end;
  }
  std::ranges::sort(explicitRanges, {}, &ArrayElementRange::begin);
  std::vector<ArrayElementRange> ranges;
  std::size_t begin = 0;
  for (auto range : explicitRanges) {
    if (range.begin > begin) ranges.push_back({begin, range.begin});
    begin = std::max(begin, *range.end);
  }
  if (!elementCount || begin < *elementCount)
    ranges.push_back({begin, elementCount});
  return ranges;
}

auto singleInitializerClause(BracedInitListAST* bracedInitList)
    -> ExpressionAST* {
  if (!bracedInitList) return nullptr;
  auto elements = Initializer{bracedInitList}.expressionList();
  if (!elements || elements->next) return nullptr;
  return elements->value;
}

auto listReferenceBindingElement(TypeTraits& traits, const Type* referencedType,
                                 BracedInitListAST* list) -> ExpressionAST* {
  auto element = singleInitializerClause(list);
  if (!element || ast_cast<DesignatedInitializerClauseAST>(element))
    return nullptr;
  if (traits.is_function(referencedType)) return element;
  if (traits.is_reference_related(referencedType, element->type))
    return element;
  return nullptr;
}

auto stringLiteralInitialization(const TypeTraits& traits,
                                 const Type* destinationType,
                                 ExpressionAST* source)
    -> std::optional<StringLiteralInitialization> {
  if (!traits.is_array(destinationType)) return std::nullopt;

  auto literal = ast_cast<StringLiteralExpressionAST>(stripParentheses(source));
  if (!literal || !literal->type) return std::nullopt;

  auto literalType = traits.remove_cv(traits.remove_reference(literal->type));
  if (!traits.is_array(literalType)) return std::nullopt;

  StringLiteralInitialization init;
  init.literal = literal;
  init.destinationElementType =
      traits.remove_cv(traits.get_element_type(destinationType));
  init.sourceElementType =
      traits.remove_cv(traits.get_element_type(literalType));

  const auto sameElementType =
      traits.is_same(init.destinationElementType, init.sourceElementType);
  if (!sameElementType && !traits.is_char_type(init.destinationElementType))
    return std::nullopt;

  const auto ordinaryLiteral =
      traits.is_narrow_char_type(init.sourceElementType);
  const auto utf8Literal = type_cast<Char8Type>(init.sourceElementType);

  init.compatible =
      sameElementType ||
      (ordinaryLiteral &&
       traits.is_narrow_char_type(init.destinationElementType)) ||
      (utf8Literal &&
       (type_cast<CharType>(init.destinationElementType) ||
        type_cast<UnsignedCharType>(init.destinationElementType)));

  if (auto sourceArray = type_cast<BoundedArrayType>(literalType)) {
    init.elementCount = sourceArray->size();
    const auto isCxx = traits.unit()->language() == LanguageKind::kCXX;
    init.minimumElements = isCxx ? init.elementCount : init.elementCount - 1;
  }

  if (auto destinationArray = type_cast<BoundedArrayType>(destinationType)) {
    init.bounded = true;
    init.availableElements = destinationArray->size();
  }

  return init;
}

auto planAggregateInitialization(TranslationUnit* unit,
                                 const Type* aggregateType,
                                 BracedInitListAST* bracedInitList)
    -> std::optional<AggregateInitializerPlan> {
  AggregateInitializerBuilder builder{unit, nullptr};
  return builder.build(aggregateType, bracedInitList);
}

void diagnoseNarrowingListElement(InitContext& ctx, ExpressionAST* element,
                                  const Type* targetType) {
  if (!ctx.isCxx()) return;
  if (!element || !element->type) return;
  if (!ctx.traits.is_narrowing_list_element(element, targetType)) return;

  auto source = stripImplicitCasts(element);
  ctx.error(
      element->firstSourceLocation(),
      std::format("narrowing conversion from '{}' to '{}' in "
                  "braced-init-list",
                  to_diag_string(source->type), to_diag_string(targetType)));
}

auto initialize(InitContext& ctx, const InitializedEntity& entity,
                InitializationKind kind, ExpressionAST*& initializer)
    -> InitializationResult {
  return InitializationEngine{ctx}.initialize(entity, kind, initializer);
}

void diagnoseConversionFailure(InitContext& ctx,
                               const InitializedEntity& entity,
                               ExpressionAST* source) {
  if (!source || !source->type) return;
  if (isUntypedAfterError(source)) return;
  if (isDependent(ctx.unit, source->type)) return;
  if (isDependent(ctx.unit, entity.type())) return;
  if (containsPlaceholderType(source->type)) return;

  auto location = entity.location();
  if (!location) location = source->firstSourceLocation();

  auto targetType = ctx.traits.remove_cv(entity.type());

  if (auto classType = unqualified_cast<ClassType>(targetType);
      classType && classType->symbol()) {
    ctx.error(
        location,
        std::format("no viable conversion from '{}' to '{}'",
                    to_diag_string(source->type, "",
                                   ctx.checker.diagnosticPrintOptions()),
                    to_diag_string(targetType, "",
                                   ctx.checker.diagnosticPrintOptions())));

    OverloadResolution overloadRes(ctx.unit);
    reportRejectedConstructors(
        ctx, overloadRes.resolveConstructor(
                 classType->symbol()->resolvedDefinition(), {source},
                 InitializationKind::kCopyInitialization));
    return;
  }

  ctx.error(location,
            std::format("cannot initialize {} of type '{}' with an "
                        "expression of type '{}'",
                        entity.description(),
                        to_diag_string(entity.type(), "",
                                       ctx.checker.diagnosticPrintOptions()),
                        to_diag_string(source->type, "",
                                       ctx.checker.diagnosticPrintOptions())));
}

void TypeChecker::check_braced_init_list(
    const Type* type, BracedInitListAST* ast,
    InitializationKind initializationKind) {
  InitContext ctx{*this};
  InitializationEngine engine{ctx};

  ClassInitChecker::Target target{
      .type = type,
      .initializer = ast,
      .location = ast->firstSourceLocation(),
      .diagnoseUnresolved = true,
      .initializationKind = initializationKind,
      .bullet = InitializationBullet::kListInitialization};

  engine.listInitialize(target, ast);

  auto classType = type_cast<ClassType>(ctx.traits.remove_cv(type));
  if (classType && !ctx.traits.is_aggregate(classType)) {
    ast->type = type;
    ast->valueCategory = ValueCategory::kPrValue;
  }
}

void TypeChecker::check_list_initialization(
    const Type* type, ExpressionAST*& expression,
    InitializationKind initializationKind) {
  auto braced = ast_cast<BracedInitListAST>(expression);
  if (!braced) return;
  InitContext ctx{*this};
  InitializationEngine engine{ctx};
  ClassInitChecker::Target target{
      .type = type,
      .initializer = braced,
      .location = braced->firstSourceLocation(),
      .diagnoseUnresolved = true,
      .initializationKind = initializationKind,
      .bullet = InitializationBullet::kListInitialization};
  engine.listInitialize(target, braced);
  if (!target.constructor) {
    expression = target.initializer;
    return;
  }
  auto arguments = BracedInitListAST::create(unit_->arena());
  arguments->type = type;
  arguments->valueCategory = ValueCategory::kPrValue;
  arguments->lbraceLoc = braced->lbraceLoc;
  arguments->rbraceLoc = braced->rbraceLoc;
  ExpressionListBuilder list{unit_->arena(), arguments->expressionList};
  for (auto argument : Initializer{target.initializer}.arguments()) {
    list.append(argument);
  }
  auto construction =
      makeClassConstruction(unit_, type, target.constructor, braced);
  construction->initialization.expression = arguments;
  expression = construction;
}

auto TypeChecker::check_class_initializer(const Type* targetType,
                                          ExpressionAST*& initializer,
                                          SourceLocation location,
                                          List<ExpressionAST*>** argumentList)
    -> FunctionSymbol* {
  return check_class_initializer(
      InitializedEntity::temporary(targetType, location), initializer,
      argumentList);
}

auto TypeChecker::check_class_initializer(const InitializedEntity& entity,
                                          ExpressionAST*& initializer,
                                          List<ExpressionAST*>** argumentList)
    -> FunctionSymbol* {
  InitContext ctx{*this};
  auto kind = Initializer{initializer}.initializationKind();
  if (!initializer && argumentList)
    kind = InitializationKind::kDirectInitialization;
  return InitializationEngine{ctx}
      .initialize(entity, kind, initializer, argumentList)
      .constructor;
}

}  // namespace cxx
