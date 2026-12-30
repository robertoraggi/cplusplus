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

#include <cxx/access_control.h>
#include <cxx/ast.h>
#include <cxx/ast_rewriter.h>
#include <cxx/binder.h>
#include <cxx/control.h>
#include <cxx/decl.h>
#include <cxx/dependent_types.h>
#include <cxx/diagnostics_client.h>
#include <cxx/function_body.h>
#include <cxx/memory_layout.h>
#include <cxx/name_lookup.h>
#include <cxx/names.h>
#include <cxx/overload_resolution.h>
#include <cxx/preprocessor.h>
#include <cxx/symbols.h>
#include <cxx/translation_unit.h>
#include <cxx/type_checker.h>
#include <cxx/type_traits.h>
#include <cxx/types.h>
#include <cxx/util.h>
#include <cxx/views/symbols.h>

#include <algorithm>
#include <format>
#include <functional>
#include <map>
#include <ranges>
#include <span>
#include <unordered_map>
#include <unordered_set>

namespace cxx {
namespace {
class ImplicitDefinitionScope {
 public:
  ImplicitDefinitionScope(TranslationUnit* unit, FunctionSymbol* function)
      : evaluated_(unit, true),
        deferred_(unit, !function->isDefinitionRequired()) {}

 private:
  TranslationUnit::PotentiallyEvaluatedScope evaluated_;
  TranslationUnit::DeferredDefinitionsScope deferred_;
};
}  // namespace

[[nodiscard]] static auto inheritedConstructorSource(
    FunctionSymbol* constructor) -> FunctionSymbol* {
  auto origin = constructor->inheritedConstructorOrigin();
  return origin ? origin : constructor;
}

[[nodiscard]] static auto declaresInheritedConstructorSource(
    ClassSymbol* base, FunctionSymbol* constructor) -> bool {
  auto source = inheritedConstructorSource(constructor);
  auto primary = source->primaryTemplateSymbol();

  for (auto candidate : base->constructors()) {
    auto candidateSource = inheritedConstructorSource(candidate);
    if (candidateSource->canonical() == source->canonical()) return true;
    if (primary && candidateSource->canonical() == primary->canonical())
      return true;
  }

  return false;
}

[[nodiscard]] static auto boundedArrayExtents(const Type* type)
    -> std::vector<std::size_t> {
  std::vector<std::size_t> extents;
  while (auto arrayType = unqualified_cast<BoundedArrayType>(type)) {
    extents.push_back(arrayType->size());
    type = arrayType->elementType();
  }
  return extents;
}

[[nodiscard]] static auto isComparisonOperator(TokenKind op) -> bool {
  switch (op) {
    case TokenKind::T_EQUAL_EQUAL:
    case TokenKind::T_EXCLAIM_EQUAL:
    case TokenKind::T_LESS:
    case TokenKind::T_LESS_EQUAL:
    case TokenKind::T_GREATER:
    case TokenKind::T_GREATER_EQUAL:
    case TokenKind::T_LESS_EQUAL_GREATER:
      return true;
    default:
      return false;
  }
}

[[nodiscard]] static auto isComparisonOperatorFunction(FunctionSymbol* fn)
    -> bool {
  auto operatorId = name_cast<OperatorId>(fn->name());
  return operatorId && isComparisonOperator(operatorId->op());
}

[[nodiscard]] static auto isFriendDeclaredIn(FunctionSymbol* function,
                                             ClassSymbol* classSymbol) -> bool {
  return function->canonical()->isFriend() && classSymbol->hasFriend(function);
}

[[nodiscard]] static auto virtualBasesInInheritanceGraphOrder(
    ClassSymbol* classSymbol) -> std::vector<ClassSymbol*> {
  struct InheritanceFrame {
    ClassSymbol* classSymbol;
    std::size_t nextBase = 0;
  };

  std::vector<ClassSymbol*> virtualBases;
  std::vector<InheritanceFrame> frames{{classSymbol}};
  while (!frames.empty()) {
    auto& frame = frames.back();
    auto& bases = frame.classSymbol->baseClasses();
    if (frame.nextBase == bases.size()) {
      frames.pop_back();
      continue;
    }
    auto base = bases[frame.nextBase++];
    auto baseClass = resolved_base_class(base);
    if (!baseClass) continue;
    if (base->isVirtual()) {
      if (std::ranges::contains(virtualBases, baseClass)) continue;
      virtualBases.push_back(baseClass);
    }
    if (is_laid_out_without_virtual_base_subobjects(baseClass)) continue;
    frames.push_back({baseClass});
  }
  return virtualBases;
}

[[nodiscard]] static auto indirectPrimaryBasesOf(ClassSymbol* classSymbol)
    -> std::vector<ClassSymbol*> {
  std::vector<ClassSymbol*> primaryBases;
  std::vector<ClassSymbol*> visited{classSymbol};

  for (std::size_t index = 0; index < visited.size(); ++index) {
    for (auto baseClass : visited[index]->baseClasses()) {
      auto base = resolved_base_class(baseClass);
      if (!base) continue;
      if (std::ranges::contains(visited, base)) continue;
      visited.push_back(base);

      auto baseLayout = base->layout();
      if (!baseLayout || !baseLayout->primaryBaseIsVirtual()) continue;
      if (std::ranges::contains(primaryBases, baseLayout->primaryBase()))
        continue;
      primaryBases.push_back(baseLayout->primaryBase());
    }
  }

  return primaryBases;
}

struct [[nodiscard]] Binder::CompleteClass {
  Binder& binder;
  ClassSpecifierAST* ast;
  ClassSymbol* classSymbol;
  Arena* pool;
  std::optional<std::unordered_map<FunctionSymbol*, FunctionSymbol*>>
      inheritedConstructorsByOrigin_;

  CompleteClass(Binder& b, ClassSpecifierAST* a)
      : binder(b), ast(a), classSymbol(a->symbol), pool(b.unit_->arena()) {}

  CompleteClass(Binder& b, ClassSymbol* cls)
      : binder(b), ast(nullptr), classSymbol(cls), pool(b.unit_->arena()) {}

  [[nodiscard]] auto isCapturingClosure() const -> bool {
    return classSymbol->isClosureType() && classSymbol->hasLambdaCapture();
  }

  auto control() const -> Control* { return binder.control(); }

  void recordUserDeclaredConstructors();
  void completeDefinition();
  void complete(DeferredMemberContexts deferred);

  void markComplete();
  auto shouldSynthesizeSpecialMembers() const -> bool;
  void completeSubobjectTypes();
  void synthesizeSpecialMembers();

  auto buildRecordLayout() -> std::expected<bool, std::string>;

  auto newDefaultedFunction(const Name* name, const Type* type)
      -> FunctionSymbol*;
  void attachDeclaration(FunctionSymbol* symbol, UnqualifiedIdAST* id);
  [[nodiscard]] auto makeDestructorId(ClassSymbol* cls) -> DestructorIdAST*;
  auto makeCtorNameId() -> NameIdAST*;
  void addFunctionToClassScope(FunctionSymbol* symbol);
  auto comparisonFunctions(TokenKind op) const -> std::vector<FunctionSymbol*>;
  [[nodiscard]] auto definesDefaultedComparison() const -> bool;
  void synthesizeDefaultedComparisonBodies();
  void synthesizeImplicitEqualityOperators();
  auto declareImplicitEqualityOperator(FunctionSymbol* threeWay)
      -> FunctionSymbol*;
  void synthesizeDefaultedEqualityBodies();
  void synthesizeDefaultedEqualityBody(FunctionSymbol* fn);
  [[nodiscard]] auto hasReferenceOrVariantMembers() const -> bool;
  enum class ComparisonSide { kLeft, kRight };
  struct ComparisonElement {
    Symbol* subobject = nullptr;
    std::span<VariableSymbol* const> indices;
  };
  struct DefaultedThreeWayComparison;
  struct ElementLoops {
    std::vector<ForStatementAST*> loops;
    std::vector<VariableSymbol*> indices;
    ScopeSymbol* scope = nullptr;

    [[nodiscard]] auto enclose(StatementAST* statement) const -> StatementAST*;
  };
  [[nodiscard]] auto comparisonSubobjects(FunctionSymbol* fn)
      -> std::vector<Symbol*>;
  [[nodiscard]] auto elementLoops(TypeChecker& check, ScopeSymbol* scope,
                                  Symbol* subobject, SourceLocation location)
      -> ElementLoops;
  void appendElementLoop(TypeChecker& check, ElementLoops& nest,
                         std::size_t extent, SourceLocation location);
  [[nodiscard]] auto indexValues(std::span<VariableSymbol* const> indices)
      -> std::vector<ExpressionAST*>;
  [[nodiscard]] auto firstElementIndices(Symbol* subobject)
      -> std::vector<ExpressionAST*>;
  [[nodiscard]] auto sizeLiteral(std::size_t value) -> ExpressionAST*;
  [[nodiscard]] auto newBlock(ScopeSymbol* scope, SourceLocation location)
      -> BlockSymbol*;
  [[nodiscard]] auto compoundStatement(
      BlockSymbol* block, std::span<StatementAST* const> statements)
      -> CompoundStatementAST*;
  [[nodiscard]] auto comparisonOperand(FunctionSymbol* fn, ComparisonSide side,
                                       Symbol* subobject,
                                       std::span<ExpressionAST* const> indices)
      -> ExpressionAST*;
  [[nodiscard]] auto returnFalseIfUnequal(TypeChecker& check,
                                          FunctionSymbol* fn,
                                          const ComparisonElement& element)
      -> IfStatementAST*;
  [[nodiscard]] auto boolReturn(TypeChecker& check, bool value)
      -> ReturnStatementAST*;
  [[nodiscard]] auto comparisonObject(FunctionSymbol* fn, ComparisonSide side)
      -> ExpressionAST*;
  [[nodiscard]] auto implicitComparisonObject(FunctionSymbol* fn)
      -> ExpressionAST*;
  [[nodiscard]] auto baseSubobject(ExpressionAST* object, ClassSymbol* base)
      -> ExpressionAST*;
  [[nodiscard]] auto memberSubobject(ExpressionAST* object, FieldSymbol* field)
      -> ExpressionAST*;
  [[nodiscard]] auto arrayElement(ExpressionAST* array, ExpressionAST* index)
      -> ExpressionAST*;
  [[nodiscard]] auto comparisonCategoryType(WellKnownName name) const
      -> const Type*;
  [[nodiscard]] auto checkUsable(TypeChecker& check, ExpressionAST*& expression)
      -> bool;
  [[nodiscard]] auto threeWayCategoryRank(
      TypeChecker& check, FunctionSymbol* fn, Symbol* subobject,
      std::span<const Type* const> categories) -> std::optional<int>;
  void deduceDefaultedThreeWayReturnType(FunctionSymbol* fn);
  void synthesizeDefaultedThreeWayBody(FunctionSymbol* fn);
  void synthesizeDefaultedSecondaryComparisonBodies();
  void synthesizeDefaultedSecondaryComparisonBody(FunctionSymbol* fn,
                                                  TokenKind op);
  [[nodiscard]] auto secondaryComparisonReturn(FunctionSymbol* fn, TokenKind op,
                                               BlockSymbol* block)
      -> ReturnStatementAST*;
  auto hasUserDeclaredAssignmentOperator(bool moveForm) const -> bool;
  void addDefaultConstructor();
  [[nodiscard]] auto isSubobjectMemberUsable(FunctionSymbol* function,
                                             ClassSymbol* subobject,
                                             ClassSymbol* objectClass) const
      -> bool;

  [[nodiscard]] auto completeSubobjectClass(const Type* type) const
      -> ClassSymbol*;
  [[nodiscard]] auto hasUnusableDestructor(ClassSymbol* subobject,
                                           ClassSymbol* objectClass) const
      -> bool;
  [[nodiscard]] auto subobjectIsNotDefaultConstructible(
      const Type* type, ClassSymbol* objectClass = nullptr) const -> bool;
  [[nodiscard]] auto defaultConstructorIsDeleted() const -> bool;
  [[nodiscard]] auto defaultInitializedMemberIsUnusable() const -> bool;
  [[nodiscard]] auto declaresNonConstDefaultConstructibleConstMember(
      FieldSymbol* field) const -> bool;
  void addCopyConstructor();
  void addMoveConstructor();
  void addCopyAssignmentOperator();
  void addMoveAssignmentOperator();
  void selectDestructor();
  void addDestructor();
  void addInheritedConstructors();
  auto declareInheritedConstructor(FunctionSymbol* inherited)
      -> FunctionSymbol*;
  [[nodiscard]] auto inheritedConstructorsByOrigin()
      -> std::unordered_map<FunctionSymbol*, FunctionSymbol*>&;
  [[nodiscard]] auto inheritsConstructorsOf(ClassSymbol* base) const -> bool;
  [[nodiscard]] auto constructorInheritedFrom(ClassSymbol* base,
                                              FunctionSymbol* fn)
      -> FunctionSymbol*;

  struct InheritedFromBase {
    Symbol* subobject = nullptr;
    ClassSymbol* baseClass = nullptr;
    FunctionSymbol* constructor = nullptr;
  };

  [[nodiscard]] auto directBasesInheritedFrom(FunctionSymbol* fn)
      -> std::vector<InheritedFromBase>;
  [[nodiscard]] auto basesInheritedFrom(FunctionSymbol* fn)
      -> std::vector<InheritedFromBase>;
  [[nodiscard]] static auto inheritedConstructorInitializing(
      Symbol* subobject, std::span<const InheritedFromBase> inheritedFrom)
      -> FunctionSymbol*;
  [[nodiscard]] auto inheritedConstructorIsDeleted(FunctionSymbol* fn) -> bool;
  [[nodiscard]] auto inheritedConstructorInitializer(
      FunctionSymbol* fn, const InheritedFromBase& base) -> MemInitializerAST*;
  void synthesizeInheritedConstructorBody(FunctionSymbol* fn);

  void synthesizeStructorVariants();
  auto newStructorVariant(FunctionSymbol* principal) -> FunctionSymbol*;
  auto makeThisExpr() -> ExpressionAST*;
  [[nodiscard]] auto makeSelfExpr() -> ExpressionAST*;
  [[nodiscard]] auto assignedObject(FunctionSymbol* fn) -> ExpressionAST*;
  [[nodiscard]] auto copiedBaseInitializer(Symbol* subobject,
                                           ClassSymbol* baseClass,
                                           ParameterSymbol* source, bool isMove)
      -> MemInitializerAST*;
  [[nodiscard]] auto copiesRepresentation(FieldSymbol* field) const -> bool;
  [[nodiscard]] auto copiedMemberSource(FieldSymbol* field,
                                        ParameterSymbol* source, bool isMove)
      -> ExpressionAST*;
  [[nodiscard]] auto assignsArrayElementwise(FieldSymbol* field,
                                             bool isMove) const -> bool;
  [[nodiscard]] auto arrayMemberAssignment(TypeChecker& check,
                                           FunctionSymbol* fn,
                                           FieldSymbol* field,
                                           ParameterSymbol* source, bool isMove)
      -> StatementAST*;
  [[nodiscard]] auto baseAssignmentStatement(TypeChecker& check,
                                             FunctionSymbol* fn,
                                             ClassSymbol* base,
                                             ParameterSymbol* source,
                                             bool isMove) -> StatementAST*;
  auto makeParamRef(ParameterSymbol* param) -> ExpressionAST*;
  auto makeForwardedParamRef(ParameterSymbol* param) -> ExpressionAST*;
  auto makeQualifier(ClassSymbol* cls) -> NestedNameSpecifierAST*;
  [[nodiscard]] auto typeSpecifier(const Type* type) -> SpecifierAST*;
  [[nodiscard]] auto declarationStatement(VariableSymbol* variable)
      -> StatementAST*;
  [[nodiscard]] auto variableReference(VariableSymbol* variable)
      -> IdExpressionAST*;
  [[nodiscard]] auto variableValue(VariableSymbol* variable) -> ExpressionAST*;
  auto makeStructorCallStatement(FunctionSymbol* callee,
                                 ExpressionAST* objectPtr) -> StatementAST*;
  [[nodiscard]] auto selectSubobjectConstructor(ClassSymbol* subobject,
                                                const Type* type, bool isCopy,
                                                bool isMove) const
      -> FunctionSymbol*;
  void synthesizeCompleteObjectCtor(FunctionSymbol* ctor);
  void synthesizeCompleteObjectDtor(FunctionSymbol* dtor);
  void synthesizeDeletingDtor(FunctionSymbol* dtor);

  void synthesizeMemberwiseBodies();
  void typeFieldInitializers();
  void checkOverriderExceptionSpecifications();
  void checkOverriderImmediacy();
  [[nodiscard]] auto hasNonAssignableSubobject(bool moveForm) const -> bool;
  [[nodiscard]] auto correspondingMember(ClassSymbol* subobject,
                                         FunctionSymbol* fn) const
      -> FunctionSymbol*;
  [[nodiscard]] auto correspondingSubobjectMembers(FunctionSymbol* fn) const
      -> std::vector<FunctionSymbol*>;
  [[nodiscard]] auto subobjectAssignmentIsUnusable(
      const Type* type, bool moveForm, ClassSymbol* objectClass = nullptr) const
      -> bool;
  [[nodiscard]] auto hasNonCopyConstructibleSubobject(bool moveForm) const
      -> bool;
  void deferCopyAndMoveDeletion();
  void determineDeletion(FunctionSymbol* fn);
  void defineDefaultedFunction(FunctionSymbol* fn);
  auto ensureSourceParameter(FunctionSymbol* fn) -> ParameterSymbol*;
  auto makeSourceSubobjectRef(ExpressionAST* expr, const Type* type,
                              bool isMove) -> ExpressionAST*;
  void synthesizeDefaultConstructorBody(FunctionSymbol* fn);
  void synthesizeCopyMoveCtorBody(FunctionSymbol* fn, bool isMove);
  void synthesizeCopyMoveAssignBody(FunctionSymbol* fn, bool isMove);
};

void Binder::completeForMemberContexts(ClassSpecifierAST* ast) {
  if (!ast || !ast->symbol) return;
  if (ast->symbol->isComplete()) return;
  if (isEnclosedInDependentTemplate(unit_, ast->symbol, true)) return;

  CompleteClass{*this, ast}.completeDefinition();
  ast->symbol->setComplete(true);
}

void Binder::complete(ClassSpecifierAST* ast, DeferredMemberContexts deferred) {
  CompleteClass{*this, ast}.complete(deferred);
}

void Binder::completeFieldInitializers(ClassSymbol* classSymbol) {
  CompleteClass{*this, classSymbol}.typeFieldInitializers();
}

void Binder::complete(ClassSymbol* classSymbol) {
  CompleteClass{*this, classSymbol}.complete({});
}

auto Binder::inheritedConstructorFor(ClassSymbol* classSymbol,
                                     FunctionSymbol* baseConstructor)
    -> FunctionSymbol* {
  if (!classSymbol || !baseConstructor) return nullptr;
  classSymbol = classSymbol->resolvedDefinition();

  CompleteClass completeClass{*this, classSymbol};
  auto symbol = completeClass.declareInheritedConstructor(baseConstructor);
  if (!symbol) return nullptr;

  synthesizeCompleteObjectCtor(symbol);
  completeClass.synthesizeInheritedConstructorBody(symbol);
  return symbol;
}

void Binder::synthesizeCompleteObjectCtor(FunctionSymbol* ctor) {
  if (!ctor || !ctor->isConstructor()) return;
  if (unit_->typeTraits().is_deleted_function(ctor)) return;
  if (!type_cast<FunctionType>(ctor->type())) return;

  auto classSymbol = symbol_cast<ClassSymbol>(ctor->parent());
  if (!classSymbol) return;
  classSymbol = classSymbol->resolvedDefinition();
  if (classSymbol->isAbstract()) return;

  auto layout = classSymbol->layout();
  if (!layout || layout->virtualBases().empty()) return;

  CompleteClass{*this, classSymbol}.synthesizeCompleteObjectCtor(ctor);
}

void Binder::synthesizeDefaultedMemberBody(FunctionSymbol* fn) {
  if (!fn) return;

  auto def = fn->declaration();
  if (!def || !ast_cast<DefaultFunctionBodyAST>(def->functionBody)) return;

  auto classSymbol = symbol_cast<ClassSymbol>(fn->parent());
  if (!classSymbol && fn->canonical()->isFriend()) {
    auto parameters = fn->parameters();
    if (parameters.empty()) return;
    auto classType =
        unqualified_cast<ClassType>(traits.remove_cvref(parameters[0]->type()));
    if (!classType || !classType->symbol()) return;
    classSymbol = classType->symbol()->resolvedDefinition();
    if (!isFriendDeclaredIn(fn, classSymbol)) return;
  }
  if (!classSymbol) return;
  classSymbol = classSymbol->resolvedDefinition();

  CompleteClass cc{*this, classSymbol};
  const auto userProvided = traits.is_user_provided(fn);
  if (userProvided) cc.determineDeletion(fn);
  cc.defineDefaultedFunction(fn);

  if (!userProvided || !fn->isDeleted()) return;
  auto declaratorId = getDeclaratorId(def->declarator);
  if (!declaratorId) return;
  error(declaratorId->unqualifiedId->firstSourceLocation(),
        "a user-provided explicitly-defaulted function shall not be "
        "implicitly defined as deleted");
}

void Binder::CompleteClass::defineDefaultedFunction(FunctionSymbol* fn) {
  if (binder.traits.is_deleted_function(fn)) return;

  if (auto operatorId = name_cast<OperatorId>(fn->name());
      operatorId && isComparisonOperator(operatorId->op())) {
    if (operatorId->op() == TokenKind::T_EQUAL_EQUAL) {
      synthesizeDefaultedEqualityBody(fn);
    } else if (operatorId->op() == TokenKind::T_LESS_EQUAL_GREATER) {
      deduceDefaultedThreeWayReturnType(fn);
      synthesizeDefaultedThreeWayBody(fn);
    } else {
      synthesizeDefaultedSecondaryComparisonBody(fn, operatorId->op());
    }
    return;
  }

  auto canon = fn->canonical();
  if (classSymbol->isUnion() && !classSymbol->isDefaultConstructor(canon))
    return;

  if (fn->inheritedConstructor())
    synthesizeInheritedConstructorBody(fn);
  else if (classSymbol->isDefaultConstructor(canon))
    synthesizeDefaultConstructorBody(fn);
  else if (classSymbol->isCopyConstructor(canon))
    synthesizeCopyMoveCtorBody(fn, /*isMove=*/false);
  else if (classSymbol->isMoveConstructor(canon))
    synthesizeCopyMoveCtorBody(fn, /*isMove=*/true);
  else if (classSymbol->isCopyAssignmentOperator(canon))
    synthesizeCopyMoveAssignBody(fn, /*isMove=*/false);
  else if (classSymbol->isMoveAssignmentOperator(canon))
    synthesizeCopyMoveAssignBody(fn, /*isMove=*/true);
}

void Binder::CompleteClass::markComplete() { classSymbol->setComplete(true); }

auto Binder::CompleteClass::shouldSynthesizeSpecialMembers() const -> bool {
  return binder.isCxx();
}

void Binder::CompleteClass::synthesizeSpecialMembers() {
  const bool userDeclaredCopyConstructor = classSymbol->copyConstructor();
  const bool userDeclaredMoveConstructor = classSymbol->moveConstructor();
  const bool userDeclaredCopyAssignment =
      hasUserDeclaredAssignmentOperator(/*moveForm=*/false);
  const bool userDeclaredMoveAssignment =
      hasUserDeclaredAssignmentOperator(/*moveForm=*/true);
  const bool userDeclaredDestructor = classSymbol->destructor();

  const bool suppressMoveMembers =
      userDeclaredCopyConstructor || userDeclaredMoveConstructor ||
      userDeclaredCopyAssignment || userDeclaredMoveAssignment ||
      userDeclaredDestructor;

  const bool deleteCopyMembers =
      userDeclaredMoveConstructor || userDeclaredMoveAssignment;

  if (isCapturingClosure()) {
    if (auto defaultConstructor = classSymbol->defaultConstructor()) {
      defaultConstructor->setDeleted(true);
    }
  } else {
    addDefaultConstructor();
    if (auto defaultConstructor = classSymbol->defaultConstructor();
        defaultConstructor && defaultConstructor->isDefaulted())
      determineDeletion(defaultConstructor);
  }

  addCopyConstructor();
  if (!userDeclaredCopyConstructor && deleteCopyMembers) {
    if (auto copyConstructor = classSymbol->copyConstructor())
      copyConstructor->setDeleted(true);
  }

  if (!suppressMoveMembers) addMoveConstructor();

  addCopyAssignmentOperator();
  if (!userDeclaredCopyAssignment &&
      (isCapturingClosure() || deleteCopyMembers)) {
    if (auto copyAssignment = classSymbol->copyAssignmentOperator())
      copyAssignment->setDeleted(true);
  }

  if (!isCapturingClosure() && !suppressMoveMembers)
    addMoveAssignmentOperator();

  deferCopyAndMoveDeletion();

  addDestructor();

  addInheritedConstructors();
}

void Binder::CompleteClass::deferCopyAndMoveDeletion() {
  FunctionSymbol* members[] = {classSymbol->copyConstructor(),
                               classSymbol->moveConstructor(),
                               classSymbol->copyAssignmentOperator(),
                               classSymbol->moveAssignmentOperator()};
  for (auto member : members) {
    if (!member || !member->isDefaulted() || member->isDeleted()) continue;
    member->setDeferredDeletion(true);
  }
}

void Binder::CompleteClass::determineDeletion(FunctionSymbol* fn) {
  if (classSymbol->isDefaultConstructor(fn)) {
    fn->setDeleted(defaultConstructorIsDeleted());
  } else if (classSymbol->isCopyConstructor(fn)) {
    fn->setDeleted(hasNonCopyConstructibleSubobject(/*moveForm=*/false));
  } else if (classSymbol->isMoveConstructor(fn)) {
    fn->setDeleted(hasNonCopyConstructibleSubobject(/*moveForm=*/true));
  } else if (classSymbol->isCopyAssignmentOperator(fn)) {
    fn->setDeleted(hasNonAssignableSubobject(/*moveForm=*/false));
  } else if (classSymbol->isMoveAssignmentOperator(fn)) {
    fn->setDeleted(hasNonAssignableSubobject(/*moveForm=*/true));
  }
}

auto Binder::CompleteClass::correspondingMember(ClassSymbol* subobject,
                                                FunctionSymbol* fn) const
    -> FunctionSymbol* {
  if (fn->isDestructor()) return subobject->destructor();
  if (classSymbol->isDefaultConstructor(fn))
    return subobject->defaultConstructor();
  if (classSymbol->isCopyConstructor(fn)) return subobject->copyConstructor();
  if (classSymbol->isMoveConstructor(fn)) return subobject->moveConstructor();
  if (classSymbol->isCopyAssignmentOperator(fn))
    return subobject->copyAssignmentOperator();
  if (classSymbol->isMoveAssignmentOperator(fn))
    return subobject->moveAssignmentOperator();
  return nullptr;
}

auto Binder::CompleteClass::correspondingSubobjectMembers(
    FunctionSymbol* fn) const -> std::vector<FunctionSymbol*> {
  std::vector<FunctionSymbol*> members;
  if (auto inherited = fn->inheritedConstructor()) members.push_back(inherited);

  auto addMemberOf = [&](const Type* type) {
    auto classType = unqualified_cast<ClassType>(type);
    if (!classType || !classType->symbol()) return;
    auto subobject = classType->symbol()->resolvedDefinition();
    if (!subobject->isComplete()) return;
    if (auto member = correspondingMember(subobject, fn))
      members.push_back(member);
  };

  for (auto base : classSymbol->baseClasses()) {
    if (auto baseClass = resolved_base_class(base))
      addMemberOf(baseClass->type());
  }

  for (auto field : views::members(classSymbol) | views::non_static_fields)
    addMemberOf(binder.traits.remove_all_extents(field->type()));

  return members;
}

auto Binder::subobjectMembersFirst(FunctionSymbol* fn,
                                   UndecidedProperty isUndecided)
    -> std::vector<FunctionSymbol*> {
  struct Pending {
    FunctionSymbol* function = nullptr;
    bool awaitsSubobjects = false;
  };

  std::vector<FunctionSymbol*> ordered;
  std::unordered_set<FunctionSymbol*> examined;
  std::vector<Pending> pending{{fn}};

  while (!pending.empty()) {
    auto [function, awaitsSubobjects] = pending.back();
    if (awaitsSubobjects) {
      pending.pop_back();
      ordered.push_back(function);
      continue;
    }

    auto classSymbol = symbol_cast<ClassSymbol>(function->parent());
    if (!classSymbol || !(function->*isUndecided)() ||
        !examined.insert(function).second) {
      pending.pop_back();
      continue;
    }

    pending.back().awaitsSubobjects = true;
    CompleteClass completeClass{*this, classSymbol->resolvedDefinition()};
    for (auto member : completeClass.correspondingSubobjectMembers(function))
      pending.push_back({member});
  }

  return ordered;
}

void Binder::completeDeferredDeletion(FunctionSymbol* fn) {
  if (!fn) return;
  completePendingDefaultedComparison(fn);
  if (!fn->hasDeferredDeletion()) return;

  for (auto member :
       subobjectMembersFirst(fn, &FunctionSymbol::hasDeferredDeletion)) {
    if (!member->hasDeferredDeletion()) continue;
    member->setDeferredDeletion(false);
    auto classSymbol = symbol_cast<ClassSymbol>(member->parent());
    CompleteClass{*this, classSymbol->resolvedDefinition()}.determineDeletion(
        member);
  }
}

auto TypeTraits::is_deleted_function(FunctionSymbol* function) const -> bool {
  if (!function) return false;
  Binder{unit_}.completeDeferredDeletion(function);
  return function->isDeleted();
}

auto TypeTraits::is_excluded_defaulted_move_member(
    FunctionSymbol* function) const -> bool {
  if (!function || !function->isDefaulted()) return false;
  auto classSymbol = symbol_cast<ClassSymbol>(function->parent());
  if (!classSymbol) return false;
  classSymbol = classSymbol->resolvedDefinition();
  if (!classSymbol->isMoveConstructor(function) &&
      !classSymbol->isMoveAssignmentOperator(function))
    return false;
  return is_deleted_function(function);
}

void Binder::CompleteClass::addInheritedConstructors() {
  auto overloadSet = classSymbol->constructorOverloadSet();
  if (overloadSet->usingDeclarations().empty()) return;

  for (auto inherited : overloadSet->functions()) {
    if (inherited->isTemplatePattern()) continue;
    (void)declareInheritedConstructor(inherited);
  }
}

auto Binder::CompleteClass::inheritedConstructorsByOrigin()
    -> std::unordered_map<FunctionSymbol*, FunctionSymbol*>& {
  if (inheritedConstructorsByOrigin_) return *inheritedConstructorsByOrigin_;

  auto& byOrigin = inheritedConstructorsByOrigin_.emplace();
  for (auto existing : classSymbol->declaredConstructors()) {
    if (auto origin = existing->inheritedConstructorOrigin())
      byOrigin.try_emplace(origin->canonical(), existing);
  }
  return byOrigin;
}

auto Binder::CompleteClass::declareInheritedConstructor(
    FunctionSymbol* inherited) -> FunctionSymbol* {
  auto base = symbol_cast<ClassSymbol>(inherited->parent());
  if (!base || base->resolvedDefinition() == classSymbol) return nullptr;

  auto inheritedType = type_cast<FunctionType>(inherited->type());
  if (!inheritedType) return nullptr;

  auto origin = inheritedConstructorSource(inherited)->canonical();
  auto [declared, isNew] = inheritedConstructorsByOrigin().try_emplace(origin);
  if (!isNew) return declared->second;

  auto symbol = newDefaultedFunction(classSymbol->name(), inherited->type());
  declared->second = symbol;
  symbol->setInheritedConstructor(inherited);
  symbol->setInheritedConstructorOrigin(inheritedConstructorSource(inherited));
  symbol->setExplicit(inherited->isExplicit());
  symbol->setConstexpr(inherited->isConstexpr());

  auto params = control()->newFunctionParametersSymbol(symbol, {});
  symbol->addSymbol(params);

  std::vector<ParameterSymbol*> sourceParameters;
  if (auto sourceScope = inherited->functionParameters()) {
    for (auto source : views::members(sourceScope) | views::parameters)
      sourceParameters.push_back(source);
  }

  std::size_t position = 0;
  for (auto parameterType : inheritedType->parameterTypes()) {
    auto param = control()->newParameterSymbol(params, symbol->location());
    param->setType(parameterType);
    if (position < sourceParameters.size()) {
      param->setName(sourceParameters[position]->name());
      binder.inheritDefaultArgument(param, sourceParameters[position]);
    }
    params->addSymbol(param);
    ++position;
  }

  classSymbol->addConstructor(symbol);
  attachDeclaration(symbol, makeCtorNameId());
  symbol->setDeleted(inheritedConstructorIsDeleted(symbol));
  return symbol;
}

auto Binder::CompleteClass::inheritsConstructorsOf(ClassSymbol* base) const
    -> bool {
  auto constructors = base->constructorOverloadSet();
  return std::ranges::any_of(
      classSymbol->constructorOverloadSet()->usingDeclarations(),
      [&](UsingDeclarationSymbol* usingDeclaration) {
        return usingDeclaration->target() == constructors;
      });
}

auto Binder::CompleteClass::constructorInheritedFrom(ClassSymbol* base,
                                                     FunctionSymbol* fn)
    -> FunctionSymbol* {
  auto declaredInBase = [&](FunctionSymbol* constructor) {
    auto declaringClass = constructor->enclosingClass();
    return declaringClass && declaringClass->resolvedDefinition() == base;
  };

  auto inherited = fn->inheritedConstructor();
  if (declaredInBase(inherited)) return inherited;

  auto source = inheritedConstructorSource(fn);
  if (declaredInBase(source)) return source;

  for (auto constructor : base->declaredConstructors()) {
    if (inheritedConstructorSource(constructor)->canonical() ==
        source->canonical())
      return constructor;
  }

  if (!declaresInheritedConstructorSource(base, source)) return nullptr;
  return binder.inheritedConstructorFor(base, source);
}

auto Binder::CompleteClass::directBasesInheritedFrom(FunctionSymbol* fn)
    -> std::vector<InheritedFromBase> {
  std::vector<InheritedFromBase> bases;
  for (auto baseClass : classSymbol->baseClasses()) {
    auto base = resolved_base_class(baseClass);
    if (!base || !inheritsConstructorsOf(base)) continue;
    if (auto constructor = constructorInheritedFrom(base, fn))
      bases.push_back({baseClass, base, constructor});
  }
  return bases;
}

auto Binder::CompleteClass::basesInheritedFrom(FunctionSymbol* fn)
    -> std::vector<InheritedFromBase> {
  auto bases = directBasesInheritedFrom(fn);

  std::unordered_set<ClassSymbol*> virtualBases;
  for (const auto& base : bases) {
    if (auto virtualBase = virtual_base_subobject_class(base.subobject))
      virtualBases.insert(virtualBase);
  }

  std::unordered_set<ClassSymbol*> visited;
  auto pending = bases;
  while (!pending.empty()) {
    auto derived = pending.back();
    pending.pop_back();
    if (!derived.baseClass->hasVirtualBaseSubobjects()) continue;
    if (!derived.constructor->inheritedConstructorOrigin()) continue;
    if (!visited.insert(derived.baseClass).second) continue;

    CompleteClass derivedClass{binder, derived.baseClass};
    for (const auto& base :
         derivedClass.directBasesInheritedFrom(derived.constructor)) {
      pending.push_back(base);
      auto virtualBase = virtual_base_subobject_class(base.subobject);
      if (!virtualBase || !virtualBases.insert(virtualBase).second) continue;
      bases.push_back({virtualBase, virtualBase, base.constructor});
    }
  }
  return bases;
}

auto Binder::CompleteClass::inheritedConstructorInitializing(
    Symbol* subobject, std::span<const InheritedFromBase> inheritedFrom)
    -> FunctionSymbol* {
  auto virtualBase = virtual_base_subobject_class(subobject);
  for (const auto& inherited : inheritedFrom) {
    if (inherited.subobject == subobject) return inherited.constructor;
    if (!virtualBase) continue;
    if (virtual_base_subobject_class(inherited.subobject) == virtualBase)
      return inherited.constructor;
  }
  return nullptr;
}

auto Binder::CompleteClass::inheritedConstructorIsDeleted(FunctionSymbol* fn)
    -> bool {
  auto inheritedFrom = basesInheritedFrom(fn);
  if (inheritedFrom.empty()) return false;

  auto& traits = binder.traits;
  for (const auto& inherited : inheritedFrom) {
    if (traits.is_deleted_function(inherited.constructor)) return true;
  }

  for (auto base : classSymbol->baseClasses()) {
    auto baseClass = resolved_base_class(base);
    if (!baseClass) continue;

    if (!inheritedConstructorInitializing(base, inheritedFrom)) {
      if (subobjectIsNotDefaultConstructible(baseClass->type(), classSymbol))
        return true;
      continue;
    }

    if (auto subobject = completeSubobjectClass(baseClass->type());
        subobject && hasUnusableDestructor(subobject, classSymbol))
      return true;
  }

  return defaultInitializedMemberIsUnusable();
}

auto Binder::CompleteClass::inheritedConstructorInitializer(
    FunctionSymbol* fn, const InheritedFromBase& base) -> MemInitializerAST* {
  auto init = ParenMemInitializerAST::create(pool);
  if (auto id = name_cast<Identifier>(base.baseClass->name()))
    init->unqualifiedId = NameIdAST::create(pool, id);
  init->symbol = base.subobject;
  init->constructor = base.constructor;

  auto argsTail = &init->expressionList;
  for (auto param :
       views::members(fn->functionParameters()) | views::parameters) {
    *argsTail =
        make_list_node<ExpressionAST>(pool, makeForwardedParamRef(param));
    argsTail = &(*argsTail)->next;
  }
  return init;
}

void Binder::CompleteClass::synthesizeInheritedConstructorBody(
    FunctionSymbol* fn) {
  auto def = fn->declaration();
  if (!def || !ast_cast<DefaultFunctionBodyAST>(def->functionBody)) return;
  if (fn->isDeleted()) return;

  auto bases = basesInheritedFrom(fn);
  if (bases.empty()) return;
  fn->setInheritedConstructor(bases.front().constructor);

  auto body = CompoundStatementFunctionBodyAST::create(pool);
  auto initializersTail = &body->memInitializerList;
  for (const auto& base : bases) {
    *initializersTail = make_list_node<MemInitializerAST>(
        pool, inheritedConstructorInitializer(fn, base));
    initializersTail = &(*initializersTail)->next;
  }
  body->statement = CompoundStatementAST::create(pool);
  def->functionBody = body;

  TypeChecker check{binder.unit_};
  check.setScope(fn);
  check.setReportErrors(false);

  ImplicitDefinitionScope implicitDefinition{binder.unit_, fn};
  check.check_mem_initializers(body);
}

auto Binder::CompleteClass::buildRecordLayout()
    -> std::expected<bool, std::string> {
  return binder.buildRecordLayout(classSymbol);
}

void Binder::CompleteClass::recordUserDeclaredConstructors() {
  classSymbol->setHasUserDeclaredConstructors(
      !classSymbol->declaredConstructors().empty());
}

void Binder::CompleteClass::completeSubobjectTypes() {
  auto& traits = binder.traits;

  for (auto base : classSymbol->baseClasses()) {
    if (auto baseClass = resolved_base_class(base))
      traits.require_complete_class(baseClass);
  }

  for (auto field : views::members(classSymbol) | views::non_static_fields) {
    auto element = traits.remove_cv(
        traits.remove_all_extents(traits.remove_cv(field->type())));
    if (auto classType = type_cast<ClassType>(element))
      traits.require_complete_class(classType->symbol());
  }
}

void Binder::CompleteClass::completeDefinition() {
  recordUserDeclaredConstructors();

  completeSubobjectTypes();

  if (shouldSynthesizeSpecialMembers()) synthesizeSpecialMembers();

  synthesizeImplicitEqualityOperators();

  auto status = buildRecordLayout();
  if (!status.has_value())
    binder.error(classSymbol->location(), status.error());

  binder.computeClassFlags(classSymbol);
}

void Binder::CompleteClass::complete(DeferredMemberContexts deferred) {
  if (isEnclosedInDependentTemplate(binder.unit_, classSymbol, true)) {
    recordUserDeclaredConstructors();
    markComplete();
    return;
  }

  if (!deferred.completedForMemberContexts) completeDefinition();

  if (!deferred.fieldInitializers) typeFieldInitializers();

  binder.refreshImplicitExceptionSpecifications(classSymbol);

  if (!deferred.exceptionSpecifications)
    checkOverriderExceptionSpecifications();
  checkOverriderImmediacy();

  if (shouldSynthesizeSpecialMembers()) {
    synthesizeStructorVariants();
    synthesizeMemberwiseBodies();
  }

  if (classSymbol->instantiationPattern())
    ASTRewriter::requireVirtualMemberDefinitions(binder.unit_, classSymbol);

  synthesizeDefaultedComparisonBodies();

  markComplete();
}

namespace {
[[nodiscard]] auto memberSpecificationDefinesDefaulted(
    ClassSpecifierAST* ast, bool (*isOperator)(TokenKind)) -> bool {
  if (!ast) return false;
  for (auto declaration : ListView{ast->declarationList}) {
    auto definition = ast_cast<FunctionDefinitionAST>(declaration);
    if (!definition || !definition->symbol) continue;
    if (!definition->symbol->isDefaulted()) continue;
    auto operatorId = name_cast<OperatorId>(definition->symbol->name());
    if (operatorId && isOperator(operatorId->op())) return true;
  }
  return false;
}
}  // namespace

struct Binder::ImplicitExceptionSpecification {
  Binder& binder;
  FunctionSymbol* fn;
  ClassSymbol* classSymbol;
  bool isMoveForm;
  bool isAssignment;
  bool isCopyOrMoveConstructor;
  bool isDefaultConstructor;
  std::vector<CompleteClass::InheritedFromBase> inheritedFrom;

  ImplicitExceptionSpecification(Binder& b, FunctionSymbol* f, ClassSymbol* cls)
      : binder(b),
        fn(f),
        classSymbol(cls),
        isMoveForm(cls->isMoveConstructor(f) ||
                   cls->isMoveAssignmentOperator(f)),
        isAssignment(cls->isCopyAssignmentOperator(f) ||
                     cls->isMoveAssignmentOperator(f)),
        isCopyOrMoveConstructor(cls->isCopyConstructor(f) ||
                                cls->isMoveConstructor(f)),
        isDefaultConstructor(cls->isDefaultConstructor(f)) {
    if (f->inheritedConstructor())
      inheritedFrom = CompleteClass{b, cls}.basesInheritedFrom(f);
  }

  [[nodiscard]] auto control() const -> Control* { return binder.control(); }

  [[nodiscard]] auto isPotentiallyThrowing() const -> bool {
    for (auto base : classSymbol->baseClasses()) {
      if (initializationIsPotentiallyThrowing(base->symbol()->type(), base))
        return true;
    }

    if (auto layout = classSymbol->layout()) {
      for (auto base : layout->virtualBases()) {
        if (initializationIsPotentiallyThrowing(base->type(), base))
          return true;
      }
    }

    for (auto field : views::members(classSymbol) | views::non_static_fields) {
      if (initializationIsPotentiallyThrowing(field->type(), field))
        return true;
    }

    return false;
  }

  [[nodiscard]] auto sourceType(const Type* subobjectType) const
      -> const Type* {
    if (isMoveForm) return control()->getRvalueReferenceType(subobjectType);
    return control()->getLvalueReferenceType(
        binder.traits.add_cv(subobjectType, CvQualifiers::kConst));
  }

  [[nodiscard]] auto initializerIsPotentiallyThrowing(FieldSymbol* field) const
      -> bool {
    SilentDiagnosticsScope silent{binder.unit_};
    auto initializer = field->initializer();
    if (silent.hadError()) return true;
    return TypeChecker::isPotentiallyThrowing(initializer, binder.unit_);
  }

  [[nodiscard]] auto initializationIsPotentiallyThrowing(
      const Type* type, Symbol* subobject) const -> bool {
    auto& traits = binder.traits;
    auto field = symbol_cast<FieldSymbol>(subobject);

    if (fn->isDestructor()) {
      return traits.is_destructible(type) &&
             !traits.is_nothrow_destructible(type);
    }

    if (isDefaultConstructor && field && field->hasInitializer())
      return initializerIsPotentiallyThrowing(field);

    auto subobjectType = traits.remove_all_extents(type);
    if (traits.is_reference(subobjectType)) return false;

    if (!traits.is_class_or_union(subobjectType)) return false;

    if (auto constructor = CompleteClass::inheritedConstructorInitializing(
            subobject, inheritedFrom)) {
      ASTRewriter::completePendingExceptionSpecification(binder.unit_,
                                                         constructor);
      auto inheritedType = type_cast<FunctionType>(constructor->type());
      return !inheritedType || !inheritedType->isNoexcept();
    }

    if (isAssignment) {
      return !traits.is_nothrow_assignable(
          control()->getLvalueReferenceType(subobjectType),
          sourceType(subobjectType));
    }

    if (isCopyOrMoveConstructor) {
      const Type* argumentTypes[] = {sourceType(subobjectType)};
      return !traits.is_nothrow_constructible(subobjectType, argumentTypes);
    }

    return !traits.is_nothrow_constructible(subobjectType, {});
  }
};

namespace {
[[nodiscard]] auto classOfImplicitExceptionSpecification(FunctionSymbol* fn)
    -> ClassSymbol* {
  if (!fn || fn->hasExceptionSpecifier()) return nullptr;
  if (!fn->isDestructor() && !fn->isDefaulted()) return nullptr;
  if (isComparisonOperatorFunction(fn)) return nullptr;
  if (!type_cast<FunctionType>(fn->type())) return nullptr;
  auto classSymbol = symbol_cast<ClassSymbol>(fn->parent());
  if (!classSymbol) return nullptr;
  return classSymbol->resolvedDefinition();
}
}  // namespace

auto Binder::hasTypeOfImplicitDeclaration(FunctionSymbol* fn) const -> bool {
  auto classSymbol = symbol_cast<ClassSymbol>(fn->parent());
  auto type = type_cast<FunctionType>(fn->type());
  if (!classSymbol || !type || fn->isDestructor()) return true;
  if (type->isVariadic()) return false;
  if (classSymbol->isDefaultConstructor(fn)) return true;

  auto lvalue = traits.add_lvalue_reference(classSymbol->type());
  auto source = type->parameterTypes().back();
  if (!traits.is_same(source, lvalue) &&
      !traits.is_same(source, traits.add_const_ref(classSymbol->type())) &&
      !traits.is_same(source, traits.add_rvalue_reference(classSymbol->type())))
    return false;
  if (fn->isConstructor()) return true;

  if (!traits.is_same(type->returnType(), lvalue)) return false;
  if (fn->hasExplicitObjectParameter())
    return traits.is_same(type->parameterTypes().front(), lvalue);
  return type->cvQualifiers() == CvQualifiers::kNone &&
         type->refQualifier() != RefQualifier::kRvalue;
}

void Binder::checkDefaultedFunction(FunctionSymbol* fn) {
  auto operatorId = name_cast<OperatorId>(fn->name());
  if (!operatorId || !isComparisonOperator(operatorId->op())) {
    if (inTemplate() && !traits.is_function_template(fn)) return;
    if (traits.is_special_member_function(fn)) {
      if (hasTypeOfImplicitDeclaration(fn)) return;
      error(fn->location(),
            std::format("the type '{}' of an explicitly-defaulted special "
                        "member function differs from the type of the implicit "
                        "declaration",
                        to_diag_string(fn->type())));
      return;
    }
    if (traits.is_postfix_increment_or_decrement_operator_function(fn)) return;
    error(fn->location(),
          "an explicitly-defaulted function shall be a special member "
          "function, comparison operator function, or postfix increment or "
          "decrement operator function");
    return;
  }

  if (traits.is_function_template(fn)) {
    error(fn->location(),
          "a defaulted comparison operator function shall be a non-template "
          "function");
    return;
  }

  if (inTemplate()) return;

  auto type = type_cast<FunctionType>(fn->type());
  if (!type) return;

  std::vector<ClassSymbol*> classes;
  auto memberClass = symbol_cast<ClassSymbol>(fn->parent());
  if (memberClass && !fn->isFriend()) {
    classes.push_back(memberClass);
  } else {
    for (auto decl : fn->canonical()->declarations()) {
      if (!decl->isFriend()) continue;
      auto befriending = symbol_cast<ClassSymbol>(decl->parent());
      if (!befriending) continue;
      befriending = befriending->resolvedDefinition();
      if (!std::ranges::contains(classes, befriending))
        classes.push_back(befriending);
    }
  }

  if (classes.empty() || fn->isStatic()) {
    error(fn->location(),
          "a defaulted comparison operator function shall be a non-static "
          "member or friend of some class");
    return;
  }

  if (std::ranges::none_of(classes, [&](ClassSymbol* cls) {
        return traits.has_comparison_parameters(fn, cls);
      })) {
    auto className = to_diag_string(classes.front()->name());
    error(fn->location(),
          std::format("a defaulted comparison operator function for class "
                      "'{}' shall have two parameters of type 'const {}&' or "
                      "two parameters of type '{}'",
                      className, className, className));
  }

  auto returnType = type->returnType();
  if (operatorId->op() == TokenKind::T_LESS_EQUAL_GREATER) {
    if (!containsPlaceholderType(returnType) || type_cast<AutoType>(returnType))
      return;
    error(fn->location(),
          "the declared return type of a defaulted three-way comparison "
          "operator function shall be 'auto' or shall not contain a "
          "placeholder type");
    return;
  }

  if (type_cast<BoolType>(returnType)) return;

  if (operatorId->op() == TokenKind::T_EQUAL_EQUAL) {
    error(fn->location(),
          "a defaulted equality operator function shall have a declared "
          "return type 'bool'");
    return;
  }

  error(fn->location(),
        "a defaulted secondary comparison operator function shall have a "
        "declared return type 'bool'");
}

void Binder::completePendingDefaultedComparison(FunctionSymbol* fn) {
  if (!fn->isDefaulted() || !fn->hasPendingBody()) return;
  if (!isComparisonOperatorFunction(fn)) return;
  (void)ASTRewriter::completePendingBodyFor(unit_, fn);
}

void Binder::applyImplicitExceptionSpecification(FunctionSymbol* fn) {
  if (!classOfImplicitExceptionSpecification(fn)) return;
  fn->setDeferredImplicitExceptionSpecification(true);
}

void Binder::completeDeferredImplicitExceptionSpecification(
    FunctionSymbol* fn) {
  completePendingDefaultedComparison(fn);
  if (!fn->hasDeferredImplicitExceptionSpecification()) return;

  for (auto member : subobjectMembersFirst(
           fn, &FunctionSymbol::hasDeferredImplicitExceptionSpecification))
    determineImplicitExceptionSpecification(member);
}

void Binder::determineImplicitExceptionSpecification(FunctionSymbol* fn) {
  if (!fn->hasDeferredImplicitExceptionSpecification()) return;
  fn->setDeferredImplicitExceptionSpecification(false);

  auto classSymbol = classOfImplicitExceptionSpecification(fn);
  if (!classSymbol) return;

  ImplicitExceptionSpecification specification{*this, fn, classSymbol};

  if (specification.isDefaultConstructor &&
      std::ranges::any_of(
          views::members(classSymbol) | views::non_static_fields,
          [](FieldSymbol* field) { return field->hasPendingInitializer(); })) {
    for (auto field : views::members(classSymbol) | views::non_static_fields)
      ASTRewriter::requireFieldInitializer(unit_, field);
  }

  setFunctionNoexcept(control(), fn, !specification.isPotentiallyThrowing());
}

void Binder::refreshImplicitExceptionSpecifications(ClassSymbol* classSymbol) {
  if (!classSymbol) return;
  classSymbol = classSymbol->resolvedDefinition();

  for (auto constructor : classSymbol->declaredConstructors())
    applyImplicitExceptionSpecification(constructor);

  for (auto member : classSymbol->members()) {
    for (auto func : views::declared_functions(member))
      applyImplicitExceptionSpecification(func);
  }
}

void Binder::finalizeExceptionSpecifications(ClassSymbol* classSymbol) {
  if (!classSymbol) return;
  classSymbol = classSymbol->resolvedDefinition();
  if (isEnclosedInDependentTemplate(unit_, classSymbol, true)) return;
  refreshImplicitExceptionSpecifications(classSymbol);
  CompleteClass{*this, classSymbol}.checkOverriderExceptionSpecifications();
}

void Binder::CompleteClass::checkOverriderExceptionSpecifications() {
  for (auto member : classSymbol->members()) {
    for (auto func : views::declared_functions(member)) {
      if (!func->isVirtual() ||
          binder.unit_->typeTraits().is_deleted_function(func))
        continue;

      ASTRewriter::completePendingExceptionSpecification(binder.unit_, func);

      auto overriderType = type_cast<FunctionType>(func->type());
      if (!overriderType || overriderType->isNoexcept()) continue;

      for (auto overridden :
           binder.findOverriddenFunctions(classSymbol, func)) {
        ASTRewriter::completePendingExceptionSpecification(binder.unit_,
                                                           overridden);

        auto overriddenType = type_cast<FunctionType>(overridden->type());
        if (!overriddenType || !overriddenType->isNoexcept()) continue;

        binder.error(func->location(),
                     std::format("exception specification of overriding "
                                 "function '{}' is more lax than the function "
                                 "it overrides",
                                 to_diag_string(func->name())));
        binder.note(overridden->location(),
                    "overridden virtual function is here");
      }
    }
  }
}

void Binder::CompleteClass::checkOverriderImmediacy() {
  for (auto member : classSymbol->members()) {
    for (auto func : views::declared_functions(member)) {
      if (!func->isVirtual()) continue;
      for (auto overridden :
           binder.findOverriddenFunctions(classSymbol, func)) {
        if (func->isConsteval() == overridden->isConsteval()) continue;
        if (func->isConsteval() &&
            binder.traits.is_std_meta_type(classSymbol->type(), "exception"))
          continue;
        binder.error(func->location(),
                     func->isConsteval()
                         ? "a non-immediate virtual function shall not be "
                           "overridden by an immediate virtual function"
                         : "an immediate virtual function shall not be "
                           "overridden by a non-immediate virtual function");
        binder.note(overridden->location(),
                    "overridden virtual function is here");
      }
    }
  }
}

auto Binder::CompleteClass::newDefaultedFunction(const Name* name,
                                                 const Type* type)
    -> FunctionSymbol* {
  auto symbol =
      control()->newFunctionSymbol(classSymbol, classSymbol->location());
  symbol->setName(name);
  symbol->setType(type);
  symbol->setDefined(true);
  symbol->setDefaulted(true);
  symbol->setImplicitlyDeclared(true);
  symbol->setConstexpr(true);
  symbol->setInline(true);
  symbol->setLanguageLinkage(LanguageKind::kCXX);
  return symbol;
}

void Binder::CompleteClass::attachDeclaration(FunctionSymbol* symbol,
                                              UnqualifiedIdAST* id) {
  binder.attachSynthesizedBody(symbol, id,
                               DefaultFunctionBodyAST::create(pool));
}

auto Binder::CompleteClass::makeDestructorId(ClassSymbol* cls)
    -> DestructorIdAST* {
  auto destructorId = DestructorIdAST::create(pool);
  if (auto id = name_cast<Identifier>(cls->name()))
    destructorId->id = NameIdAST::create(pool, id);
  return destructorId;
}

auto Binder::CompleteClass::makeCtorNameId() -> NameIdAST* {
  return NameIdAST::create(pool, name_cast<Identifier>(classSymbol->name()));
}

void Binder::CompleteClass::addFunctionToClassScope(FunctionSymbol* symbol) {
  binder.overloadSetFor(classSymbol, symbol->name(), symbol->location())
      ->addFunction(symbol);
}

auto Binder::CompleteClass::comparisonFunctions(TokenKind op) const
    -> std::vector<FunctionSymbol*> {
  std::vector<FunctionSymbol*> functions;
  auto name = control()->getOperatorId(op);

  auto appendUnique = [&](FunctionSymbol* function) {
    if (!std::ranges::contains(functions, function))
      functions.push_back(function);
  };

  for (auto candidate : classSymbol->find(name)) {
    for (auto function : views::declared_functions(candidate))
      appendUnique(function);
  }

  auto enclosingNamespace = classSymbol->enclosingNamespace();
  if (!enclosingNamespace) return functions;

  for (auto candidate : enclosingNamespace->find(name)) {
    for (auto function : views::declared_functions(candidate)) {
      if (!isFriendDeclaredIn(function, classSymbol)) continue;
      appendUnique(function);
    }
  }

  return functions;
}

auto Binder::CompleteClass::definesDefaultedComparison() const -> bool {
  const TokenKind comparisonOperators[] = {TokenKind::T_EQUAL_EQUAL,
                                           TokenKind::T_EXCLAIM_EQUAL,
                                           TokenKind::T_LESS,
                                           TokenKind::T_GREATER,
                                           TokenKind::T_LESS_EQUAL,
                                           TokenKind::T_GREATER_EQUAL,
                                           TokenKind::T_LESS_EQUAL_GREATER};
  for (auto op : comparisonOperators) {
    for (auto candidate : classSymbol->find(control()->getOperatorId(op))) {
      for (auto function : views::declared_functions(candidate)) {
        if (function->isDefaulted()) return true;
      }
    }
  }

  return memberSpecificationDefinesDefaulted(ast, isComparisonOperator);
}

void Binder::CompleteClass::synthesizeDefaultedComparisonBodies() {
  if (!definesDefaultedComparison()) return;

  synthesizeDefaultedEqualityBodies();
  for (auto function : comparisonFunctions(TokenKind::T_LESS_EQUAL_GREATER)) {
    if (!function->isDefaulted()) continue;
    deduceDefaultedThreeWayReturnType(function);
    if (!function->isDeleted()) synthesizeDefaultedThreeWayBody(function);
  }
  synthesizeDefaultedSecondaryComparisonBodies();
}

void Binder::CompleteClass::synthesizeImplicitEqualityOperators() {
  if (!memberSpecificationDefinesDefaulted(ast, [](TokenKind op) {
        return op == TokenKind::T_LESS_EQUAL_GREATER;
      }))
    return;
  if (!comparisonFunctions(TokenKind::T_EQUAL_EQUAL).empty()) return;

  for (auto declaration : ListView{ast->declarationList}) {
    auto definition = ast_cast<FunctionDefinitionAST>(declaration);
    if (!definition || !definition->symbol) continue;

    auto function = definition->symbol;
    if (!function->isDefaulted()) continue;
    auto operatorId = name_cast<OperatorId>(function->name());
    if (!operatorId) continue;
    if (operatorId->op() != TokenKind::T_LESS_EQUAL_GREATER) continue;
    (void)declareImplicitEqualityOperator(function);
  }
}

auto Binder::CompleteClass::declareImplicitEqualityOperator(
    FunctionSymbol* threeWay) -> FunctionSymbol* {
  auto threeWayType = type_cast<FunctionType>(threeWay->type());
  if (!threeWayType) return nullptr;

  auto equalityType = control()->getFunctionType(
      control()->getBoolType(), threeWayType->parameterTypes(),
      threeWayType->isVariadic(), threeWayType->cvQualifiers(),
      threeWayType->refQualifier(), threeWayType->exceptionSpecification());

  auto equality = newDefaultedFunction(
      control()->getOperatorId(TokenKind::T_EQUAL_EQUAL), equalityType);
  equality->setLocation(threeWay->location());
  equality->setAccessSpecifier(threeWay->accessSpecifier());
  equality->setStatic(threeWay->isStatic());
  equality->setFriend(threeWay->isFriend());
  equality->setExplicitObjectParameter(threeWay->hasExplicitObjectParameter());
  equality->setConsteval(threeWay->isConsteval());
  equality->setVirtual(threeWay->isVirtual());
  equality->setExceptionSpecifier(threeWay->hasExceptionSpecifier());
  equality->setTrailingRequiresClause(threeWay->trailingRequiresClause());

  auto parameters = control()->newFunctionParametersSymbol(equality, {});
  equality->addSymbol(parameters);
  if (auto sourceParameters = threeWay->functionParameters()) {
    for (auto source : views::members(sourceParameters) | views::parameters) {
      auto parameter =
          control()->newParameterSymbol(parameters, source->location());
      parameter->setName(source->name());
      parameter->setType(source->type());
      parameters->addSymbol(parameter);
    }
  }

  attachDeclaration(
      equality, OperatorFunctionIdAST::create(pool, TokenKind::T_EQUAL_EQUAL));

  if (equality->isFriend()) {
    equality->setHidden(true);
    classSymbol->canonical()->addFriend(Friend{equality});
    auto enclosingNamespace = classSymbol->enclosingNamespace();
    if (enclosingNamespace) {
      binder
          .overloadSetFor(enclosingNamespace, equality->name(),
                          equality->location())
          ->addFunction(equality);
    }
  } else {
    addFunctionToClassScope(equality);
  }

  return equality;
}

void Binder::CompleteClass::synthesizeDefaultedEqualityBodies() {
  for (auto function : comparisonFunctions(TokenKind::T_EQUAL_EQUAL)) {
    if (!function->isDefaulted()) continue;
    synthesizeDefaultedEqualityBody(function);
  }
}

auto Binder::CompleteClass::checkUsable(TypeChecker& check,
                                        ExpressionAST*& expression) -> bool {
  SilentDiagnosticsScope diagnostics{binder.unit_};
  check.check(&expression);
  diagnostics.finish();
  if (!diagnostics.diagnostics().empty()) return false;
  return expression->type != nullptr;
}

auto Binder::CompleteClass::comparisonCategoryType(WellKnownName name) const
    -> const Type* {
  auto symbol = lookupStandardLibraryType(binder.unit_, name);
  if (!symbol) return nullptr;
  return binder.traits.remove_cv(symbol->type());
}

auto Binder::CompleteClass::threeWayCategoryRank(
    TypeChecker& check, FunctionSymbol* fn, Symbol* subobject,
    std::span<const Type* const> categories) -> std::optional<int> {
  auto comparison = BinaryExpressionAST::create(pool);
  comparison->leftExpression = comparisonOperand(
      fn, ComparisonSide::kLeft, subobject, firstElementIndices(subobject));
  comparison->rightExpression = comparisonOperand(
      fn, ComparisonSide::kRight, subobject, firstElementIndices(subobject));
  comparison->op = TokenKind::T_LESS_EQUAL_GREATER;
  comparison->opLoc = fn->location();
  ExpressionAST* expression = comparison;
  if (!checkUsable(check, expression)) return std::nullopt;
  auto resultType = binder.traits.remove_cv(expression->type);
  for (int index = 0; index != static_cast<int>(categories.size()); ++index) {
    if (!categories[index]) continue;
    if (resultType == categories[index]) return index;
  }
  return std::nullopt;
}

void Binder::CompleteClass::deduceDefaultedThreeWayReturnType(
    FunctionSymbol* function) {
  auto definition = function->declaration();
  if (!definition) return;
  if (!ast_cast<DefaultFunctionBodyAST>(definition->functionBody)) return;
  auto type = type_cast<FunctionType>(function->type());
  if (!type || !type_cast<AutoType>(type->returnType())) return;

  const Type* categories[] = {
      comparisonCategoryType(WellKnownName::T_STRONG_ORDERING),
      comparisonCategoryType(WellKnownName::T_WEAK_ORDERING),
      comparisonCategoryType(WellKnownName::T_PARTIAL_ORDERING)};
  TypeChecker check{binder.unit_};
  check.setScope(function);
  check.setReportErrors(true);
  TranslationUnit::PotentiallyEvaluatedScope unevaluated{binder.unit_, false};
  int rank = 0;
  for (auto subobject : comparisonSubobjects(function)) {
    auto categoryRank =
        threeWayCategoryRank(check, function, subobject, categories);
    if (!categoryRank) {
      function->setDeleted(true);
      return;
    }
    rank = std::max(rank, *categoryRank);
  }
  if (function->isDeleted()) return;
  if (!categories[rank]) {
    binder.error(function->location(),
                 "you need to include <compare> before using the '<=>' "
                 "operator");
    for (auto declaration : function->declarations())
      declaration->setPlaceholderDeduction(PlaceholderDeduction::kFailed);
    return;
  }
  auto deducedType = control()->getFunctionType(
      categories[rank], type->parameterTypes(), type->isVariadic(),
      type->cvQualifiers(), type->refQualifier(),
      type->exceptionSpecification());
  for (auto declaration : function->declarations()) {
    declaration->setType(deducedType);
    declaration->setPlaceholderDeduction(PlaceholderDeduction::kDeduced);
  }
}

struct Binder::CompleteClass::DefaultedThreeWayComparison {
  CompleteClass& owner;
  FunctionSymbol* fn;
  const Type* returnType;
  TypeChecker check;
  bool isStrong;
  bool isWeak;
  bool isPartial;
  bool potentiallyThrowing = false;

  DefaultedThreeWayComparison(CompleteClass& o, FunctionSymbol* f,
                              const Type* r)
      : owner(o),
        fn(f),
        returnType(r),
        check(o.binder.unit_),
        isStrong(r ==
                 o.comparisonCategoryType(WellKnownName::T_STRONG_ORDERING)),
        isWeak(r == o.comparisonCategoryType(WellKnownName::T_WEAK_ORDERING)),
        isPartial(r ==
                  o.comparisonCategoryType(WellKnownName::T_PARTIAL_ORDERING)) {
    check.setScope(fn);
    check.setReportErrors(true);
  }

  [[nodiscard]] auto pool() const -> Arena* { return owner.pool; }
  [[nodiscard]] auto control() const -> Control* { return owner.control(); }

  [[nodiscard]] auto usable(ExpressionAST*& expression) -> bool {
    if (!owner.checkUsable(check, expression)) return false;
    if (TypeChecker::isPotentiallyThrowing(expression, owner.binder.unit_))
      potentiallyThrowing = true;
    return true;
  }

  [[nodiscard]] auto returnTypeSpecifier() const -> SpecifierAST* {
    return owner.typeSpecifier(returnType);
  }

  [[nodiscard]] auto castToReturnType(ExpressionAST* expression) const
      -> ExpressionAST* {
    auto cast = CppCastExpressionAST::create(pool());
    cast->castOp = TokenKind::T_STATIC_CAST;
    cast->castLoc = fn->location();
    cast->typeId = TypeIdAST::create(pool());
    cast->typeId->type = returnType;
    cast->typeId->typeSpecifierList =
        make_list_node<SpecifierAST>(pool(), returnTypeSpecifier());
    cast->expression = expression;
    return cast;
  }

  [[nodiscard]] auto subobjectBinary(const ComparisonElement& element,
                                     ComparisonSide leftSide, TokenKind op,
                                     ComparisonSide rightSide) const
      -> BinaryExpressionAST* {
    auto expression = BinaryExpressionAST::create(pool());
    expression->leftExpression = owner.comparisonOperand(
        fn, leftSide, element.subobject, owner.indexValues(element.indices));
    expression->op = op;
    expression->opLoc = fn->location();
    expression->rightExpression = owner.comparisonOperand(
        fn, rightSide, element.subobject, owner.indexValues(element.indices));
    return expression;
  }

  [[nodiscard]] auto categoryValue(const Type* type, WellKnownName name) const
      -> ExpressionAST* {
    auto classType = unqualified_cast<ClassType>(type);
    if (!classType) return nullptr;
    auto identifier = control()->getIdentifier(name);
    auto symbol = qualifiedLookup(classType->definition(), identifier);
    if (!symbol) return nullptr;
    auto expression = IdExpressionAST::create(pool());
    expression->symbol = symbol;
    expression->unqualifiedId = NameIdAST::create(pool(), identifier);
    expression->type = symbol->type();
    expression->valueCategory = ValueCategory::kLValue;
    return expression;
  }

  [[nodiscard]] auto conditional(ExpressionAST* condition, ExpressionAST* left,
                                 ExpressionAST* right) -> ExpressionAST* {
    if (!condition || !left || !right) return nullptr;
    auto conditionalExpression = ConditionalExpressionAST::create(pool());
    conditionalExpression->condition = condition;
    conditionalExpression->iftrueExpression = left;
    conditionalExpression->iffalseExpression = right;
    ExpressionAST* expression = conditionalExpression;
    if (!usable(expression)) return nullptr;
    return expression;
  }

  [[nodiscard]] auto orderingFromEqualityAndLess(
      const ComparisonElement& element) -> ExpressionAST* {
    if (!isStrong && !isWeak && !isPartial) return nullptr;
    ExpressionAST* equal =
        subobjectBinary(element, ComparisonSide::kLeft,
                        TokenKind::T_EQUAL_EQUAL, ComparisonSide::kRight);
    ExpressionAST* less =
        subobjectBinary(element, ComparisonSide::kLeft, TokenKind::T_LESS,
                        ComparisonSide::kRight);
    if (!usable(equal) || !usable(less)) return nullptr;
    auto tail = categoryValue(returnType, WellKnownName::T_GREATER);
    if (isPartial) {
      ExpressionAST* greater =
          subobjectBinary(element, ComparisonSide::kRight, TokenKind::T_LESS,
                          ComparisonSide::kLeft);
      if (!usable(greater)) return nullptr;
      tail = conditional(greater, tail,
                         categoryValue(returnType, WellKnownName::T_UNORDERED));
    }
    tail = conditional(less, categoryValue(returnType, WellKnownName::T_LESS),
                       tail);
    auto equalName =
        isStrong ? WellKnownName::T_EQUAL : WellKnownName::T_EQUIVALENT;
    return conditional(equal, categoryValue(returnType, equalName), tail);
  }

  [[nodiscard]] auto elementComparison(const ComparisonElement& element)
      -> ExpressionAST* {
    ImplicitDefinitionScope implicitDefinition{owner.binder.unit_, fn};
    auto threeWay = ThreeWayComparisonExpressionAST::create(pool());
    threeWay->comparison = subobjectBinary(element, ComparisonSide::kLeft,
                                           TokenKind::T_LESS_EQUAL_GREATER,
                                           ComparisonSide::kRight);
    ExpressionAST* comparison = threeWay;
    if (usable(comparison)) {
      auto cast = castToReturnType(comparison);
      if (!usable(cast)) return nullptr;
      return cast;
    }
    if (threeWay->comparison->symbol) return nullptr;
    if (check.wasLastOperatorLookupAmbiguous()) return nullptr;
    return orderingFromEqualityAndLess(element);
  }

  [[nodiscard]] auto declareComparisonResult(BlockSymbol* block,
                                             ExpressionAST* comparison)
      -> VariableSymbol* {
    auto variable = control()->newVariableSymbol(block, fn->location());
    variable->setName(control()->getIdentifier(
        std::format("$comparison{}", block->members().size())));
    variable->setType(returnType);
    block->addSymbol(variable);
    check.check_variable_initializer(variable, comparison, fn->location());
    variable->setInitializer(comparison);
    return variable;
  }

  [[nodiscard]] auto checkedReturn(ExpressionAST* expression)
      -> ReturnStatementAST* {
    auto result = ReturnStatementAST::create(pool());
    result->expression = expression;
    check.check_return_statement(result);
    if (TypeChecker::isPotentiallyThrowing(result->expression,
                                           owner.binder.unit_))
      potentiallyThrowing = true;
    return result;
  }

  [[nodiscard]] auto returnIfNonZero(VariableSymbol* variable)
      -> StatementAST* {
    auto zero = IntLiteralExpressionAST::create(pool());
    zero->literal = control()->integerLiteral("0");
    zero->type = control()->getIntType();
    zero->valueCategory = ValueCategory::kPrValue;
    auto nonZero = BinaryExpressionAST::create(pool());
    nonZero->leftExpression = owner.variableReference(variable);
    nonZero->op = TokenKind::T_EXCLAIM_EQUAL;
    nonZero->opLoc = fn->location();
    nonZero->rightExpression = zero;
    ExpressionAST* condition = nonZero;
    if (!usable(condition) || !check.check_bool_condition(condition))
      return nullptr;
    auto statement = IfStatementAST::create(pool());
    statement->condition = condition;
    statement->statement = checkedReturn(owner.variableReference(variable));
    return statement;
  }

  [[nodiscard]] auto returnEqual() -> StatementAST* {
    auto strongOrdering =
        owner.comparisonCategoryType(WellKnownName::T_STRONG_ORDERING);
    auto equal = categoryValue(strongOrdering, WellKnownName::T_EQUAL);
    if (!equal) return nullptr;
    auto cast = castToReturnType(equal);
    if (!usable(cast)) return nullptr;
    return checkedReturn(cast);
  }

  [[nodiscard]] auto elementStatement(ScopeSymbol* scope,
                                      const ComparisonElement& element)
      -> StatementAST* {
    auto block = owner.newBlock(scope, fn->location());
    check.setScope(block);
    auto comparison = elementComparison(element);
    if (!comparison) return nullptr;
    auto variable = declareComparisonResult(block, comparison);
    auto returnIfUnequal = returnIfNonZero(variable);
    if (!returnIfUnequal) return nullptr;
    StatementAST* statements[] = {owner.declarationStatement(variable),
                                  returnIfUnequal};
    return owner.compoundStatement(block, statements);
  }

  [[nodiscard]] auto body() -> CompoundStatementAST* {
    auto subobjects = owner.comparisonSubobjects(fn);
    if (fn->isDeleted()) return nullptr;

    ImplicitDefinitionScope implicitDefinition{owner.binder.unit_, fn};
    auto block = owner.newBlock(fn, fn->location());
    std::vector<StatementAST*> statements;
    for (auto subobject : subobjects) {
      auto loops = owner.elementLoops(check, block, subobject, fn->location());
      auto statement =
          elementStatement(loops.scope, {subobject, loops.indices});
      if (!statement) return nullptr;
      statements.push_back(loops.enclose(statement));
    }

    check.setScope(block);
    auto result = returnEqual();
    if (!result) return nullptr;
    statements.push_back(result);
    return owner.compoundStatement(block, statements);
  }
};

void Binder::CompleteClass::synthesizeDefaultedThreeWayBody(
    FunctionSymbol* fn) {
  auto definition = fn->declaration();
  if (!definition) return;
  if (!ast_cast<DefaultFunctionBodyAST>(definition->functionBody)) return;
  auto functionType = type_cast<FunctionType>(fn->type());
  if (!functionType) return;
  if (containsPlaceholderType(functionType->returnType())) return;

  DefaultedThreeWayComparison synthesis{*this, fn, functionType->returnType()};
  SilentDiagnosticsScope diagnostics{binder.unit_};
  auto compound = synthesis.body();
  diagnostics.finish();
  if (!compound || !diagnostics.diagnostics().empty()) {
    fn->setDeleted(true);
    return;
  }

  auto body = CompoundStatementFunctionBodyAST::create(pool);
  body->statement = compound;
  definition->functionBody = body;
  if (!fn->hasExceptionSpecifier())
    setFunctionNoexcept(control(), fn, !synthesis.potentiallyThrowing);
}

void Binder::CompleteClass::synthesizeDefaultedSecondaryComparisonBodies() {
  const TokenKind secondaryOperators[] = {
      TokenKind::T_EXCLAIM_EQUAL, TokenKind::T_LESS, TokenKind::T_GREATER,
      TokenKind::T_LESS_EQUAL, TokenKind::T_GREATER_EQUAL};
  for (auto op : secondaryOperators) {
    for (auto function : comparisonFunctions(op)) {
      if (function->isDefaulted())
        synthesizeDefaultedSecondaryComparisonBody(function, op);
    }
  }
}

void Binder::CompleteClass::synthesizeDefaultedSecondaryComparisonBody(
    FunctionSymbol* fn, TokenKind op) {
  auto definition = fn->declaration();
  if (!definition) return;
  if (!ast_cast<DefaultFunctionBodyAST>(definition->functionBody)) return;
  if (!type_cast<FunctionType>(fn->type())) return;
  if (!binder.traits.has_comparison_parameters(fn, classSymbol)) return;

  auto block = newBlock(fn, fn->location());
  auto result = secondaryComparisonReturn(fn, op, block);
  if (!result) {
    fn->setDeleted(true);
    return;
  }

  StatementAST* statements[] = {result};
  auto body = CompoundStatementFunctionBodyAST::create(pool);
  body->statement = compoundStatement(block, statements);
  definition->functionBody = body;
  if (!fn->hasExceptionSpecifier()) {
    setFunctionNoexcept(
        control(), fn,
        !TypeChecker::isPotentiallyThrowing(result->expression, binder.unit_));
  }
}

auto Binder::CompleteClass::secondaryComparisonReturn(FunctionSymbol* fn,
                                                      TokenKind op,
                                                      BlockSymbol* block)
    -> ReturnStatementAST* {
  TypeChecker check{binder.unit_};
  check.setScope(block);
  check.setReportErrors(true);
  check.excludeOperatorCandidate(fn);
  SilentDiagnosticsScope diagnostics{binder.unit_};

  auto left = comparisonObject(fn, ComparisonSide::kLeft);
  auto right = comparisonObject(fn, ComparisonSide::kRight);
  if (!check.lookupOperator(left->type, op, right->type, left, right))
    return nullptr;
  if (!check.wasLastOperatorRewritten()) return nullptr;

  auto comparison = BinaryExpressionAST::create(pool);
  comparison->leftExpression = left;
  comparison->op = op;
  comparison->opLoc = fn->location();
  comparison->rightExpression = right;

  auto result = ReturnStatementAST::create(pool);
  result->expression = comparison;
  check.check(&result->expression);
  if (!result->expression->type) return nullptr;
  check.check_return_statement(result);
  if (!diagnostics.diagnostics().empty()) return nullptr;
  return result;
}

auto Binder::CompleteClass::hasReferenceOrVariantMembers() const -> bool {
  if (has_variant_members(classSymbol)) return true;
  return std::ranges::any_of(
      views::members(classSymbol) | views::non_static_fields,
      [this](FieldSymbol* field) {
        return binder.traits.is_reference(field->type());
      });
}

auto Binder::CompleteClass::comparisonSubobjects(FunctionSymbol* fn)
    -> std::vector<Symbol*> {
  auto definition = fn->declaration();
  if (!definition) return {};
  if (!ast_cast<DefaultFunctionBodyAST>(definition->functionBody)) return {};

  if (hasReferenceOrVariantMembers()) {
    fn->setDeleted(true);
    return {};
  }

  if (!type_cast<FunctionType>(fn->type())) return {};
  if (!binder.traits.has_comparison_parameters(fn, classSymbol)) return {};

  std::vector<Symbol*> subobjects;
  for (auto baseClass : classSymbol->baseClasses()) {
    if (auto base = resolved_base_class(baseClass)) subobjects.push_back(base);
  }

  for (auto field : views::members(classSymbol) | views::non_static_fields) {
    if (!binder.traits.is_nonstatic_data_member(field)) continue;
    if (std::ranges::contains(boundedArrayExtents(field->type()),
                              std::size_t{0}))
      continue;
    subobjects.push_back(field);
  }

  return subobjects;
}

auto Binder::CompleteClass::ElementLoops::enclose(StatementAST* statement) const
    -> StatementAST* {
  if (loops.empty()) return statement;
  loops.back()->statement = statement;
  return loops.front();
}

auto Binder::CompleteClass::elementLoops(TypeChecker& check, ScopeSymbol* scope,
                                         Symbol* subobject,
                                         SourceLocation location)
    -> ElementLoops {
  ElementLoops nest{.scope = scope};
  if (auto field = symbol_cast<FieldSymbol>(subobject)) {
    for (auto extent : boundedArrayExtents(field->type()))
      appendElementLoop(check, nest, extent, location);
  }
  return nest;
}

void Binder::CompleteClass::appendElementLoop(TypeChecker& check,
                                              ElementLoops& nest,
                                              std::size_t extent,
                                              SourceLocation location) {
  auto block = newBlock(nest.scope, location);
  check.setScope(block);

  auto index = control()->newVariableSymbol(block, location);
  index->setName(
      control()->getIdentifier(std::format("$index{}", nest.indices.size())));
  index->setType(control()->getSizeType());
  block->addSymbol(index);
  auto initializer = sizeLiteral(0);
  check.check_variable_initializer(index, initializer, location);
  index->setInitializer(initializer);

  auto condition = BinaryExpressionAST::create(pool);
  condition->leftExpression = variableReference(index);
  condition->op = TokenKind::T_LESS;
  condition->opLoc = location;
  condition->rightExpression = sizeLiteral(extent);

  auto increment = UnaryExpressionAST::create(pool);
  increment->op = TokenKind::T_PLUS_PLUS;
  increment->opLoc = location;
  increment->expression = variableReference(index);

  auto loop = ForStatementAST::create(pool);
  loop->symbol = block;
  loop->forLoc = location;
  loop->initializer = declarationStatement(index);
  loop->condition = condition;
  loop->expression = increment;
  check.check(&loop->condition);
  (void)check.check_bool_condition(loop->condition);
  check.check(&loop->expression);

  if (!nest.loops.empty()) nest.loops.back()->statement = loop;
  nest.loops.push_back(loop);
  nest.indices.push_back(index);
  nest.scope = block;
}

auto Binder::CompleteClass::indexValues(
    std::span<VariableSymbol* const> indices) -> std::vector<ExpressionAST*> {
  std::vector<ExpressionAST*> values;
  for (auto index : indices) values.push_back(variableValue(index));
  return values;
}

auto Binder::CompleteClass::firstElementIndices(Symbol* subobject)
    -> std::vector<ExpressionAST*> {
  auto field = symbol_cast<FieldSymbol>(subobject);
  if (!field) return {};

  const auto rank = boundedArrayExtents(field->type()).size();
  std::vector<ExpressionAST*> indices;
  for (std::size_t level = 0; level < rank; ++level)
    indices.push_back(sizeLiteral(0));
  return indices;
}

auto Binder::CompleteClass::sizeLiteral(std::size_t value) -> ExpressionAST* {
  auto literal = IntLiteralExpressionAST::create(pool);
  literal->literal = control()->integerLiteral(std::to_string(value));
  literal->type = control()->getSizeType();
  literal->valueCategory = ValueCategory::kPrValue;
  return literal;
}

auto Binder::CompleteClass::newBlock(ScopeSymbol* scope,
                                     SourceLocation location) -> BlockSymbol* {
  auto block = control()->newBlockSymbol(scope, location);
  scope->addSymbol(block);
  return block;
}

auto Binder::CompleteClass::compoundStatement(
    BlockSymbol* block, std::span<StatementAST* const> statements)
    -> CompoundStatementAST* {
  auto compound = CompoundStatementAST::create(pool);
  compound->symbol = block;
  auto tail = &compound->statementList;
  for (auto statement : statements) {
    *tail = make_list_node(pool, statement);
    tail = &(*tail)->next;
  }
  return compound;
}

auto Binder::CompleteClass::comparisonOperand(
    FunctionSymbol* fn, ComparisonSide side, Symbol* subobject,
    std::span<ExpressionAST* const> indices) -> ExpressionAST* {
  auto object = comparisonObject(fn, side);

  auto field = symbol_cast<FieldSymbol>(subobject);
  if (!field) return baseSubobject(object, symbol_cast<ClassSymbol>(subobject));

  ExpressionAST* expression = memberSubobject(object, field);
  for (auto index : indices) expression = arrayElement(expression, index);
  return expression;
}

auto Binder::CompleteClass::comparisonObject(FunctionSymbol* fn,
                                             ComparisonSide side)
    -> ExpressionAST* {
  auto parameters = fn->parameters();
  if (!fn->isImplicitObjectMemberFunction())
    return makeParamRef(parameters[side == ComparisonSide::kLeft ? 0 : 1]);
  if (side == ComparisonSide::kRight) return makeParamRef(parameters[0]);
  return implicitComparisonObject(fn);
}

auto Binder::CompleteClass::implicitComparisonObject(FunctionSymbol* fn)
    -> ExpressionAST* {
  auto functionType = type_cast<FunctionType>(fn->type());
  auto objectType =
      binder.traits.add_cv(classSymbol->type(), functionType->cvQualifiers());
  auto thisExpression = ThisExpressionAST::create(pool);
  thisExpression->type = control()->getPointerType(objectType);
  thisExpression->valueCategory = ValueCategory::kPrValue;

  auto object = UnaryExpressionAST::create(pool);
  object->op = TokenKind::T_STAR;
  object->expression = thisExpression;
  object->type = objectType;
  object->valueCategory = ValueCategory::kLValue;
  return object;
}

auto Binder::CompleteClass::baseSubobject(ExpressionAST* object,
                                          ClassSymbol* base) -> ExpressionAST* {
  auto conversion = ImplicitCastExpressionAST::create(pool);
  conversion->castKind = ImplicitCastKind::kDerivedToBaseConversion;
  conversion->expression = object;
  conversion->type =
      binder.traits.add_cv(base->type(), cv_qualifiers(object->type));
  conversion->valueCategory = ValueCategory::kLValue;
  return conversion;
}

auto Binder::CompleteClass::memberSubobject(ExpressionAST* object,
                                            FieldSymbol* field)
    -> ExpressionAST* {
  auto cv = cv_qualifiers(object->type);
  if (field->isMutable()) cv &= ~CvQualifiers::kConst;

  auto member = MemberExpressionAST::create(pool);
  member->baseExpression = object;
  member->accessOp = TokenKind::T_DOT;
  if (auto id = name_cast<Identifier>(field->name()))
    member->unqualifiedId = NameIdAST::create(pool, id);
  member->symbol = field;
  member->type = binder.traits.add_cv(field->type(), cv);
  if (binder.traits.is_reference(field->type()))
    member->type = binder.traits.remove_reference(field->type());
  member->valueCategory = ValueCategory::kLValue;
  return member;
}

auto Binder::CompleteClass::arrayElement(ExpressionAST* array,
                                         ExpressionAST* index)
    -> ExpressionAST* {
  auto arrayType = unqualified_cast<BoundedArrayType>(array->type);

  auto subscript = SubscriptExpressionAST::create(pool);
  subscript->baseExpression = array;
  subscript->expressionList = make_list_node(pool, index);
  subscript->type = binder.traits.add_cv(arrayType->elementType(),
                                         cv_qualifiers(array->type));
  subscript->valueCategory = ValueCategory::kLValue;
  return subscript;
}

auto Binder::CompleteClass::returnFalseIfUnequal(
    TypeChecker& check, FunctionSymbol* fn, const ComparisonElement& element)
    -> IfStatementAST* {
  auto comparison = BinaryExpressionAST::create(pool);
  comparison->leftExpression =
      comparisonOperand(fn, ComparisonSide::kLeft, element.subobject,
                        indexValues(element.indices));
  comparison->op = TokenKind::T_EQUAL_EQUAL;
  comparison->opLoc = fn->location();
  comparison->rightExpression =
      comparisonOperand(fn, ComparisonSide::kRight, element.subobject,
                        indexValues(element.indices));
  ExpressionAST* equal = comparison;
  check.check(&equal);
  if (!check.check_bool_condition(equal)) return nullptr;

  auto negation = UnaryExpressionAST::create(pool);
  negation->op = TokenKind::T_EXCLAIM;
  negation->opLoc = fn->location();
  negation->expression = equal;
  ExpressionAST* unequal = negation;
  check.check(&unequal);

  auto statement = IfStatementAST::create(pool);
  statement->condition = unequal;
  statement->statement = boolReturn(check, false);
  return statement;
}

auto Binder::CompleteClass::boolReturn(TypeChecker& check, bool value)
    -> ReturnStatementAST* {
  auto result = ReturnStatementAST::create(pool);
  result->expression = BoolLiteralExpressionAST::create(
      pool, {}, value, ValueCategory::kPrValue, control()->getBoolType());
  check.check_return_statement(result);
  return result;
}

void Binder::CompleteClass::synthesizeDefaultedEqualityBody(
    FunctionSymbol* fn) {
  auto definition = fn->declaration();
  if (!definition) return;
  if (!ast_cast<DefaultFunctionBodyAST>(definition->functionBody)) return;

  auto subobjects = comparisonSubobjects(fn);
  if (fn->isDeleted()) return;

  TypeChecker check{binder.unit_};
  check.setReportErrors(true);
  SilentDiagnosticsScope diagnostics{binder.unit_};
  ImplicitDefinitionScope implicitDefinition{binder.unit_, fn};

  auto block = newBlock(fn, fn->location());
  std::vector<StatementAST*> statements;
  bool potentiallyThrowing = false;
  for (auto subobject : subobjects) {
    auto loops = elementLoops(check, block, subobject, fn->location());
    check.setScope(loops.scope);
    auto statement =
        returnFalseIfUnequal(check, fn, {subobject, loops.indices});
    if (!statement) {
      fn->setDeleted(true);
      return;
    }
    if (TypeChecker::isPotentiallyThrowing(statement->condition, binder.unit_))
      potentiallyThrowing = true;
    statements.push_back(loops.enclose(statement));
  }

  check.setScope(block);
  statements.push_back(boolReturn(check, true));

  diagnostics.finish();
  if (!diagnostics.diagnostics().empty()) {
    fn->setDeleted(true);
    return;
  }

  auto body = CompoundStatementFunctionBodyAST::create(pool);
  body->statement = compoundStatement(block, statements);
  definition->functionBody = body;
  if (!fn->hasExceptionSpecifier())
    setFunctionNoexcept(control(), fn, !potentiallyThrowing);
}

auto Binder::CompleteClass::isSubobjectMemberUsable(
    FunctionSymbol* function, ClassSymbol* subobject,
    ClassSymbol* objectClass) const -> bool {
  if (!function) return false;
  if (binder.unit_->typeTraits().is_deleted_function(function)) return false;

  AccessContext accessContext{binder.unit_, classSymbol};
  return accessContext.isAccessible(function, subobject,
                                    objectClass ? objectClass : subobject);
}

auto Binder::CompleteClass::completeSubobjectClass(const Type* type) const
    -> ClassSymbol* {
  auto classType = unqualified_cast<ClassType>(type);
  if (!classType || !classType->symbol()) return nullptr;
  auto subobject = classType->symbol()->resolvedDefinition();
  if (!subobject->isComplete()) return nullptr;
  return subobject;
}

auto Binder::CompleteClass::hasUnusableDestructor(
    ClassSymbol* subobject, ClassSymbol* objectClass) const -> bool {
  auto destructor = subobject->destructor();
  return destructor &&
         !isSubobjectMemberUsable(destructor, subobject, objectClass);
}

auto Binder::CompleteClass::subobjectIsNotDefaultConstructible(
    const Type* type, ClassSymbol* objectClass) const -> bool {
  auto subobject = completeSubobjectClass(type);
  if (!subobject) return false;
  if (hasUnusableDestructor(subobject, objectClass)) return true;
  if (subobject->constructors().empty()) return false;

  auto constructor = selectSubobjectConstructor(subobject, type, false, false);
  return !isSubobjectMemberUsable(constructor, subobject, objectClass);
}

auto Binder::CompleteClass::defaultConstructorIsDeleted() const -> bool {
  for (auto base : classSymbol->baseClasses()) {
    auto baseClass = symbol_cast<ClassSymbol>(base->symbol());
    if (baseClass &&
        subobjectIsNotDefaultConstructible(baseClass->type(), classSymbol))
      return true;
  }

  return defaultInitializedMemberIsUnusable();
}

auto Binder::CompleteClass::defaultInitializedMemberIsUnusable() const -> bool {
  auto& traits = binder.traits;
  for (auto field : views::members(classSymbol) | views::non_static_fields) {
    if (field->hasInitializer()) continue;

    auto type = field->type();
    if (traits.is_reference(type)) return true;

    auto element = traits.remove_all_extents(type);
    if (declaresNonConstDefaultConstructibleConstMember(field)) return true;

    if (subobjectIsNotDefaultConstructible(element)) return true;
  }

  return false;
}

auto Binder::CompleteClass::declaresNonConstDefaultConstructibleConstMember(
    FieldSymbol* field) const -> bool {
  if (classSymbol->isUnion()) return false;
  if (!binder.traits.is_const(field->type())) return false;
  return !binder.traits.is_const_default_constructible(field->type());
}

void Binder::CompleteClass::addDefaultConstructor() {
  if (!classSymbol->declaredConstructors().empty()) return;

  auto symbol = newDefaultedFunction(
      classSymbol->name(),
      control()->getFunctionType(control()->getVoidType(), {}));
  classSymbol->addConstructor(symbol);
  attachDeclaration(symbol, makeCtorNameId());
}

void Binder::CompleteClass::addCopyConstructor() {
  if (classSymbol->copyConstructor()) return;

  auto constRefType = control()->getLvalueReferenceType(
      control()->getQualType(classSymbol->type(), CvQualifiers::kConst));

  auto symbol = newDefaultedFunction(
      classSymbol->name(),
      control()->getFunctionType(control()->getVoidType(), {constRefType}));
  classSymbol->addConstructor(symbol);
  attachDeclaration(symbol, makeCtorNameId());
}

void Binder::CompleteClass::addMoveConstructor() {
  if (classSymbol->moveConstructor()) return;

  auto rvalRefType = control()->getRvalueReferenceType(classSymbol->type());

  auto symbol = newDefaultedFunction(
      classSymbol->name(),
      control()->getFunctionType(control()->getVoidType(), {rvalRefType}));
  classSymbol->addConstructor(symbol);
  attachDeclaration(symbol, makeCtorNameId());
}

auto Binder::CompleteClass::hasUserDeclaredAssignmentOperator(
    bool moveForm) const -> bool {
  return views::any_function(
      classSymbol->find(TokenKind::T_EQUAL), [&](FunctionSymbol* fn) {
        if (moveForm) return classSymbol->isMoveAssignmentOperator(fn);
        return classSymbol->isCopyAssignmentOperator(fn);
      });
}

void Binder::CompleteClass::addCopyAssignmentOperator() {
  if (hasUserDeclaredAssignmentOperator(/*moveForm=*/false)) return;

  auto constRefType = control()->getLvalueReferenceType(
      control()->getQualType(classSymbol->type(), CvQualifiers::kConst));
  auto retType = control()->getLvalueReferenceType(classSymbol->type());

  auto symbol =
      newDefaultedFunction(control()->getOperatorId(TokenKind::T_EQUAL),
                           control()->getFunctionType(retType, {constRefType}));
  addFunctionToClassScope(symbol);
  attachDeclaration(symbol,
                    OperatorFunctionIdAST::create(pool, TokenKind::T_EQUAL));
}

void Binder::CompleteClass::addMoveAssignmentOperator() {
  if (hasUserDeclaredAssignmentOperator(/*moveForm=*/true)) return;

  auto rvalRefType = control()->getRvalueReferenceType(classSymbol->type());
  auto retType = control()->getLvalueReferenceType(classSymbol->type());

  auto symbol =
      newDefaultedFunction(control()->getOperatorId(TokenKind::T_EQUAL),
                           control()->getFunctionType(retType, {rvalRefType}));
  addFunctionToClassScope(symbol);
  attachDeclaration(symbol,
                    OperatorFunctionIdAST::create(pool, TokenKind::T_EQUAL));
}

auto Binder::CompleteClass::hasNonCopyConstructibleSubobject(
    bool moveForm) const -> bool {
  auto traits = binder.traits;

  auto subobjectIsNotCopyConstructible =
      [&](const Type* type, ClassSymbol* objectClass = nullptr) {
        auto subobject = completeSubobjectClass(type);
        if (!subobject) return false;
        if (hasUnusableDestructor(subobject, objectClass)) return true;

        auto constructor =
            selectSubobjectConstructor(subobject, type, !moveForm, moveForm);
        return !constructor ||
               !isSubobjectMemberUsable(constructor, subobject, objectClass);
      };

  for (auto base : classSymbol->baseClasses()) {
    auto baseClass = symbol_cast<ClassSymbol>(base->symbol());
    if (baseClass &&
        subobjectIsNotCopyConstructible(baseClass->type(), classSymbol))
      return true;
  }

  for (auto field : views::members(classSymbol) | views::non_static_fields) {
    auto type = field->type();
    if (!moveForm && type_cast<RvalueReferenceType>(type)) return true;

    auto element = traits.remove_all_extents(type);
    if (subobjectIsNotCopyConstructible(element)) return true;

    auto variant =
        classSymbol->isUnion() ? unqualified_cast<ClassType>(element) : nullptr;
    if (!variant || !variant->symbol()) continue;
    auto constructor = selectSubobjectConstructor(
        variant->symbol()->resolvedDefinition(), element, !moveForm, moveForm);
    if (constructor && !traits.is_trivial_special_member(constructor))
      return true;
  }

  return false;
}

auto Binder::CompleteClass::hasNonAssignableSubobject(bool moveForm) const
    -> bool {
  auto& traits = binder.traits;

  for (auto base : classSymbol->baseClasses()) {
    auto baseClass = resolved_base_class(base);
    if (baseClass &&
        subobjectAssignmentIsUnusable(baseClass->type(), moveForm, classSymbol))
      return true;
  }

  for (auto field : views::members(classSymbol) | views::non_static_fields) {
    auto type = field->type();
    if (traits.is_reference(type)) return true;

    auto element = traits.remove_all_extents(type);
    if (traits.is_const(element) &&
        !traits.is_class_or_union(traits.remove_cv(element)))
      return true;

    if (subobjectAssignmentIsUnusable(element, moveForm)) return true;

    if (classSymbol->isUnion() && traits.is_class_or_union(element) &&
        !(moveForm ? traits.is_trivially_move_assignable(element)
                   : traits.is_trivially_copy_assignable(element)))
      return true;
  }

  return false;
}

auto Binder::CompleteClass::subobjectAssignmentIsUnusable(
    const Type* type, bool moveForm, ClassSymbol* objectClass) const -> bool {
  auto subobject = completeSubobjectClass(type);
  if (!subobject) return false;

  auto arena = binder.unit_->arena();
  auto sourceType = moveForm ? type : binder.traits.add_const(type);
  auto target = ThisExpressionAST::create(arena, ValueCategory::kLValue, type);
  auto source = ThisExpressionAST::create(
      arena, moveForm ? ValueCategory::kXValue : ValueCategory::kLValue,
      sourceType);

  OverloadResolution resolution{binder.unit_};
  auto assignment = resolution.lookupOperator(nullptr, type, TokenKind::T_EQUAL,
                                              sourceType, target, source);
  if (resolution.wasLastLookupAmbiguous()) return true;
  return !isSubobjectMemberUsable(assignment, subobject, objectClass);
}

void Binder::CompleteClass::selectDestructor() {
  auto selected = binder.traits.select_destructor(classSymbol);
  if (!selected) {
    binder.error(classSymbol->location(),
                 "overload resolution fails to select a destructor");
    return;
  }
  classSymbol->setSelectedDestructor(selected);
}

void Binder::CompleteClass::addDestructor() {
  if (classSymbol->destructor()) {
    selectDestructor();
    return;
  }

  auto symbol = newDefaultedFunction(
      control()->getDestructorId(classSymbol->name()),
      control()->getFunctionType(control()->getVoidType(), {}));

  auto overriddenFunctions =
      binder.findOverriddenFunctions(classSymbol, symbol);
  if (!overriddenFunctions.empty()) {
    symbol->setVirtual(true);
    for (auto overridden : overriddenFunctions)
      symbol->addOverriddenFunction(overridden);
  }

  classSymbol->addSymbol(symbol);

  auto dtorId = makeDestructorId(classSymbol);
  attachDeclaration(symbol, dtorId);
}

void Binder::CompleteClass::synthesizeStructorVariants() {
  auto layout = classSymbol->layout();
  if (!layout) return;

  const bool hasVirtualBases = !layout->virtualBases().empty();

  if (hasVirtualBases) {
    for (auto ctor : classSymbol->declaredConstructors()) {
      if (ctor->hasDeferredDeletion() || ctor->templateDeclaration()) continue;
      binder.synthesizeCompleteObjectCtor(ctor);
    }
  }

  if (auto dtor = classSymbol->destructor(); dtor && !dtor->isDeleted()) {
    if (hasVirtualBases && !dtor->completeObjectVariant())
      synthesizeCompleteObjectDtor(dtor);
    if (dtor->isVirtual() && !dtor->deletingDtorVariant())
      synthesizeDeletingDtor(dtor);
  }
}

auto Binder::CompleteClass::newStructorVariant(FunctionSymbol* principal)
    -> FunctionSymbol* {
  auto variant =
      control()->newFunctionSymbol(classSymbol, principal->location());
  variant->setName(principal->name());
  variant->setType(principal->type());
  variant->setDefined(true);
  variant->setLanguageLinkage(LanguageKind::kCXX);
  variant->setStructorPrincipal(principal);
  variant->setInline(principal->isInline());
  variant->setConstexpr(principal->isConstexpr());
  variant->setConsteval(principal->isConsteval());
  binder.inheritDeclarationAttributes(variant, principal);

  binder.declareSynthesizedParameters(
      variant, type_cast<FunctionType>(principal->type()),
      principal->location());

  return variant;
}

auto Binder::CompleteClass::makeThisExpr() -> ExpressionAST* {
  auto thisExpr = ThisExpressionAST::create(pool);
  thisExpr->type = control()->getPointerType(classSymbol->type());
  thisExpr->valueCategory = ValueCategory::kPrValue;
  return thisExpr;
}

auto Binder::CompleteClass::makeSelfExpr() -> ExpressionAST* {
  auto self = UnaryExpressionAST::create(pool);
  self->op = TokenKind::T_STAR;
  self->expression = makeThisExpr();
  self->type = classSymbol->type();
  self->valueCategory = ValueCategory::kLValue;
  return self;
}

auto Binder::CompleteClass::assignedObject(FunctionSymbol* fn)
    -> ExpressionAST* {
  if (auto object = fn->explicitObjectParameter()) return makeParamRef(object);
  return makeSelfExpr();
}

auto Binder::CompleteClass::assignsArrayElementwise(FieldSymbol* field,
                                                    bool isMove) const -> bool {
  if (!field->name()) return false;
  auto& traits = binder.traits;
  auto elementType = traits.remove_all_extents(field->type());
  if (elementType == field->type()) return false;
  auto target = control()->getLvalueReferenceType(elementType);
  const Type* source = control()->getLvalueReferenceType(
      traits.add_cv(elementType, CvQualifiers::kConst));
  if (isMove) source = control()->getRvalueReferenceType(elementType);
  return !traits.is_trivially_assignable(target, source);
}

auto Binder::CompleteClass::arrayMemberAssignment(
    TypeChecker& check, FunctionSymbol* fn, FieldSymbol* field,
    ParameterSymbol* source, bool isMove) -> StatementAST* {
  auto loops = elementLoops(check, fn, field, field->location());
  check.setScope(loops.scope);

  auto target = memberSubobject(assignedObject(fn), field);
  for (auto index : indexValues(loops.indices))
    target = arrayElement(target, index);

  auto element = memberSubobject(makeParamRef(source), field);
  for (auto index : indexValues(loops.indices))
    element = arrayElement(element, index);

  auto assignment = AssignmentExpressionAST::create(pool);
  assignment->leftExpression = target;
  assignment->op = TokenKind::T_EQUAL;
  assignment->rightExpression =
      makeSourceSubobjectRef(element, element->type, isMove);

  auto statement = ExpressionStatementAST::create(pool);
  statement->expression = assignment;
  check.check(&statement->expression);
  check.setScope(fn);
  return loops.enclose(statement);
}

auto Binder::CompleteClass::baseAssignmentStatement(
    TypeChecker& check, FunctionSymbol* fn, ClassSymbol* base,
    ParameterSymbol* source, bool isMove) -> StatementAST* {
  auto callee = MemberExpressionAST::create(pool);
  callee->baseExpression = assignedObject(fn);
  callee->accessOp = TokenKind::T_DOT;
  callee->nestedNameSpecifier = makeQualifier(base);
  callee->unqualifiedId =
      OperatorFunctionIdAST::create(pool, TokenKind::T_EQUAL);

  auto argument = ImplicitCastExpressionAST::create(pool);
  argument->castKind = ImplicitCastKind::kDerivedToBaseConversion;
  argument->expression = makeParamRef(source);
  argument->type =
      isMove ? base->type()
             : control()->getQualType(base->type(), CvQualifiers::kConst);
  argument->valueCategory =
      isMove ? ValueCategory::kXValue : ValueCategory::kLValue;

  auto call = CallExpressionAST::create(pool);
  call->baseExpression = callee;
  call->expressionList = make_list_node<ExpressionAST>(pool, argument);
  check.check(&call->baseExpression);

  auto statement = ExpressionStatementAST::create(pool);
  statement->expression = call;
  check.check(&statement->expression);
  return statement;
}

auto Binder::CompleteClass::makeParamRef(ParameterSymbol* param)
    -> ExpressionAST* {
  auto idExpr = IdExpressionAST::create(pool);
  if (auto id = name_cast<Identifier>(param->name()))
    idExpr->unqualifiedId = NameIdAST::create(pool, id);
  idExpr->symbol = param;
  idExpr->type = binder.traits.remove_reference(param->type());
  idExpr->valueCategory = ValueCategory::kLValue;
  return idExpr;
}

auto Binder::CompleteClass::makeForwardedParamRef(ParameterSymbol* param)
    -> ExpressionAST* {
  auto argExpr = makeParamRef(param);
  auto paramType = binder.traits.remove_cv(param->type());
  if (binder.traits.is_reference(paramType)) return argExpr;
  if (binder.traits.is_class_or_union(paramType)) {
    argExpr->valueCategory = ValueCategory::kPrValue;
    return argExpr;
  }
  auto load = ImplicitCastExpressionAST::create(pool);
  load->castKind = ImplicitCastKind::kLValueToRValueConversion;
  load->expression = argExpr;
  load->type = binder.traits.remove_cv(argExpr->type);
  load->valueCategory = ValueCategory::kPrValue;
  return load;
}

auto Binder::CompleteClass::makeQualifier(ClassSymbol* cls)
    -> NestedNameSpecifierAST* {
  auto nns = SimpleNestedNameSpecifierAST::create(pool);
  nns->identifier = name_cast<Identifier>(cls->name());
  nns->symbol = cls;
  return nns;
}

auto Binder::CompleteClass::typeSpecifier(const Type* type) -> SpecifierAST* {
  auto specifier = NamedTypeSpecifierAST::create(pool);
  specifier->symbol = control()->getTypeArgumentSymbol(type);
  return specifier;
}

auto Binder::CompleteClass::declarationStatement(VariableSymbol* variable)
    -> StatementAST* {
  auto id = IdDeclaratorAST::create(pool);
  id->unqualifiedId =
      NameIdAST::create(pool, name_cast<Identifier>(variable->name()));
  auto declarator = DeclaratorAST::create(pool);
  declarator->coreDeclarator = id;
  auto init = InitDeclaratorAST::create(pool);
  init->declarator = declarator;
  init->symbol = variable;
  init->initializer = variable->initializer();
  auto declaration = SimpleDeclarationAST::create(pool);
  declaration->declSpecifierList =
      make_list_node<SpecifierAST>(pool, typeSpecifier(variable->type()));
  declaration->initDeclaratorList = make_list_node(pool, init);
  auto statement = DeclarationStatementAST::create(pool);
  statement->declaration = declaration;
  return statement;
}

auto Binder::CompleteClass::variableReference(VariableSymbol* variable)
    -> IdExpressionAST* {
  auto reference = IdExpressionAST::create(pool);
  reference->symbol = variable;
  reference->unqualifiedId =
      NameIdAST::create(pool, name_cast<Identifier>(variable->name()));
  reference->type = variable->type();
  reference->valueCategory = ValueCategory::kLValue;
  return reference;
}

auto Binder::CompleteClass::variableValue(VariableSymbol* variable)
    -> ExpressionAST* {
  auto value = ImplicitCastExpressionAST::create(pool);
  value->castKind = ImplicitCastKind::kLValueToRValueConversion;
  value->expression = variableReference(variable);
  value->type = variable->type();
  value->valueCategory = ValueCategory::kPrValue;
  return value;
}

auto Binder::CompleteClass::makeStructorCallStatement(FunctionSymbol* callee,
                                                      ExpressionAST* objectPtr)
    -> StatementAST* {
  auto calleeClass = symbol_cast<ClassSymbol>(callee->parent());

  auto member = MemberExpressionAST::create(pool);
  member->baseExpression = objectPtr;
  member->accessOp = TokenKind::T_MINUS_GREATER;
  member->nestedNameSpecifier =
      calleeClass ? makeQualifier(calleeClass) : nullptr;
  if (name_cast<DestructorId>(callee->name())) {
    member->unqualifiedId = makeDestructorId(calleeClass);
  } else if (auto id = name_cast<Identifier>(callee->name())) {
    member->unqualifiedId = NameIdAST::create(pool, id);
  }
  member->symbol = callee;
  member->type = callee->type();
  member->valueCategory = ValueCategory::kPrValue;

  auto call = CallExpressionAST::create(pool);
  call->baseExpression = member;
  call->type = control()->getVoidType();
  call->valueCategory = ValueCategory::kPrValue;

  auto stmt = ExpressionStatementAST::create(pool);
  stmt->expression = call;
  return stmt;
}

auto Binder::CompleteClass::selectSubobjectConstructor(ClassSymbol* subobject,
                                                       const Type* type,
                                                       bool isCopy,
                                                       bool isMove) const
    -> FunctionSymbol* {
  auto traits = binder.traits;
  if (isCopy) {
    const Type* source = traits.add_const_ref(type);
    return traits.select_constructor(subobject, std::span{&source, 1});
  }
  if (isMove) {
    const Type* source = control()->getRvalueReferenceType(type);
    return traits.select_constructor(subobject, std::span{&source, 1});
  }
  return traits.select_constructor(subobject, {});
}

void Binder::CompleteClass::synthesizeCompleteObjectCtor(FunctionSymbol* ctor) {
  auto canonical = ctor->canonical();
  auto variant = canonical->completeObjectVariant();
  if (!variant) {
    variant = newStructorVariant(ctor);
    canonical->setCompleteObjectVariant(variant);
  }
  ctor->setCompleteObjectVariant(variant);

  auto initializers = ctor->constructorInitializers();
  if (!initializers) return;

  if (auto target = ctor->delegatingConstructor())
    binder.synthesizeCompleteObjectCtor(target);

  binder.attachSynthesizedBody(variant, makeCtorNameId(),
                               ctor->declaration()->functionBody);
  variant->setConstructorInitializers(*initializers);
}

void Binder::CompleteClass::synthesizeCompleteObjectDtor(FunctionSymbol* dtor) {
  auto variant = newStructorVariant(dtor);
  variant->setVirtual(dtor->isVirtual());

  auto compound = CompoundStatementAST::create(pool);
  compound->symbol = control()->newBlockSymbol(variant, dtor->location());
  variant->addSymbol(compound->symbol);

  auto body = CompoundStatementFunctionBodyAST::create(pool);
  body->statement = compound;
  binder.attachSynthesizedBody(variant, makeDestructorId(classSymbol), body);
  dtor->setCompleteObjectVariant(variant);
}

void Binder::CompleteClass::synthesizeDeletingDtor(FunctionSymbol* dtor) {
  auto variant = newStructorVariant(dtor);
  variant->setVirtual(true);

  auto completeDtor = dtor->completeObjectVariant();
  if (!completeDtor) completeDtor = dtor;
  auto destructionStatement =
      makeStructorCallStatement(completeDtor, makeThisExpr());

  auto operatorDelete = resolveUsualOperatorDelete(binder.unit_, classSymbol,
                                                   classSymbol->type(), false);
  if (!operatorDelete) {
    binder.error(dtor->location(), "no suitable deallocation function");
    return;
  }

  auto signature = deallocationSignatureOf(binder.unit_, operatorDelete);
  if (signature->isDestroying) {
    binder.error(dtor->location(),
                 "destroying operator delete is not supported");
    return;
  }

  auto calleeExpr = IdExpressionAST::create(pool);
  calleeExpr->unqualifiedId =
      OperatorFunctionIdAST::create(pool, TokenKind::T_DELETE);
  calleeExpr->symbol = operatorDelete;
  calleeExpr->type = operatorDelete->type();
  calleeExpr->valueCategory = ValueCategory::kLValue;

  auto voidPtrType = control()->getPointerType(control()->getVoidType());
  auto thisAsVoidPtr = ImplicitCastExpressionAST::create(pool);
  thisAsVoidPtr->castKind = ImplicitCastKind::kPointerConversion;
  thisAsVoidPtr->expression = makeThisExpr();
  thisAsVoidPtr->type = voidPtrType;
  thisAsVoidPtr->valueCategory = ValueCategory::kPrValue;

  auto call = CallExpressionAST::create(pool);
  call->baseExpression = calleeExpr;
  call->expressionList = make_list_node<ExpressionAST>(pool, thisAsVoidPtr);
  call->type = control()->getVoidType();
  call->valueCategory = ValueCategory::kPrValue;

  auto argumentsTail = &call->expressionList->next;
  const auto& parameterTypes =
      type_cast<FunctionType>(operatorDelete->type())->parameterTypes();

  auto appendArgument = [&](std::size_t index, std::uint64_t value) {
    auto literal = IntLiteralExpressionAST::create(pool);
    literal->literal = control()->integerLiteral(std::to_string(value));
    literal->type = parameterTypes[index];
    literal->valueCategory = ValueCategory::kPrValue;
    *argumentsTail = make_list_node<ExpressionAST>(pool, literal);
    argumentsTail = &(*argumentsTail)->next;
  };

  auto memoryLayout = control()->memoryLayout();

  if (signature->hasSize)
    appendArgument(1, memoryLayout->sizeOf(classSymbol->type()).value_or(0));

  if (signature->hasAlignment)
    appendArgument(signature->hasSize ? 2 : 1,
                   memoryLayout->alignmentOf(classSymbol->type()).value_or(1));

  auto stmt = ExpressionStatementAST::create(pool);
  stmt->expression = call;

  auto compound = CompoundStatementAST::create(pool);
  compound->symbol = control()->newBlockSymbol(variant, dtor->location());
  variant->addSymbol(compound->symbol);

  auto destruction = CompoundStatementAST::create(pool);
  destruction->statementList =
      make_list_node<StatementAST>(pool, destructionStatement);
  auto cleanup = CompoundStatementAST::create(pool);
  auto rethrow = ThrowExpressionAST::create(pool);
  rethrow->throwLoc = dtor->location();
  rethrow->type = control()->getVoidType();
  rethrow->valueCategory = ValueCategory::kPrValue;
  auto rethrowStatement = ExpressionStatementAST::create(pool);
  rethrowStatement->expression = rethrow;
  cleanup->statementList =
      make_list_node<StatementAST>(pool, stmt->clone(pool));
  cleanup->statementList->next =
      make_list_node<StatementAST>(pool, rethrowStatement);
  auto handler = HandlerAST::create(pool);
  handler->catchLoc = dtor->location();
  handler->symbol =
      control()->newBlockSymbol(compound->symbol, dtor->location());
  compound->symbol->addSymbol(handler->symbol);
  handler->exceptionDeclaration = EllipsisExceptionDeclarationAST::create(pool);
  handler->statement = cleanup;
  auto guardedDestruction = TryBlockStatementAST::create(pool);
  guardedDestruction->tryLoc = dtor->location();
  guardedDestruction->statement = destruction;
  guardedDestruction->handlerList = make_list_node(pool, handler);
  compound->statementList =
      make_list_node<StatementAST>(pool, guardedDestruction);
  compound->statementList->next = make_list_node<StatementAST>(pool, stmt);

  auto body = CompoundStatementFunctionBodyAST::create(pool);
  body->statement = compound;

  auto dtorId = makeDestructorId(classSymbol);

  binder.attachSynthesizedBody(variant, dtorId, body);
  dtor->setDeletingDtorVariant(variant);
  if (dtor->isDefinitionRequired())
    ASTRewriter::requireDefinitionsNamedBy(binder.unit_,
                                           variant->declaration());
}

void Binder::CompleteClass::synthesizeMemberwiseBodies() {
  if (classSymbol->isUnion()) return;

  auto hasDefaultedBody = [&](FunctionSymbol* fn) {
    if (!fn) return false;
    auto def = fn->declaration();
    return def && ast_cast<DefaultFunctionBodyAST>(def->functionBody);
  };

  auto needsBodyNow = [&](FunctionSymbol* fn) {
    if (!hasDefaultedBody(fn) || fn->isDeleted()) return false;
    (void)ensureSourceParameter(fn);
    if (!fn->isDefinitionRequired()) return false;
    return !binder.unit_->typeTraits().is_deleted_function(fn);
  };

  for (auto fn : classSymbol->declaredConstructors()) {
    if (!needsBodyNow(fn)) continue;
    if (classSymbol->isCopyConstructor(fn))
      synthesizeCopyMoveCtorBody(fn, /*isMove=*/false);
    else if (classSymbol->isMoveConstructor(fn))
      synthesizeCopyMoveCtorBody(fn, /*isMove=*/true);
  }

  for (auto fn :
       classSymbol->find(TokenKind::T_EQUAL) | views::member_functions) {
    if (!needsBodyNow(fn)) continue;
    if (classSymbol->isCopyAssignmentOperator(fn))
      synthesizeCopyMoveAssignBody(fn, /*isMove=*/false);
    else if (classSymbol->isMoveAssignmentOperator(fn))
      synthesizeCopyMoveAssignBody(fn, /*isMove=*/true);
  }
}

void Binder::CompleteClass::typeFieldInitializers() {
  for (auto field : views::members(classSymbol) | views::non_static_fields) {
    if (field->hasPendingInitializer()) continue;

    auto init = field->initializer();
    if (!init) continue;

    TypeChecker check{binder.unit_};
    check.setScope(classSymbol);
    check.setReportErrors(binder.reportErrors());
    check.check_field_initializer(field);
  }
}

auto Binder::CompleteClass::ensureSourceParameter(FunctionSymbol* fn)
    -> ParameterSymbol* {
  if (auto params = fn->functionParameters()) {
    for (auto param : views::members(params) | views::parameters) {
      if (!param->isExplicitObject()) return param;
    }
  }

  auto funcType = type_cast<FunctionType>(fn->type());
  if (!funcType || funcType->parameterTypes().size() != 1) return nullptr;

  auto params = control()->newFunctionParametersSymbol(fn, {});
  fn->addSymbol(params);

  auto param = control()->newParameterSymbol(params, fn->location());
  param->setType(funcType->parameterTypes()[0]);
  params->addSymbol(param);
  return param;
}

auto Binder::CompleteClass::makeSourceSubobjectRef(ExpressionAST* expr,
                                                   const Type* type,
                                                   bool isMove)
    -> ExpressionAST* {
  if (!isMove) return expr;
  auto cast = ImplicitCastExpressionAST::create(pool);
  cast->castKind = ImplicitCastKind::kIdentity;
  cast->expression = expr;
  cast->type = type;
  cast->valueCategory = ValueCategory::kXValue;
  return cast;
}

void Binder::CompleteClass::synthesizeDefaultConstructorBody(
    FunctionSymbol* fn) {
  auto def = fn->declaration();
  if (!def || !ast_cast<DefaultFunctionBodyAST>(def->functionBody)) return;

  auto body = CompoundStatementFunctionBodyAST::create(pool);
  body->statement = CompoundStatementAST::create(pool);
  def->functionBody = body;

  TypeChecker check{binder.unit_};
  check.setScope(fn);
  check.setReportErrors(false);
  check.check_mem_initializers(body);
}

void Binder::CompleteClass::synthesizeCopyMoveCtorBody(FunctionSymbol* fn,
                                                       bool isMove) {
  auto def = fn->declaration();
  if (!def || !ast_cast<DefaultFunctionBodyAST>(def->functionBody)) return;

  auto param = ensureSourceParameter(fn);
  if (!param) return;

  auto traits = binder.traits;

  List<MemInitializerAST*>* memInits = nullptr;
  auto tail = &memInits;
  auto append = [&](MemInitializerAST* init) {
    *tail = make_list_node<MemInitializerAST>(pool, init);
    tail = &(*tail)->next;
  };

  for (auto virtualBase : potentially_constructed_virtual_bases(classSymbol))
    append(copiedBaseInitializer(virtualBase, virtualBase, param, isMove));

  for (auto base : classSymbol->baseClasses()) {
    if (base->isVirtual()) continue;
    auto baseSym = resolved_base_class(base);
    if (!baseSym) continue;
    append(copiedBaseInitializer(base, baseSym, param, isMove));
  }

  for (auto field : views::members(classSymbol) | views::non_static_fields) {
    if (!binder.traits.is_nonstatic_data_member(field)) continue;
    auto init = ParenMemInitializerAST::create(pool);
    if (auto id = name_cast<Identifier>(field->name()))
      init->unqualifiedId = NameIdAST::create(pool, id);
    init->symbol = field;
    init->expressionList = make_list_node<ExpressionAST>(
        pool, copiedMemberSource(field, param, isMove));
    append(init);
  }

  auto body = CompoundStatementFunctionBodyAST::create(pool);
  body->memInitializerList = memInits;
  body->statement = CompoundStatementAST::create(pool);
  def->functionBody = body;

  TypeChecker check{binder.unit_};
  check.setScope(fn);
  check.setReportErrors(false);
  check.check_mem_initializers(body, ArrayCopyPolicy::kElementwiseCopyAllowed);
}

auto Binder::CompleteClass::copiedBaseInitializer(Symbol* subobject,
                                                  ClassSymbol* baseClass,
                                                  ParameterSymbol* source,
                                                  bool isMove)
    -> MemInitializerAST* {
  auto init = ParenMemInitializerAST::create(pool);
  if (auto id = name_cast<Identifier>(baseClass->name()))
    init->unqualifiedId = NameIdAST::create(pool, id);
  init->symbol = subobject;

  auto cast = ImplicitCastExpressionAST::create(pool);
  cast->castKind = ImplicitCastKind::kDerivedToBaseConversion;
  cast->expression = makeParamRef(source);
  cast->type =
      isMove ? baseClass->type()
             : control()->getQualType(baseClass->type(), CvQualifiers::kConst);
  cast->valueCategory =
      isMove ? ValueCategory::kXValue : ValueCategory::kLValue;
  init->expressionList = make_list_node<ExpressionAST>(pool, cast);
  return init;
}

auto Binder::CompleteClass::copiesRepresentation(FieldSymbol* field) const
    -> bool {
  return !field->name() && binder.traits.is_union(field->type());
}

auto Binder::CompleteClass::copiedMemberSource(FieldSymbol* field,
                                               ParameterSymbol* source,
                                               bool isMove) -> ExpressionAST* {
  auto member = memberSubobject(makeParamRef(source), field);
  if (copiesRepresentation(field)) {
    auto representation = ImplicitCastExpressionAST::create(pool);
    representation->castKind = ImplicitCastKind::kLValueToRValueConversion;
    representation->expression = member;
    representation->type = binder.traits.remove_cv(member->type);
    representation->valueCategory = ValueCategory::kPrValue;
    return representation;
  }
  if (binder.traits.is_reference(field->type())) return member;
  return makeSourceSubobjectRef(member, member->type, isMove);
}

void Binder::CompleteClass::synthesizeCopyMoveAssignBody(FunctionSymbol* fn,
                                                         bool isMove) {
  auto def = fn->declaration();
  if (!def || !ast_cast<DefaultFunctionBodyAST>(def->functionBody)) return;

  auto param = ensureSourceParameter(fn);
  if (!param) return;

  auto traits = binder.traits;

  TypeChecker check{binder.unit_};
  check.setScope(fn);

  List<StatementAST*>* stmts = nullptr;
  auto tail = &stmts;
  auto append = [&](StatementAST* stmt) {
    *tail = make_list_node<StatementAST>(pool, stmt);
    tail = &(*tail)->next;
  };

  auto appendAssignment = [&](ExpressionAST* lhs, ExpressionAST* rhs,
                              bool resolve) {
    auto assign = AssignmentExpressionAST::create(pool);
    assign->leftExpression = lhs;
    assign->op = TokenKind::T_EQUAL;
    assign->rightExpression = rhs;
    auto stmt = ExpressionStatementAST::create(pool);
    stmt->expression = assign;
    if (resolve) {
      check.check(&stmt->expression);
    } else {
      assign->type = lhs->type;
      assign->valueCategory = ValueCategory::kLValue;
    }
    append(stmt);
  };

  for (auto base : classSymbol->baseClasses()) {
    auto baseSym = resolved_base_class(base);
    if (!baseSym) continue;
    append(baseAssignmentStatement(check, fn, baseSym, param, isMove));
  }

  for (auto field : views::members(classSymbol) | views::non_static_fields) {
    if (!binder.traits.is_nonstatic_data_member(field)) continue;
    if (assignsArrayElementwise(field, isMove)) {
      append(arrayMemberAssignment(check, fn, field, param, isMove));
      continue;
    }

    auto id = name_cast<Identifier>(field->name());
    auto fieldType = traits.remove_reference(field->type());

    auto lhs = memberSubobject(assignedObject(fn), field);

    auto access = MemberExpressionAST::create(pool);
    access->baseExpression = makeParamRef(param);
    access->accessOp = TokenKind::T_DOT;
    if (id) access->unqualifiedId = NameIdAST::create(pool, id);
    access->symbol = field;
    access->type =
        isMove ? fieldType : traits.add_cv(fieldType, CvQualifiers::kConst);
    access->valueCategory = ValueCategory::kLValue;

    const auto bitwiseCopy = copiesRepresentation(field) ||
                             traits.is_array(traits.remove_cv(fieldType));
    if (bitwiseCopy) {
      auto load = ImplicitCastExpressionAST::create(pool);
      load->castKind = ImplicitCastKind::kLValueToRValueConversion;
      load->expression = access;
      load->type = traits.remove_cv(access->type);
      load->valueCategory = ValueCategory::kPrValue;
      appendAssignment(lhs, load, /*resolve=*/false);
    } else {
      appendAssignment(lhs,
                       makeSourceSubobjectRef(access, access->type, isMove),
                       /*resolve=*/true);
    }
  }

  auto returnStmt = ReturnStatementAST::create(pool);
  returnStmt->expression = assignedObject(fn);
  append(returnStmt);

  auto compound = CompoundStatementAST::create(pool);
  compound->statementList = stmts;

  auto body = CompoundStatementFunctionBodyAST::create(pool);
  body->statement = compound;
  def->functionBody = body;
}

struct [[nodiscard]] Binder::BuildRecordLayout {
  Binder& binder;
  ClassSymbol* classSymbol;
  const MemoryLayout* memoryLayout;
  std::unique_ptr<ClassLayout> layout;

  int calculatedSize = 0;
  int calculatedAlignment = 1;
  std::uint64_t runningSizeof = 0;
  std::uint64_t emptyComponentEnd = 0;
  std::uint64_t emittedEnd = 0;
  std::uint32_t currentIndex = 0;

  std::uint64_t nextBitPos = 0;
  int runStartByte = 0;
  std::uint32_t runIndex = 0;
  bool inBitfieldRun = false;
  std::vector<FieldSymbol*> runFields;
  std::multimap<std::uint64_t, EmptySubobjectComponent> placedComponents;
  std::uint64_t maxPlacedComponentSpan = 0;
  std::uint64_t maxPlacedSubobjectOffset = 0;
  std::uint64_t largestEmptySubobjectSize = 0;
  using EmptySubobjectWalk =
      std::vector<std::pair<const EmptySubobjectComponent*, std::uint64_t>>;
  EmptySubobjectWalk placedWalk;
  EmptySubobjectWalk candidateWalk;
  std::vector<std::pair<ClassSymbol*, ClassLayout::MemberInfo>>
      indirectPrimaryPlacements;

  struct AllocatedBase {
    ClassSymbol* symbol = nullptr;
    bool isVirtual = false;

    [[nodiscard]] auto operator==(const AllocatedBase&) const -> bool = default;
  };

  std::vector<std::pair<ClassSymbol*, AllocatedBase>> indirectPrimaryOwners;

  int packValue = 0;

  BuildRecordLayout(Binder& b, ClassSymbol* cls)
      : binder(b),
        classSymbol(cls),
        memoryLayout(b.control()->memoryLayout()),
        layout(std::make_unique<ClassLayout>()) {
    packValue = cls->packAlignment();
  }

  auto control() const -> Control* { return binder.control(); }

  auto operator()() -> std::expected<bool, std::string>;
  auto validate() -> std::expected<bool, std::string>;
  void completeFieldTypes();
  [[nodiscard]] auto computeAbiEmpty() const -> bool;
  [[nodiscard]] auto hasOnlyZeroSizeDataMembers(ClassSymbol* candidate) const
      -> bool;
  [[nodiscard]] auto isNearlyEmptyClass(ClassSymbol* classSymbol) const -> bool;
  [[nodiscard]] auto selectPrimaryBase() const -> std::pair<ClassSymbol*, bool>;
  void padTo(std::uint64_t offset);
  void layoutVtable();
  void layoutBases();
  void layoutVirtualBases();
  void recordIndirectPrimaryPlacement(ClassSymbol* primary,
                                      ClassLayout::MemberInfo info);
  [[nodiscard]] auto indirectPrimaryPlacement(ClassSymbol* primary) const
      -> std::optional<ClassLayout::MemberInfo>;
  void assignIndirectPrimaryOwners();
  [[nodiscard]] auto isIndirectPrimary(ClassSymbol* base) const -> bool;
  void assignIndirectPrimaryOwner(ClassSymbol* cls, AllocatedBase owner);
  [[nodiscard]] auto ownsIndirectPrimary(AllocatedBase owner,
                                         ClassSymbol* primary) const -> bool;
  using IndirectPrimaryOffsets =
      std::vector<std::pair<ClassSymbol*, std::uint64_t>>;
  void appendPrimaryChain(IndirectPrimaryOffsets& primaries, ClassSymbol* cls,
                          AllocatedBase owner, std::uint64_t offset) const;
  [[nodiscard]] auto indirectPrimariesAllocatedWith(AllocatedBase root) const
      -> IndirectPrimaryOffsets;
  [[nodiscard]] auto baseNonVirtualSize(ClassSymbol* base) -> std::uint64_t;
  [[nodiscard]] auto allocateBaseSubobject(ClassSymbol* base, bool isVirtual)
      -> ClassLayout::MemberInfo;
  void growSizeof(std::uint64_t offset, std::uint64_t sizeInBytes);
  void recordEmptyComponent(std::uint64_t offset, std::uint64_t sizeInBytes);
  [[nodiscard]] static auto elementDisplacement(
      const EmptySubobjectComponent& component, std::uint64_t displacement)
      -> std::optional<std::uint64_t>;

  [[nodiscard]] auto allocatedEnd(const EmptySubobjectComponent& component,
                                  std::uint64_t address) const -> std::uint64_t;
  [[nodiscard]] auto hasEmptySubobjectAt(const EmptySubobjectComponent& placed,
                                         ClassSymbol* symbol,
                                         std::uint64_t address) -> bool;

  [[nodiscard]] auto placedAt(ClassSymbol* symbol, std::uint64_t address)
      -> bool;

  [[nodiscard]] auto conflictsAt(const EmptySubobjectComponent& candidate,
                                 std::uint64_t offset) -> bool;

  [[nodiscard]] auto conflictsAt(
      const std::vector<EmptySubobjectComponent>& candidates,
      std::uint64_t offset) -> bool;

  [[nodiscard]] auto classSubobjectOffset(
      const std::vector<EmptySubobjectComponent>& candidates, bool tryZero,
      std::uint64_t alignment) -> std::uint64_t;
  void appendCandidate(std::vector<EmptySubobjectComponent>& candidates,
                       ClassSymbol* symbol, bool isCompleteObject,
                       std::uint64_t offset,
                       std::optional<std::uint64_t> allocatedSize,
                       ClassSubobjectExtent extent = {});
  void recordClassSubobject(ClassSymbol* symbol, bool isCompleteObject,
                            std::uint64_t offset,
                            std::optional<std::uint64_t> allocatedSize,
                            ClassSubobjectExtent extent = {});
  [[nodiscard]] auto allocatedBaseSize(ClassSymbol* base) -> std::uint64_t;
  [[nodiscard]] auto allocatedFieldSize(FieldSymbol* field) const
      -> std::optional<std::uint64_t>;
  auto layoutFields() -> std::expected<bool, std::string>;
  auto layoutBitfield(FieldSymbol* field) -> std::expected<bool, std::string>;
  [[nodiscard]] auto regularFieldOffset(FieldSymbol* field,
                                        bool isEmptyDataMember)
      -> std::uint64_t;
  void layoutZeroWidthBitfield(FieldSymbol* field);
  auto layoutRegularField(FieldSymbol* field)
      -> std::expected<bool, std::string>;
  void closeBitfieldRun();
  [[nodiscard]] auto isPackedClass() const -> bool;
  [[nodiscard]] auto packAlignment(int alignment) const -> int;
  [[nodiscard]] auto keepsBitFieldInAllocationUnit(FieldSymbol* field) const
      -> bool;
  [[nodiscard]] auto alignedAttributeOfClass() -> std::optional<int>;
  void propagateBaseFields();
  void propagateAnonymousFields();
  void copyFieldInfos(const ClassLayout* ownerLayout, std::uint64_t ownerOffset,
                      std::uint32_t containingIndex);
  void finalize();
  [[nodiscard]] auto excessWidthContainer(int bitWidth) const -> const Type*;
  void buildVTableLayout();
};

auto Binder::buildRecordLayout(ClassSymbol* classSymbol)
    -> std::expected<bool, std::string> {
  return BuildRecordLayout{*this, classSymbol}();
}

auto Binder::BuildRecordLayout::operator()()
    -> std::expected<bool, std::string> {
  if (auto status = validate(); !status) return status;

  completeFieldTypes();

  largestEmptySubobjectSize = binder.largestEmptySubobjectSize(classSymbol);

  layout->setAbiEmpty(computeAbiEmpty());
  layoutVtable();
  assignIndirectPrimaryOwners();
  layoutBases();

  auto fieldsStatus = layoutFields();
  if (!fieldsStatus) return fieldsStatus;
  if (!fieldsStatus.value()) return false;

  auto nonVirtualSize = static_cast<std::uint64_t>(calculatedSize);
  if (emptyComponentEnd > nonVirtualSize) nonVirtualSize = emptyComponentEnd;

  layout->setNonVirtualSize(nonVirtualSize);
  layout->setNonVirtualAlignment(calculatedAlignment);

  layoutVirtualBases();

  propagateBaseFields();
  finalize();

  return true;
}

auto Binder::BuildRecordLayout::validate() -> std::expected<bool, std::string> {
  for (auto base : classSymbol->baseClasses()) {
    auto baseClassSymbol = symbol_cast<ClassSymbol>(base->symbol());
    if (!baseClassSymbol) {
      return std::unexpected(std::format("base class '{}' not found",
                                         to_diag_string(base->name())));
    }
    if (!baseClassSymbol->isComplete()) {
      binder.traits.require_complete_class(baseClassSymbol);
    }
    baseClassSymbol = baseClassSymbol->resolvedDefinition();
    if (!baseClassSymbol->isComplete()) {
      return std::unexpected(
          std::format("base class '{}' is incomplete",
                      to_diag_string(baseClassSymbol->name())));
    }
  }
  return true;
}

void Binder::BuildRecordLayout::completeFieldTypes() {
  for (auto field : views::members(classSymbol) | views::non_static_fields) {
    auto fieldElementType =
        binder.traits.remove_cv(binder.traits.remove_all_extents(
            binder.traits.remove_cv(field->type())));

    auto classType = type_cast<ClassType>(fieldElementType);
    if (!classType) continue;

    binder.traits.require_complete_class(classType->symbol());

    if (auto alignment =
            binder.control()->memoryLayout()->alignmentOf(field->type())) {
      field->setAlignment(alignment.value());
    }
  }
}

auto Binder::BuildRecordLayout::hasOnlyZeroSizeDataMembers(
    ClassSymbol* candidate) const -> bool {
  return std::ranges::all_of(
      views::members(candidate) | views::non_static_fields,
      [this](FieldSymbol* field) {
        return binder.traits.is_zero_size_subobject(field);
      });
}

auto Binder::BuildRecordLayout::computeAbiEmpty() const -> bool {
  if (views::any_function(classSymbol->members(),
                          [](FunctionSymbol* f) { return f->isVirtual(); }))
    return false;

  if (!hasOnlyZeroSizeDataMembers(classSymbol)) return false;

  for (auto base : classSymbol->baseClasses()) {
    if (base->isVirtual()) return false;
    auto baseClass = symbol_cast<ClassSymbol>(base->symbol());
    if (!baseClass) return false;
    auto baseLayout = baseClass->resolvedDefinition()->layout();
    if (!baseLayout || !baseLayout->isAbiEmpty()) return false;
  }
  return true;
}

void Binder::BuildRecordLayout::layoutVtable() {
  if (classSymbol->isUnion()) return;

  const auto hasVirtualFunction = views::any_function(
      classSymbol->members(), [](FunctionSymbol* f) { return f->isVirtual(); });
  const auto hasDynamicBase = std::ranges::any_of(
      classSymbol->baseClasses(), [](BaseClassSymbol* base) {
        auto baseClass = resolved_base_class(base);
        return baseClass && baseClass->layout() &&
               baseClass->layout()->hasVtable();
      });
  const auto hasVirtualBase = std::ranges::any_of(
      classSymbol->baseClasses(),
      [](BaseClassSymbol* base) { return base->isVirtual(); });
  if (!hasVirtualFunction && !hasDynamicBase && !hasVirtualBase) return;

  layout->setHasVtable(true);
  auto [primaryBase, primaryIsVirtual] = selectPrimaryBase();
  if (primaryBase) {
    layout->setPrimaryBase(primaryBase, primaryIsVirtual);
    if (!primaryIsVirtual) return;

    ClassLayout::MemberInfo primaryInfo;
    primaryInfo.index = currentIndex++;
    layout->setVirtualBaseInfo(primaryBase, primaryInfo);
    layout->setHasDirectVtable(true);
    layout->setVtableIndex(primaryInfo.index);
  } else {
    layout->setHasDirectVtable(true);
    layout->setVtableIndex(currentIndex++);
  }

  auto ptrSize = static_cast<int>(memoryLayout->sizeOfPointer());
  calculatedSize = ptrSize;
  calculatedAlignment = packAlignment(isPackedClass() ? 1 : ptrSize);
  emittedEnd = static_cast<std::uint64_t>(ptrSize);
  nextBitPos = static_cast<std::uint64_t>(calculatedSize) * 8;
}

auto Binder::BuildRecordLayout::isNearlyEmptyClass(ClassSymbol* candidate) const
    -> bool {
  if (!candidate) return false;
  auto candidateLayout = candidate->resolvedDefinition()->layout();
  if (!candidateLayout || !candidateLayout->hasVtable()) return false;
  return candidateLayout->nonVirtualSize() == memoryLayout->sizeOfPointer();
}

auto Binder::BuildRecordLayout::selectPrimaryBase() const
    -> std::pair<ClassSymbol*, bool> {
  for (auto base : classSymbol->baseClasses()) {
    if (base->isVirtual()) continue;
    auto baseClass = resolved_base_class(base);
    if (baseClass && baseClass->layout() && baseClass->layout()->hasVtable())
      return {baseClass, false};
  }

  std::vector<ClassSymbol*> candidates;
  for (auto virtualBase : virtualBasesInInheritanceGraphOrder(classSymbol)) {
    if (isNearlyEmptyClass(virtualBase)) candidates.push_back(virtualBase);
  }
  if (candidates.empty()) return {nullptr, false};

  auto indirectPrimaryBases = indirectPrimaryBasesOf(classSymbol);

  auto candidate = std::ranges::find_if(candidates, [&](ClassSymbol* base) {
    return !std::ranges::contains(indirectPrimaryBases, base);
  });
  if (candidate != candidates.end()) return {*candidate, true};
  if (!candidates.empty()) return {candidates.front(), true};
  return {nullptr, false};
}

auto Binder::BuildRecordLayout::baseNonVirtualSize(ClassSymbol* base)
    -> std::uint64_t {
  if (!base->layout()) return base->sizeInBytes();
  return binder.traits.non_virtual_size(base->type());
}

auto Binder::BuildRecordLayout::allocatedBaseSize(ClassSymbol* base)
    -> std::uint64_t {
  return std::max<std::uint64_t>(baseNonVirtualSize(base), 1);
}

auto Binder::BuildRecordLayout::allocatedFieldSize(FieldSymbol* field) const
    -> std::optional<std::uint64_t> {
  if (field->isNoUniqueAddress()) return std::nullopt;
  return memoryLayout->sizeOf(field->type());
}

auto Binder::fieldElementClass(FieldSymbol* field) -> ClassSymbol* {
  auto elementType = traits.remove_cv(traits.remove_all_extents(field->type()));
  auto classType = type_cast<ClassType>(elementType);
  if (!classType || !classType->symbol()) return nullptr;
  return classType->symbol()->resolvedDefinition();
}

auto Binder::fieldArrayExtent(FieldSymbol* field) -> ClassSubobjectExtent {
  ClassSubobjectExtent extent;
  if (!traits.is_array(field->type())) return extent;

  auto elementType = traits.remove_cv(traits.remove_all_extents(field->type()));
  auto memoryLayout = control()->memoryLayout();

  const auto elementSize = memoryLayout->sizeOf(elementType);
  const auto totalSize = memoryLayout->sizeOf(field->type());

  if (!elementSize.has_value() || !totalSize.has_value()) return extent;
  if (!elementSize.value()) return extent;

  extent.stride = elementSize.value();
  extent.count = totalSize.value() / elementSize.value();
  return extent;
}

auto Binder::EmptySubobjects::componentsOf(bool isCompleteObject) const
    -> std::span<const EmptySubobjectComponent> {
  if (isCompleteObject) return components;
  return std::span(components).first(baseSubobjectComponentCount);
}

auto Binder::largestEmptySubobjectSize(ClassSymbol* classSymbol)
    -> std::uint64_t {
  std::uint64_t largest = 0;

  for (auto base : classSymbol->baseClasses()) {
    auto baseClass = resolved_base_class(base);
    if (!baseClass || !baseClass->layout()) continue;
    largest =
        std::max(largest, emptySubobjects(baseClass).largestEmptySubobjectSize);
  }

  for (auto field : views::members(classSymbol) | views::non_static_fields) {
    auto fieldClass = fieldElementClass(field);
    if (!fieldClass || !fieldClass->layout()) continue;
    largest = std::max(largest,
                       emptySubobjects(fieldClass).largestEmptySubobjectSize);
  }

  return largest;
}

auto Binder::EmptySubobjects::lastOffset(bool isCompleteObject) const
    -> std::optional<std::uint64_t> {
  if (isCompleteObject) return lastInCompleteObject;
  return lastInBaseSubobject;
}

auto Binder::emptySubobjectComponent(ClassSymbol* classSymbol,
                                     bool isCompleteObject,
                                     std::uint64_t offset,
                                     ClassSubobjectExtent extent)
    -> std::optional<EmptySubobjectComponent> {
  if (!extent.count) return std::nullopt;

  const auto& subobjects = emptySubobjects(classSymbol);
  const auto last = subobjects.lastOffset(isCompleteObject);
  if (!last) return std::nullopt;

  EmptySubobjectComponent component;
  component.symbol = classSymbol->resolvedDefinition();
  component.subobjects = &subobjects;
  component.isCompleteObject = isCompleteObject;
  component.offset = offset;
  component.extent = extent;
  component.lastEmptySubobjectOffset =
      offset + (extent.count - 1) * extent.stride + *last;
  return component;
}

void Binder::forgetEmptySubobjects(ClassSymbol* classSymbol) {
  auto it = emptySubobjects_.find(classSymbol);
  if (it == emptySubobjects_.end()) return;
  it->second = EmptySubobjects{};
}

auto Binder::emptySubobjects(ClassSymbol* classSymbol)
    -> const EmptySubobjects& {
  classSymbol = classSymbol->resolvedDefinition();

  const auto layout = classSymbol->layout();

  if (auto it = emptySubobjects_.find(classSymbol);
      it != emptySubobjects_.end() && it->second.layout == layout) {
    return it->second;
  }

  EmptySubobjects entry;
  entry.layout = layout;

  if (layout) {
    entry.isEmptyClass = layout->isAbiEmpty();
    entry.largestEmptySubobjectSize =
        entry.isEmptyClass ? layout->size()
                           : largestEmptySubobjectSize(classSymbol);

    for (auto base : classSymbol->baseClasses()) {
      if (base->isVirtual()) continue;
      auto baseClass = resolved_base_class(base);
      if (!baseClass) continue;
      auto baseInfo = layout->getBaseInfo(baseClass);
      if (!baseInfo) continue;
      if (auto component = emptySubobjectComponent(
              baseClass, false, baseInfo->offset, ClassSubobjectExtent{}))
        entry.components.push_back(*component);
    }

    for (auto field : views::members(classSymbol) | views::non_static_fields) {
      auto fieldClass = fieldElementClass(field);
      if (!fieldClass || !fieldClass->layout()) continue;
      auto fieldInfo = layout->getFieldInfo(field);
      if (!fieldInfo) continue;
      if (auto component = emptySubobjectComponent(
              fieldClass, true, fieldInfo->offset, fieldArrayExtent(field)))
        entry.components.push_back(*component);
    }

    entry.baseSubobjectComponentCount = entry.components.size();

    for (auto virtualBase : layout->virtualBases()) {
      auto info = layout->getVirtualBaseInfo(virtualBase);
      if (!info) continue;
      if (auto component = emptySubobjectComponent(
              virtualBase, false, info->offset, ClassSubobjectExtent{}))
        entry.components.push_back(*component);
    }
  }

  if (entry.isEmptyClass) entry.lastInBaseSubobject = 0;
  for (const auto& component : entry.componentsOf(false)) {
    entry.lastInBaseSubobject = std::max(entry.lastInBaseSubobject.value_or(0),
                                         component.lastEmptySubobjectOffset);
  }

  entry.lastInCompleteObject = entry.lastInBaseSubobject;
  for (const auto& component : entry.componentsOf(true)) {
    entry.lastInCompleteObject =
        std::max(entry.lastInCompleteObject.value_or(0),
                 component.lastEmptySubobjectOffset);
  }

  entry.components.shrink_to_fit();

  auto& cached = emptySubobjects_[classSymbol];
  cached = std::move(entry);
  return cached;
}

auto Binder::BuildRecordLayout::elementDisplacement(
    const EmptySubobjectComponent& component, std::uint64_t displacement)
    -> std::optional<std::uint64_t> {
  if (displacement < component.offset) return std::nullopt;
  if (displacement > component.lastEmptySubobjectOffset) return std::nullopt;

  displacement -= component.offset;
  if (!component.extent.stride) return displacement;

  const auto index = displacement / component.extent.stride;
  if (index >= component.extent.count) return std::nullopt;
  return displacement - index * component.extent.stride;
}

auto Binder::BuildRecordLayout::allocatedEnd(
    const EmptySubobjectComponent& component, std::uint64_t address) const
    -> std::uint64_t {
  if (!component.allocatedSize)
    return std::numeric_limits<std::uint64_t>::max();
  return std::max(address + *component.allocatedSize,
                  largestEmptySubobjectSize);
}

auto Binder::BuildRecordLayout::hasEmptySubobjectAt(
    const EmptySubobjectComponent& placed, ClassSymbol* symbol,
    std::uint64_t address) -> bool {
  const auto displacement = elementDisplacement(placed, address);
  if (!displacement) return false;

  if (address >= allocatedEnd(placed, placed.offset)) return false;

  placedWalk.clear();
  placedWalk.emplace_back(&placed, *displacement);

  while (!placedWalk.empty()) {
    const auto [component, inner] = placedWalk.back();
    placedWalk.pop_back();

    const auto subobjects = component->subobjects;
    if (subobjects->isEmptyClass && component->symbol == symbol && !inner)
      return true;

    for (const auto& part :
         subobjects->componentsOf(component->isCompleteObject)) {
      if (auto partDisplacement = elementDisplacement(part, inner))
        placedWalk.emplace_back(&part, *partDisplacement);
    }
  }

  return false;
}

auto Binder::BuildRecordLayout::placedAt(ClassSymbol* symbol,
                                         std::uint64_t address) -> bool {
  const auto first = placedComponents.lower_bound(
      address - std::min(address, maxPlacedComponentSpan));
  const auto last = placedComponents.upper_bound(address);

  return std::any_of(first, last, [&](const auto& placed) {
    return hasEmptySubobjectAt(placed.second, symbol, address);
  });
}

auto Binder::BuildRecordLayout::conflictsAt(
    const EmptySubobjectComponent& candidate, std::uint64_t offset) -> bool {
  if (placedComponents.empty()) return false;

  const auto end = allocatedEnd(candidate, offset + candidate.offset);

  candidateWalk.clear();
  candidateWalk.emplace_back(&candidate, offset);

  while (!candidateWalk.empty()) {
    const auto [component, enclosingAddress] = candidateWalk.back();
    candidateWalk.pop_back();

    const auto subobjects = component->subobjects;
    const auto parts = subobjects->componentsOf(component->isCompleteObject);

    for (std::uint64_t index = 0; index != component->extent.count; ++index) {
      const auto address = enclosingAddress + component->offset +
                           index * component->extent.stride;
      if (address > maxPlacedSubobjectOffset) break;
      if (address >= end) break;
      if (subobjects->isEmptyClass && placedAt(component->symbol, address))
        return true;
      for (const auto& part : parts) candidateWalk.emplace_back(&part, address);
    }
  }

  return false;
}

auto Binder::BuildRecordLayout::conflictsAt(
    const std::vector<EmptySubobjectComponent>& candidates,
    std::uint64_t offset) -> bool {
  return std::ranges::any_of(candidates, [&](const auto& candidate) {
    return conflictsAt(candidate, offset);
  });
}

auto Binder::BuildRecordLayout::classSubobjectOffset(
    const std::vector<EmptySubobjectComponent>& candidates, bool tryZero,
    std::uint64_t alignment) -> std::uint64_t {
  if (tryZero && !conflictsAt(candidates, 0)) return 0;

  auto offset = align_to(calculatedSize, alignment);
  while (conflictsAt(candidates, offset)) offset += alignment;
  return offset;
}

void Binder::BuildRecordLayout::appendCandidate(
    std::vector<EmptySubobjectComponent>& candidates, ClassSymbol* symbol,
    bool isCompleteObject, std::uint64_t offset,
    std::optional<std::uint64_t> allocatedSize, ClassSubobjectExtent extent) {
  auto component =
      binder.emptySubobjectComponent(symbol, isCompleteObject, offset, extent);
  if (!component) return;
  component->allocatedSize = allocatedSize;
  candidates.push_back(*component);
}

void Binder::BuildRecordLayout::recordClassSubobject(
    ClassSymbol* symbol, bool isCompleteObject, std::uint64_t offset,
    std::optional<std::uint64_t> allocatedSize, ClassSubobjectExtent extent) {
  auto component =
      binder.emptySubobjectComponent(symbol, isCompleteObject, offset, extent);
  if (!component) return;
  component->allocatedSize = allocatedSize;

  maxPlacedSubobjectOffset =
      std::max(maxPlacedSubobjectOffset, component->lastEmptySubobjectOffset);
  maxPlacedComponentSpan = std::max(
      maxPlacedComponentSpan, component->lastEmptySubobjectOffset - offset);
  placedComponents.emplace(offset, *component);
}

void Binder::BuildRecordLayout::growSizeof(std::uint64_t offset,
                                           std::uint64_t sizeInBytes) {
  runningSizeof = std::max(runningSizeof, offset + sizeInBytes);
}

void Binder::BuildRecordLayout::recordEmptyComponent(
    std::uint64_t offset, std::uint64_t sizeInBytes) {
  growSizeof(offset, sizeInBytes);
  emptyComponentEnd = std::max(emptyComponentEnd, offset + sizeInBytes);
}

auto Binder::BuildRecordLayout::allocateBaseSubobject(ClassSymbol* base,
                                                      bool isVirtual)
    -> ClassLayout::MemberInfo {
  auto baseLayout = base->layout();

  auto baseAlignment = static_cast<int>(base->alignment());
  if (baseLayout && !baseLayout->virtualBases().empty()) {
    baseAlignment = static_cast<int>(baseLayout->nonVirtualAlignment());
  }
  baseAlignment = packAlignment(baseAlignment);

  const auto baseSizeInBytes = static_cast<int>(baseNonVirtualSize(base));
  const bool isEmpty = baseLayout && baseLayout->isAbiEmpty();

  const auto ownedPrimaries = indirectPrimariesAllocatedWith({base, isVirtual});

  std::vector<EmptySubobjectComponent> candidates;
  appendCandidate(candidates, base, false, 0, allocatedBaseSize(base));
  for (const auto& [primary, offset] : ownedPrimaries)
    appendCandidate(candidates, primary, false, offset,
                    allocatedBaseSize(primary));

  const auto baseOffset =
      classSubobjectOffset(candidates, isEmpty, std::max(baseAlignment, 1));

  if (!isEmpty) padTo(baseOffset);

  ClassLayout::MemberInfo baseInfo;
  baseInfo.offset = baseOffset;
  baseInfo.index = currentIndex++;
  if (isVirtual)
    layout->setVirtualBaseInfo(base, baseInfo);
  else
    layout->setBaseInfo(base, baseInfo);

  if (isEmpty) {
    const auto emptySize = memoryLayout->sizeOf(base->type()).value_or(1);
    if (isVirtual) {
      growSizeof(baseOffset, emptySize);
    } else {
      recordEmptyComponent(baseOffset, emptySize);
    }
  } else {
    calculatedSize = std::max(calculatedSize,
                              static_cast<int>(baseOffset) + baseSizeInBytes);
    emittedEnd = std::max(emittedEnd, baseOffset + baseSizeInBytes);
  }

  recordClassSubobject(base, false, baseOffset, allocatedBaseSize(base));
  for (const auto& [primary, offset] : ownedPrimaries)
    recordIndirectPrimaryPlacement(primary,
                                   {baseOffset + offset, baseInfo.index});
  calculatedAlignment = std::max(calculatedAlignment, baseAlignment);

  return baseInfo;
}

void Binder::BuildRecordLayout::layoutBases() {
  if (classSymbol->isUnion()) return;

  ClassSymbol* primaryBase = nullptr;
  if (!layout->primaryBaseIsVirtual()) primaryBase = layout->primaryBase();

  std::vector<ClassSymbol*> orderedBases;
  for (auto base : classSymbol->baseClasses()) {
    if (base->isVirtual()) continue;
    auto baseClassSymbol = resolved_base_class(base);
    if (!baseClassSymbol) continue;
    if (baseClassSymbol == primaryBase) {
      orderedBases.insert(orderedBases.begin(), baseClassSymbol);
    } else {
      orderedBases.push_back(baseClassSymbol);
    }
  }

  for (auto baseClassSymbol : orderedBases) {
    const auto baseInfo = allocateBaseSubobject(baseClassSymbol, false);

    if (baseClassSymbol == primaryBase) layout->setVtableIndex(baseInfo.index);
  }

  nextBitPos = static_cast<std::uint64_t>(calculatedSize) * 8;
}

void Binder::BuildRecordLayout::layoutVirtualBases() {
  if (classSymbol->isUnion()) return;

  const auto virtualBases = virtualBasesInInheritanceGraphOrder(classSymbol);

  for (auto virtualBase : virtualBases) {
    if (indirectPrimaryPlacement(virtualBase)) continue;
    if (isIndirectPrimary(virtualBase)) continue;
    std::ignore = allocateBaseSubobject(virtualBase, true);
  }

  for (auto virtualBase : virtualBases) {
    if (auto placement = indirectPrimaryPlacement(virtualBase))
      layout->setVirtualBaseInfo(virtualBase, *placement);
    else if (!layout->getVirtualBaseInfo(virtualBase))
      std::ignore = allocateBaseSubobject(virtualBase, true);
    layout->addVirtualBase(virtualBase);
  }

  nextBitPos = static_cast<std::uint64_t>(calculatedSize) * 8;
}

void Binder::BuildRecordLayout::recordIndirectPrimaryPlacement(
    ClassSymbol* primary, ClassLayout::MemberInfo info) {
  if (indirectPrimaryPlacement(primary)) return;
  indirectPrimaryPlacements.emplace_back(primary, info);
  recordClassSubobject(primary, false, info.offset, allocatedBaseSize(primary));
}

auto Binder::BuildRecordLayout::indirectPrimaryPlacement(
    ClassSymbol* primary) const -> std::optional<ClassLayout::MemberInfo> {
  for (const auto& [base, info] : indirectPrimaryPlacements) {
    if (base == primary) return info;
  }
  return std::nullopt;
}

auto Binder::BuildRecordLayout::isIndirectPrimary(ClassSymbol* base) const
    -> bool {
  return std::ranges::contains(indirectPrimaryOwners, base,
                               [](const auto& entry) { return entry.first; });
}

void Binder::BuildRecordLayout::assignIndirectPrimaryOwner(
    ClassSymbol* cls, AllocatedBase owner) {
  auto classLayout = cls->layout();
  if (!classLayout || !classLayout->primaryBaseIsVirtual()) return;
  auto primary = classLayout->primaryBase();
  if (isIndirectPrimary(primary)) return;
  indirectPrimaryOwners.emplace_back(primary, owner);
}

void Binder::BuildRecordLayout::assignIndirectPrimaryOwners() {
  struct InheritanceFrame {
    ClassSymbol* classSymbol;
    AllocatedBase owner;
    std::size_t nextBase = 0;
  };

  const AllocatedBase self{classSymbol, false};
  if (layout->primaryBaseIsVirtual())
    indirectPrimaryOwners.emplace_back(layout->primaryBase(), self);

  std::vector<ClassSymbol*> virtualBases;
  std::vector<InheritanceFrame> frames{{classSymbol, self}};
  while (!frames.empty()) {
    auto& frame = frames.back();
    auto& bases = frame.classSymbol->baseClasses();
    if (frame.nextBase == bases.size()) {
      frames.pop_back();
      continue;
    }
    const auto isDirect = frames.size() == 1;
    auto owner = frame.owner;
    auto base = bases[frame.nextBase++];
    auto baseClass = resolved_base_class(base);
    if (!baseClass) continue;
    if (base->isVirtual()) {
      if (std::ranges::contains(virtualBases, baseClass)) continue;
      virtualBases.push_back(baseClass);
      owner = {baseClass, true};
    } else if (isDirect) {
      owner = {baseClass, false};
    }
    if (is_laid_out_without_virtual_base_subobjects(baseClass)) continue;
    assignIndirectPrimaryOwner(baseClass, owner);
    frames.push_back({baseClass, owner});
  }

  if (!layout->primaryBaseIsVirtual()) return;
  auto primary = layout->primaryBase();
  auto info = layout->getVirtualBaseInfo(primary);
  if (!info) return;
  recordIndirectPrimaryPlacement(primary, *info);
  IndirectPrimaryOffsets chain;
  appendPrimaryChain(chain, primary, {primary, true}, info->offset);
  for (const auto& [chained, offset] : chain)
    recordIndirectPrimaryPlacement(chained, {offset, info->index});
}

auto Binder::BuildRecordLayout::ownsIndirectPrimary(AllocatedBase owner,
                                                    ClassSymbol* primary) const
    -> bool {
  return std::ranges::contains(indirectPrimaryOwners,
                               std::pair{primary, owner});
}

void Binder::BuildRecordLayout::appendPrimaryChain(
    IndirectPrimaryOffsets& primaries, ClassSymbol* cls, AllocatedBase owner,
    std::uint64_t offset) const {
  while (cls) {
    auto classLayout = cls->layout();
    if (!classLayout || !classLayout->primaryBase()) return;
    auto primary = classLayout->primaryBase();
    auto info =
        classLayout->getBaseInfo(primary, classLayout->primaryBaseIsVirtual());
    if (!info) return;
    const auto primaryOffset = offset + info->offset;
    if (classLayout->primaryBaseIsVirtual()) {
      if (!ownsIndirectPrimary(owner, primary)) return;
      if (!std::ranges::contains(primaries, primary,
                                 [](const auto& entry) { return entry.first; }))
        primaries.emplace_back(primary, primaryOffset);
      owner = {primary, true};
    }
    cls = primary;
    offset = primaryOffset;
  }
}

auto Binder::BuildRecordLayout::indirectPrimariesAllocatedWith(
    AllocatedBase root) const -> IndirectPrimaryOffsets {
  struct PlacementWork {
    ClassSymbol* classSymbol;
    std::uint64_t offset;
  };

  IndirectPrimaryOffsets primaries;
  std::vector<PlacementWork> pending{{root.symbol, 0}};
  while (!pending.empty()) {
    auto [cls, offset] = pending.back();
    pending.pop_back();
    auto classLayout = cls->layout();
    if (!classLayout) continue;
    if (is_laid_out_without_virtual_base_subobjects(cls)) continue;
    appendPrimaryChain(primaries, cls, root, offset);
    for (auto base : cls->baseClasses() | std::views::reverse) {
      if (base->isVirtual()) continue;
      auto baseClass = resolved_base_class(base);
      if (!baseClass) continue;
      if (auto info = classLayout->getBaseInfo(baseClass))
        pending.push_back({baseClass, offset + info->offset});
    }
  }
  return primaries;
}

void Binder::BuildRecordLayout::closeBitfieldRun() {
  if (!inBitfieldRun) return;

  calculatedSize = (nextBitPos + 7) / 8;

  auto allocUnitSizeBytes =
      static_cast<std::uint32_t>(calculatedSize - runStartByte);

  for (auto f : runFields) {
    if (auto info = layout->getFieldInfo(f)) {
      auto updated = *info;
      updated.allocUnitSizeBytes = allocUnitSizeBytes;
      layout->setFieldInfo(f, updated);
    }
  }

  runFields.clear();
  inBitfieldRun = false;
  emittedEnd = std::max(emittedEnd, static_cast<std::uint64_t>(calculatedSize));
  currentIndex++;
}

auto Binder::BuildRecordLayout::layoutBitfield(FieldSymbol* field)
    -> std::expected<bool, std::string> {
  const bool isUnion = classSymbol->isUnion();

  int bitWidth = 0;
  if (auto& bfw = field->bitFieldWidth()) {
    if (auto iv = std::get_if<ConstInt>(&*bfw)) {
      bitWidth = static_cast<int>(iv->toIntMax());
    }
  }

  if (bitWidth == 0) {
    layoutZeroWidthBitfield(field);
    return true;
  }

  auto fieldAlign = field->effectiveAlignment();
  auto fieldSizeBytes =
      static_cast<int>(memoryLayout->sizeOf(field->type()).value_or(0));
  auto fieldSizeBits = fieldSizeBytes * 8;

  const bool hasExcessWidth = fieldSizeBits > 0 && bitWidth > fieldSizeBits;
  auto valueBits = bitWidth;
  if (hasExcessWidth) {
    fieldAlign = static_cast<int>(
        memoryLayout->alignmentOf(excessWidthContainer(bitWidth)).value_or(1));
    valueBits = fieldSizeBits;
  }

  auto aggregateAlign = fieldAlign;
  if (!field->name() && !hasExcessWidth &&
      !memoryLayout->unnamedBitFieldAlignsAggregate())
    aggregateAlign = 1;

  if (isUnion) {
    field->setLocalOffset(0);
    field->setBitFieldOffset(0);

    ClassLayout::MemberInfo fieldInfo;
    fieldInfo.offset = 0;
    fieldInfo.index = 0;
    fieldInfo.bitOffset = 0;
    fieldInfo.bitWidth = valueBits;
    fieldInfo.allocUnitSizeBytes = (bitWidth + 7) / 8;
    layout->setFieldInfo(field, fieldInfo);

    auto fieldSizeForUnion = (bitWidth + 7) / 8;
    calculatedSize = std::max(calculatedSize, fieldSizeForUnion);
    calculatedAlignment = std::max(calculatedAlignment, aggregateAlign);
    return true;
  }

  if (hasExcessWidth || field->explicitAlignment()) {
    closeBitfieldRun();
    nextBitPos = align_to(nextBitPos, fieldAlign * 8);
    calculatedSize = nextBitPos / 8;
  } else if (fieldSizeBits > 0 && keepsBitFieldInAllocationUnit(field)) {
    auto startUnit = nextBitPos / fieldSizeBits;
    auto endUnit = (nextBitPos + bitWidth - 1) / fieldSizeBits;
    if (startUnit != endUnit) {
      if (inBitfieldRun) {
        closeBitfieldRun();
      }
      nextBitPos = align_to(nextBitPos, fieldSizeBits);
      calculatedSize = nextBitPos / 8;
    }
  }

  if (!inBitfieldRun) {
    runStartByte = calculatedSize;
    nextBitPos = static_cast<std::uint64_t>(runStartByte) * 8;
    padTo(static_cast<std::uint64_t>(runStartByte));
    runIndex = currentIndex;
    inBitfieldRun = true;
    runFields.clear();
  }

  auto bitOffsetInRun =
      nextBitPos - static_cast<std::uint64_t>(runStartByte) * 8;

  field->setLocalOffset(runStartByte);
  field->setBitFieldOffset(bitOffsetInRun);

  ClassLayout::MemberInfo fieldInfo;
  fieldInfo.offset = runStartByte;
  fieldInfo.index = runIndex;
  fieldInfo.bitOffset = bitOffsetInRun;
  fieldInfo.bitWidth = valueBits;
  layout->setFieldInfo(field, fieldInfo);

  runFields.push_back(field);
  nextBitPos += bitWidth;
  calculatedAlignment = std::max(calculatedAlignment, aggregateAlign);

  return true;
}

auto Binder::BuildRecordLayout::excessWidthContainer(int bitWidth) const
    -> const Type* {
  auto control = binder.control();
  const Type* candidates[] = {
      control->getSignedCharType(),  control->getShortIntType(),
      control->getIntType(),         control->getLongIntType(),
      control->getLongLongIntType(), control->getInt128Type()};
  const Type* container = nullptr;
  std::size_t containerSize = 0;
  for (auto candidate : candidates) {
    auto size = memoryLayout->sizeOf(candidate);
    if (!size || *size * 8 > static_cast<std::size_t>(bitWidth)) continue;
    if (*size <= containerSize) continue;
    container = candidate;
    containerSize = *size;
  }
  return container;
}

void Binder::BuildRecordLayout::layoutZeroWidthBitfield(FieldSymbol* field) {
  if (inBitfieldRun) closeBitfieldRun();

  if (memoryLayout->unnamedBitFieldAlignsAggregate())
    calculatedAlignment = std::max(calculatedAlignment, field->alignment());

  if (classSymbol->isUnion()) return;
  if (!memoryLayout->sizeOf(field->type()).value_or(0)) return;

  nextBitPos = align_to(nextBitPos, field->alignment() * 8);
  calculatedSize = (nextBitPos + 7) / 8;
}

auto Binder::BuildRecordLayout::layoutRegularField(FieldSymbol* field)
    -> std::expected<bool, std::string> {
  const bool isUnion = classSymbol->isUnion();

  closeBitfieldRun();

  const bool isEmptyDataMember = binder.traits.is_zero_size_subobject(field);

  std::optional<std::size_t> size;
  if (binder.traits.is_unbounded_array(field->type())) {
    size = 0;
  } else if (isEmptyDataMember) {
    size = 0;
  } else {
    size = memoryLayout->sizeOf(field->type());
  }

  if (!size.has_value()) {
    return std::unexpected(
        std::format("size of incomplete type '{}'",
                    to_diag_string(field->type(), field->name())));
  }

  const auto fieldOffset = regularFieldOffset(field, isEmptyDataMember);
  field->setLocalOffset(static_cast<int>(fieldOffset));

  if (!isEmptyDataMember) padTo(fieldOffset);

  ClassLayout::MemberInfo fieldInfo;
  fieldInfo.offset = fieldOffset;
  fieldInfo.index = isUnion ? 0 : currentIndex++;
  layout->setFieldInfo(field, fieldInfo);

  if (!isEmptyDataMember) {
    auto allocatedExtent = static_cast<std::uint64_t>(size.value());

    if (field->isNoUniqueAddress() &&
        unqualified_cast<ClassType>(field->type())) {
      allocatedExtent = std::max(binder.traits.non_virtual_size(field->type()),
                                 binder.traits.data_size(field->type()));
    }

    calculatedSize = std::max(calculatedSize,
                              static_cast<int>(fieldOffset + allocatedExtent));
    if (!isUnion)
      emittedEnd = std::max(emittedEnd, fieldOffset + allocatedExtent);
  }

  if (field->isNoUniqueAddress()) {
    const auto memberSize = memoryLayout->sizeOf(field->type()).value_or(0);
    if (isEmptyDataMember) {
      recordEmptyComponent(fieldOffset, memberSize);
    } else {
      growSizeof(fieldOffset, memberSize);
    }
  }

  if (auto elementClass = binder.fieldElementClass(field)) {
    recordClassSubobject(elementClass, true, fieldOffset,
                         allocatedFieldSize(field),
                         binder.fieldArrayExtent(field));
  }

  nextBitPos = static_cast<std::uint64_t>(calculatedSize) * 8;

  calculatedAlignment =
      std::max(calculatedAlignment, field->effectiveAlignment());
  return true;
}

auto Binder::BuildRecordLayout::regularFieldOffset(FieldSymbol* field,
                                                   bool isEmptyDataMember)
    -> std::uint64_t {
  if (classSymbol->isUnion()) return 0;
  auto fieldAlign = field->effectiveAlignment();
  if (auto elementClass = binder.fieldElementClass(field)) {
    std::vector<EmptySubobjectComponent> candidates;
    appendCandidate(candidates, elementClass, true, 0,
                    allocatedFieldSize(field), binder.fieldArrayExtent(field));
    return classSubobjectOffset(candidates, isEmptyDataMember,
                                std::max(fieldAlign, 1));
  }
  return static_cast<std::uint64_t>(align_to(calculatedSize, fieldAlign));
}

auto Binder::BuildRecordLayout::isPackedClass() const -> bool {
  return findAttribute(classSymbol->attributes(), AttributeKind::kPacked) !=
         nullptr;
}

auto Binder::BuildRecordLayout::packAlignment(int alignment) const -> int {
  if (packValue <= 0) return alignment;
  return std::min(alignment, packValue);
}

auto Binder::BuildRecordLayout::keepsBitFieldInAllocationUnit(
    FieldSymbol* field) const -> bool {
  if (packValue > 0) return false;
  return !field->isPacked();
}

auto Binder::BuildRecordLayout::alignedAttributeOfClass()
    -> std::optional<int> {
  auto specifier = ast_cast<ClassSpecifierAST>(classSymbol->declaration());
  if (!specifier) return std::nullopt;
  auto head = binder.alignedAttribute(
      knownAttributes(binder.unit_, specifier->attributeList));
  auto trailing = binder.alignedAttribute(
      knownAttributes(binder.unit_, specifier->trailingAttributeList));
  if (!head) return trailing;
  if (!trailing) return head;
  return std::max(*head, *trailing);
}

auto Binder::BuildRecordLayout::layoutFields()
    -> std::expected<bool, std::string> {
  FieldSymbol* lastField = nullptr;

  for (auto field : views::members(classSymbol) | views::non_static_fields) {
    if (lastField && binder.traits.is_unbounded_array(lastField->type())) {
      return std::unexpected(
          std::format("size of incomplete type '{}'",
                      to_diag_string(lastField->type(), lastField->name())));
    }

    if (!field->alignment()) {
      if (isDependent(binder.unit_, field->type())) return false;
      if (binder.traits.is_variable_length_array(field->type())) return false;
      if (!binder.traits.is_complete(
              binder.traits.remove_all_extents(field->type())))
        return false;
      return std::unexpected(
          std::format("alignment of incomplete type '{}'",
                      to_diag_string(field->type(), field->name())));
    }

    if (field->isBitField()) {
      if (auto status = layoutBitfield(field); !status) return status;
    } else {
      if (auto status = layoutRegularField(field); !status) return status;
    }

    lastField = field;
  }

  closeBitfieldRun();
  return true;
}

void Binder::BuildRecordLayout::propagateBaseFields() {
  for (auto base : classSymbol->baseClasses()) {
    auto baseClassSymbol = resolved_base_class(base);
    if (!baseClassSymbol) continue;

    auto baseLayout = baseClassSymbol->layout();
    if (!baseLayout) continue;

    auto baseInfo = layout->getBaseInfo(baseClassSymbol, base->isVirtual());
    if (!baseInfo) continue;

    copyFieldInfos(baseLayout, baseInfo->offset, baseInfo->index);
  }

  auto virtualBases = virtual_base_initialization_order(classSymbol);
  for (auto base : virtualBases | std::views::reverse) {
    auto info = layout->getVirtualBaseInfo(base);
    if (!info || !base->layout()) continue;
    copyFieldInfos(base->layout(), info->offset, info->index);
  }

  propagateAnonymousFields();
}

void Binder::BuildRecordLayout::propagateAnonymousFields() {
  for (auto field : views::members(classSymbol) | views::non_static_fields) {
    auto anonymous = anonymous_member_class(field);
    if (!anonymous) continue;
    auto anonymousLayout = anonymous->layout();
    auto fieldInfo = layout->getFieldInfo(field);
    if (!anonymousLayout || !fieldInfo) continue;
    copyFieldInfos(anonymousLayout, fieldInfo->offset, fieldInfo->index);
  }
}

void Binder::BuildRecordLayout::copyFieldInfos(const ClassLayout* ownerLayout,
                                               std::uint64_t ownerOffset,
                                               std::uint32_t containingIndex) {
  for (auto [field, info] : ownerLayout->sortedFieldInfos()) {
    info.offset += ownerOffset;
    info.index = containingIndex;
    layout->setFieldInfo(field, info);
  }
}

void Binder::BuildRecordLayout::padTo(std::uint64_t offset) {
  if (offset <= emittedEnd) return;
  layout->addPadding(currentIndex++, emittedEnd, offset - emittedEnd);
  emittedEnd = offset;
}

void Binder::BuildRecordLayout::finalize() {
  if (auto requested = classSymbol->explicitAlignment()) {
    if (requested < calculatedAlignment) {
      binder.error(classSymbol->location(),
                   std::format("requested alignment is less than minimum "
                               "alignment of {} for type '{}'",
                               calculatedAlignment,
                               to_diag_string(classSymbol->type())));
    } else {
      calculatedAlignment = requested;
    }
  }

  if (auto requested = alignedAttributeOfClass())
    calculatedAlignment = std::max(calculatedAlignment, *requested);

  const auto dataSize = static_cast<std::uint64_t>(calculatedSize);

  calculatedSize = std::max(calculatedSize, static_cast<int>(runningSizeof));

  if (calculatedSize == 0 && layout->isAbiEmpty() && !binder.isC())
    calculatedSize = 1;

  calculatedSize = align_to(calculatedSize, calculatedAlignment);

  padTo(static_cast<std::uint64_t>(calculatedSize));

  classSymbol->setAlignment(calculatedAlignment);
  classSymbol->setSizeInBytes(calculatedSize);

  layout->setSize(calculatedSize);
  layout->setAlignment(calculatedAlignment);
  layout->setDataSize(dataSize);

  binder.forgetEmptySubobjects(classSymbol->resolvedDefinition());
  classSymbol->setLayout(std::move(layout));

  buildVTableLayout();
}

void Binder::BuildRecordLayout::buildVTableLayout() {
  auto classLayout = classSymbol->layout();
  if (!classLayout || !classLayout->hasVtable()) return;
  binder.buildVTableLayout(classSymbol);
}
}  // namespace cxx
