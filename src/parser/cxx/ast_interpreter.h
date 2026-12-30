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
#include <cxx/const_value.h>
#include <cxx/source_location.h>
#include <cxx/token_fwd.h>
#include <cxx/type_traits.h>

#include <cstdint>
#include <deque>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace cxx {
class TranslationUnit;
class Control;
struct FloatingPointFormat;

class ASTInterpreter {
 public:
  enum class ConstructedObject { kMostDerivedObject, kBaseClassSubobject };

  explicit ASTInterpreter(TranslationUnit* unit, ScopeSymbol* scope = nullptr);
  ~ASTInterpreter();

  [[nodiscard]] auto translationUnit() const -> TranslationUnit* {
    return unit_;
  }

  [[nodiscard]] auto subobjectSlot(const std::shared_ptr<ConstObject>& object,
                                   const Symbol* symbol) -> ConstValue*;

  [[nodiscard]] auto control() const -> Control*;

  [[nodiscard]] auto evaluationPoint() const -> SourceLocation {
    return evaluationPoint_;
  }

  [[nodiscard]] auto constevalBlock() const -> ConstevalBlockDeclarationAST* {
    return constevalBlock_;
  }

  void setConstevalBlock(ConstevalBlockDeclarationAST* block) {
    constevalBlock_ = block;
  }

  void setDefaultInitializerContext(DefaultInitializerContext context) {
    defaultInitializerContext_ = context;
    if (context.scope) evaluationScope_ = context.scope;
    if (context.location) evaluationPoint_ = context.location;
  }

  [[nodiscard]] auto evaluate(ExpressionAST* ast) -> std::optional<ConstValue>;
  [[nodiscard]] auto evaluateForFolding(ExpressionAST* ast)
      -> std::optional<ConstValue>;
  [[nodiscard]] auto evaluateWithParameters(
      FunctionSymbol* function, std::span<ExpressionAST* const> arguments,
      ExpressionAST* expression) -> std::optional<ConstValue>;

  [[nodiscard]] auto initializationValue(
      const Type* type, FunctionSymbol* constructor, ExpressionAST* initializer,
      std::shared_ptr<ConstAddress> destination = {})
      -> std::optional<ConstValue>;

  [[nodiscard]] auto initializationValue(Symbol* variable,
                                         FunctionSymbol* constructor,
                                         ExpressionAST* initializer)
      -> std::optional<ConstValue>;

  [[nodiscard]] auto evaluateInitializer(
      const Type* type, ExpressionAST* initializer,
      std::shared_ptr<ConstAddress> destination = {})
      -> std::optional<ConstValue>;

  [[nodiscard]] auto initialValue(
      const Type* type, ExpressionAST* initializer,
      std::shared_ptr<ConstAddress> destination = {})
      -> std::optional<ConstValue>;

  [[nodiscard]] auto variableAddress(Symbol* variable)
      -> std::optional<ConstValue>;
  [[nodiscard]] auto sourceLocationAddress(const Type* pointerType,
                                           SourceLocation location,
                                           FunctionSymbol* function)
      -> std::optional<ConstValue>;
  [[nodiscard]] auto hasActiveReference(const Symbol* symbol) const -> bool;

  [[nodiscard]] auto evaluateAddress(ExpressionAST* ast)
      -> std::optional<ConstValue>;

  [[nodiscard]] auto evaluateStaticDataMember(FieldSymbol* field)
      -> std::optional<ConstValue>;

  [[nodiscard]] auto toBool(const ConstValue& value) -> std::optional<bool>;

  [[nodiscard]] auto toInt(const ConstValue& value)
      -> std::optional<std::intmax_t>;

  [[nodiscard]] auto memberObjectPointerOffset(const ConstValue& value) const
      -> std::optional<std::intmax_t>;

  [[nodiscard]] auto toUInt(const ConstValue& value)
      -> std::optional<std::uintmax_t>;

  [[nodiscard]] auto toIntegralType(const ConstValue& value, const Type* type)
      -> std::optional<ConstValue>;

  [[nodiscard]] auto toArithmeticType(const ConstValue& value, const Type* type)
      -> std::optional<ConstValue>;

  [[nodiscard]] auto toFloat(const ConstValue& value) -> std::optional<float>;

  [[nodiscard]] auto toDouble(const ConstValue& value) -> std::optional<double>;

  [[nodiscard]] auto toLongDouble(const ConstValue& value)
      -> std::optional<long double>;

  [[nodiscard]] auto longDoubleFormat() -> FloatingPointFormat;

  [[nodiscard]] auto evaluateCall(
      FunctionSymbol* func, std::vector<ConstValue> args,
      std::shared_ptr<ConstObject> thisObject = {},
      std::shared_ptr<ConstAddress> thisAddress = {})
      -> std::optional<ConstValue>;

  [[nodiscard]] auto evaluateConstructor(
      FunctionSymbol* ctor, const Type* classType, std::vector<ConstValue> args,
      std::shared_ptr<ConstObject> object = {},
      std::shared_ptr<ConstAddress> destination = {},
      ConstructedObject constructed = ConstructedObject::kMostDerivedObject)
      -> std::optional<ConstValue>;

  [[nodiscard]] auto evaluateConstructorFromExprs(
      FunctionSymbol* constructor, const Type* type,
      const std::vector<ExpressionAST*>& arguments,
      std::shared_ptr<ConstAddress> destination = {},
      ConstructedObject constructed = ConstructedObject::kMostDerivedObject,
      std::shared_ptr<ConstObject> object = {}) -> std::optional<ConstValue>;

  [[nodiscard]] auto defaultConstruct(
      const Type* type, std::shared_ptr<ConstAddress> destination = {},
      FunctionSymbol* constructor = nullptr,
      ConstructedObject constructed = ConstructedObject::kMostDerivedObject)
      -> std::optional<ConstValue>;

  [[nodiscard]] auto zeroInitialize(
      const Type* type,
      ConstructedObject constructed = ConstructedObject::kMostDerivedObject)
      -> std::optional<ConstValue>;

  [[nodiscard]] static auto builtinIsConstantOnly(BuiltinFunctionKind kind)
      -> bool;

  [[nodiscard]] static auto builtinEvaluatesItsOwnArguments(
      BuiltinFunctionKind kind) -> bool;

  [[nodiscard]] auto evaluateBuiltinCall(BuiltinFunctionKind kind,
                                         std::vector<ConstValue> args,
                                         CallExpressionAST* ast)
      -> std::optional<ConstValue>;

  static constexpr int kMaxDepth = 512;

  static constexpr std::uint64_t kMaxFullExpressions = 1'048'576;

  [[nodiscard]] auto tick() -> bool {
    if (aborted_) return false;
    if (++fullExpressions_ > kMaxFullExpressions) {
      aborted_ = true;
      return false;
    }
    return true;
  }

  [[nodiscard]] auto aborted() const -> bool { return aborted_; }
  void abortEvaluation() { aborted_ = true; }
  void throwException(std::shared_ptr<ConstStorage> object, const Type* type);

 private:
  using ExpressionResult = std::optional<ConstValue>;

  [[nodiscard]] auto sameObjectOperand(ExpressionAST* ast) -> ExpressionAST*;
  [[nodiscard]] auto toOffset(const ConstValue& value) const
      -> std::optional<std::intmax_t>;

  [[nodiscard]] auto stringLiteralArray(const BoundedArrayType* type,
                                        const StringLiteral* literal)
      -> ConstValue;

  enum class ControlFlow { kNormal, kBreak, kContinue, kReturn };

  struct UnitResult {};
  struct DeclarationResult {};
  struct StatementResult {
    ControlFlow flow = ControlFlow::kNormal;
  };
  struct TemplateParameterResult {};
  struct SpecifierResult {};
  struct PtrOperatorResult {};
  struct CoreDeclaratorResult {};
  struct DeclaratorChunkResult {};
  struct UnqualifiedIdResult {};
  struct NestedNameSpecifierResult {};
  struct FunctionBodyResult {};
  struct TemplateArgumentResult {};
  struct ExceptionSpecifierResult {};
  struct RequirementResult {};
  struct NewInitializerResult {};
  struct MemInitializerResult {};
  struct LambdaCaptureResult {};
  struct ExceptionDeclarationResult {};
  struct AttributeSpecifierResult {};
  struct AttributeTokenResult {};
  struct GlobalModuleFragmentResult {};
  struct PrivateModuleFragmentResult {};
  struct ModuleDeclarationResult {};
  struct ModuleNameResult {};
  struct ModuleQualifierResult {};
  struct ModulePartitionResult {};
  struct ImportNameResult {};
  struct InitDeclaratorResult {};
  struct DeclaratorResult {};
  struct UsingDeclaratorResult {};
  struct EnumeratorResult {};
  struct TypeIdResult {};
  struct HandlerResult {};
  struct BaseSpecifierResult {};
  struct RequiresClauseResult {};
  struct ParameterDeclarationClauseResult {};
  struct TrailingReturnTypeResult {};
  struct LambdaSpecifierResult {};
  struct TypeConstraintResult {};
  struct AttributeArgumentClauseResult {};
  struct AttributeResult {};
  struct AttributeUsingPrefixResult {};
  struct NewPlacementResult {};
  struct NestedNamespaceSpecifierResult {};
  struct UnitVisitor;
  struct DeclarationVisitor;
  struct StatementVisitor;
  struct ExpressionVisitor;
  struct TemplateParameterVisitor;
  struct SpecifierVisitor;
  struct PtrOperatorVisitor;
  struct CoreDeclaratorVisitor;
  struct DeclaratorChunkVisitor;
  struct UnqualifiedIdVisitor;
  struct NestedNameSpecifierVisitor;
  struct FunctionBodyVisitor;
  struct TemplateArgumentVisitor;
  struct ExceptionSpecifierVisitor;
  struct RequirementVisitor;
  struct NewInitializerVisitor;
  struct MemInitializerVisitor;
  struct LambdaCaptureVisitor;
  struct ExceptionDeclarationVisitor;
  struct AttributeSpecifierVisitor;
  struct AttributeTokenVisitor;

  struct ToBool;

  [[nodiscard]] auto unit(UnitAST* ast) -> UnitResult;
  [[nodiscard]] auto declaration(DeclarationAST* ast) -> DeclarationResult;
  [[nodiscard]] auto statement(StatementAST* ast) -> StatementResult;
  [[nodiscard]] auto expression(ExpressionAST* ast,
                                std::shared_ptr<ConstAddress> destination = {})
      -> ExpressionResult;

  [[nodiscard]] auto evaluateStaticField(FieldSymbol* field)
      -> ExpressionResult;
  [[nodiscard]] auto staticFieldValue(FieldSymbol* field) -> ExpressionResult;
  [[nodiscard]] auto publishedStaticFieldValue(FieldSymbol* field)
      -> const ConstValue*;
  [[nodiscard]] auto isPotentiallyConstantStaticField(FieldSymbol* field)
      -> bool;
  [[nodiscard]] auto staticFieldInitialValue(FieldSymbol* field)
      -> ExpressionResult;
  [[nodiscard]] auto templateParameter(TemplateParameterAST* ast)
      -> TemplateParameterResult;
  [[nodiscard]] auto specifier(SpecifierAST* ast) -> SpecifierResult;
  [[nodiscard]] auto ptrOperator(PtrOperatorAST* ast) -> PtrOperatorResult;
  [[nodiscard]] auto coreDeclarator(CoreDeclaratorAST* ast)
      -> CoreDeclaratorResult;
  [[nodiscard]] auto declaratorChunk(DeclaratorChunkAST* ast)
      -> DeclaratorChunkResult;
  [[nodiscard]] auto unqualifiedId(UnqualifiedIdAST* ast)
      -> UnqualifiedIdResult;
  [[nodiscard]] auto nestedNameSpecifier(NestedNameSpecifierAST* ast)
      -> NestedNameSpecifierResult;
  [[nodiscard]] auto functionBody(FunctionBodyAST* ast) -> FunctionBodyResult;
  [[nodiscard]] auto templateArgument(TemplateArgumentAST* ast)
      -> TemplateArgumentResult;
  [[nodiscard]] auto exceptionSpecifier(ExceptionSpecifierAST* ast)
      -> ExceptionSpecifierResult;
  [[nodiscard]] auto requirement(RequirementAST* ast) -> RequirementResult;
  [[nodiscard]] auto isRequirementSatisfied(RequirementAST* ast,
                                            ScopeSymbol* scope)
      -> std::optional<bool>;
  [[nodiscard]] auto isReturnTypeRequirementSatisfied(
      TypeConstraintAST* typeConstraint, ExpressionAST* expression)
      -> std::optional<bool>;
  [[nodiscard]] auto newInitializer(NewInitializerAST* ast)
      -> NewInitializerResult;
  [[nodiscard]] auto memInitializer(MemInitializerAST* ast)
      -> MemInitializerResult;
  [[nodiscard]] auto lambdaCapture(LambdaCaptureAST* ast)
      -> LambdaCaptureResult;
  [[nodiscard]] auto exceptionDeclaration(ExceptionDeclarationAST* ast)
      -> ExceptionDeclarationResult;
  [[nodiscard]] auto attributeSpecifier(AttributeSpecifierAST* ast)
      -> AttributeSpecifierResult;
  [[nodiscard]] auto attributeToken(AttributeTokenAST* ast)
      -> AttributeTokenResult;

  [[nodiscard]] auto splicer(SplicerAST* ast) -> ExpressionResult;
  [[nodiscard]] auto globalModuleFragment(GlobalModuleFragmentAST* ast)
      -> GlobalModuleFragmentResult;
  [[nodiscard]] auto privateModuleFragment(PrivateModuleFragmentAST* ast)
      -> PrivateModuleFragmentResult;
  [[nodiscard]] auto moduleDeclaration(ModuleDeclarationAST* ast)
      -> ModuleDeclarationResult;
  [[nodiscard]] auto moduleName(ModuleNameAST* ast) -> ModuleNameResult;
  [[nodiscard]] auto moduleQualifier(ModuleQualifierAST* ast)
      -> ModuleQualifierResult;
  [[nodiscard]] auto modulePartition(ModulePartitionAST* ast)
      -> ModulePartitionResult;
  [[nodiscard]] auto importName(ImportNameAST* ast) -> ImportNameResult;
  [[nodiscard]] auto initDeclarator(InitDeclaratorAST* ast)
      -> InitDeclaratorResult;
  [[nodiscard]] auto declarator(DeclaratorAST* ast) -> DeclaratorResult;
  [[nodiscard]] auto usingDeclarator(UsingDeclaratorAST* ast)
      -> UsingDeclaratorResult;
  [[nodiscard]] auto enumerator(EnumeratorAST* ast) -> EnumeratorResult;
  [[nodiscard]] auto typeId(TypeIdAST* ast) -> TypeIdResult;
  [[nodiscard]] auto handler(HandlerAST* ast) -> HandlerResult;
  [[nodiscard]] auto baseSpecifier(BaseSpecifierAST* ast)
      -> BaseSpecifierResult;
  [[nodiscard]] auto requiresClause(RequiresClauseAST* ast)
      -> RequiresClauseResult;
  [[nodiscard]] auto parameterDeclarationClause(
      ParameterDeclarationClauseAST* ast) -> ParameterDeclarationClauseResult;
  [[nodiscard]] auto trailingReturnType(TrailingReturnTypeAST* ast)
      -> TrailingReturnTypeResult;
  [[nodiscard]] auto lambdaSpecifier(LambdaSpecifierAST* ast)
      -> LambdaSpecifierResult;
  [[nodiscard]] auto typeConstraint(TypeConstraintAST* ast)
      -> TypeConstraintResult;
  [[nodiscard]] auto attributeArgumentClause(AttributeArgumentClauseAST* ast)
      -> AttributeArgumentClauseResult;
  [[nodiscard]] auto attribute(AttributeAST* ast) -> AttributeResult;
  [[nodiscard]] auto attributeUsingPrefix(AttributeUsingPrefixAST* ast)
      -> AttributeUsingPrefixResult;
  [[nodiscard]] auto newPlacement(NewPlacementAST* ast) -> NewPlacementResult;
  [[nodiscard]] auto nestedNamespaceSpecifier(NestedNamespaceSpecifierAST* ast)
      -> NestedNamespaceSpecifierResult;
  [[nodiscard]] auto asmOperand(AsmOperandAST* ast) -> DeclarationResult;
  [[nodiscard]] auto asmQualifier(AsmQualifierAST* ast) -> DeclarationResult;
  [[nodiscard]] auto asmClobber(AsmClobberAST* ast) -> DeclarationResult;
  [[nodiscard]] auto asmGotoLabel(AsmGotoLabelAST* ast) -> DeclarationResult;

  [[nodiscard]] auto lookupLocal(const Symbol* sym)
      -> std::optional<ConstValue>;

  [[nodiscard]] auto lookupLocalSlot(const Symbol* sym) -> ConstValue*;
  [[nodiscard]] auto lookupLocalStorage(const Symbol* sym)
      -> std::shared_ptr<ConstStorage>;

  void setLocal(const Symbol* sym, ConstValue value);

  struct Frame;
  struct SelectedMember {
    Symbol* member = nullptr;
    std::shared_ptr<ConstObject> object;
    std::shared_ptr<ConstAddress> address;
  };
  [[nodiscard]] static auto memberPointerAccess(ExpressionAST* expression)
      -> BinaryExpressionAST*;
  [[nodiscard]] auto selectMemberPointer(BinaryExpressionAST* access)
      -> SelectedMember;
  [[nodiscard]] auto invokesVirtualOnUnknownDynamicType(
      ExpressionAST* callee, FunctionSymbol* function,
      const std::shared_ptr<ConstObject>& object) const -> bool;
  enum class CallResultKind { kValue, kLValue, kAddress, kObject };
  struct CallResult {
    std::optional<ConstValue> value;
    ConstValue* lvalue = nullptr;
    bool isAddress = false;
  };

  struct ThrownException {
    std::shared_ptr<ConstStorage> object;
    const Type* type = nullptr;
  };

  void beginNominatedLifetime(ConstValue& storage, const Type* type);
  [[nodiscard]] auto nominatesSubobject(ExpressionAST* ast) const -> bool;
  [[nodiscard]] static auto isUnionMember(const Symbol* symbol) -> bool;
  static void gatherAnonymousMember(const std::shared_ptr<ConstObject>& object,
                                    const Symbol* symbol);
  [[nodiscard]] auto isVariableUnderInitialization(
      const ConstAddress& address) const -> bool;
  [[nodiscard]] auto isUnderConstruction(const ConstAddress& address) const
      -> bool;
  [[nodiscard]] auto isDefaultedUnionAssignment(FunctionSymbol* function) const
      -> bool;
  [[nodiscard]] auto isTrivialNominatingAssignment(AssignmentExpressionAST* ast)
      -> bool;
  [[nodiscard]] auto catchException(List<HandlerAST*>* handlers,
                                    bool rethrowAtEnd = false)
      -> StatementResult;
  [[nodiscard]] auto bindHandlerVariable(HandlerAST* handler,
                                         const ThrownException& exception)
      -> bool;

  [[nodiscard]] auto builtinReferenceResult(CallResultKind kind,
                                            const ConstValue& value,
                                            const Type* type) -> CallResult;

  [[nodiscard]] auto evaluateSubscriptOperatorCall(
      SubscriptExpressionAST* ast, CallResultKind kind,
      std::shared_ptr<ConstAddress> destination = nullptr) -> CallResult;

  [[nodiscard]] auto evaluateCallExpression(
      CallExpressionAST* ast, CallResultKind kind,
      std::shared_ptr<ConstAddress> destination = {}) -> CallResult;

  [[nodiscard]] auto executeFunction(
      FunctionSymbol* function, Frame frame, CallResultKind kind,
      std::shared_ptr<ConstObject> object = {}, bool constructor = false,
      std::shared_ptr<ConstAddress> objectAddress = nullptr,
      std::shared_ptr<ConstAddress> resultAddress = nullptr) -> CallResult;

  [[nodiscard]] auto definingDeclarationOf(FunctionSymbol* function)
      -> FunctionSymbol*;

  [[nodiscard]] auto bindParameters(Frame& frame, FunctionSymbol* func,
                                    std::vector<ConstValue>& args) -> bool;

  [[nodiscard]] auto bindOneParameter(Frame& frame, Symbol* paramSymbol,
                                      ExpressionAST* argExpr) -> bool;

  [[nodiscard]] auto bindParametersFromExprs(
      Frame& frame, FunctionSymbol* func,
      std::span<ExpressionAST* const> argExprs, bool rightToLeft = false)
      -> bool;

  [[nodiscard]] static auto completeObjectConstructor(
      FunctionSymbol* constructor, ConstructedObject constructed)
      -> FunctionSymbol*;

  [[nodiscard]] auto constructCompleteObject(
      FunctionSymbol* constructor, Frame frame, const Type* classType,
      std::shared_ptr<ConstObject> object,
      std::shared_ptr<ConstAddress> destination) -> std::optional<ConstValue>;

  [[nodiscard]] auto evaluateCallLValue(FunctionSymbol* func,
                                        std::vector<ConstValue> args)
      -> ConstValue*;

  [[nodiscard]] auto bindReferenceTo(Frame& frame, Symbol* reference,
                                     ExpressionAST* initializer) -> bool;
  [[nodiscard]] auto materialize(ExpressionAST* expression)
      -> std::shared_ptr<ConstAddress>;

  auto initializeAutomaticVariable(Symbol* symbol, ExpressionAST* initializer)
      -> bool;

  auto initializeDecisionVariable(ConditionExpressionAST* condition)
      -> VariableSymbol*;

  void interpretStructuredBinding(StructuredBindingDeclarationAST* ast);

  [[nodiscard]] auto beginAutomaticScope() const -> std::size_t;
  void registerAutomaticObject(VariableSymbol* variable);
  [[nodiscard]] auto endAutomaticScope(std::size_t mark) -> bool;
  [[nodiscard]] auto destroyValue(const Type* type, ConstValue& value,
                                  std::shared_ptr<ConstAddress> address = {})
      -> bool;
  void endLifetime(const Type* type, ConstValue& value);
  [[nodiscard]] auto destroyStorage(
      const std::shared_ptr<ConstStorage>& storage) -> bool;
  [[nodiscard]] auto destroyObject(const std::shared_ptr<ConstStorage>& storage)
      -> bool;
  void destroyConstructedSubobjects(const std::shared_ptr<ConstObject>& object);

  [[nodiscard]] auto initializeDefaultedObject(
      const std::shared_ptr<ConstObject>& obj, ClassSymbol* classSymbol,
      std::shared_ptr<ConstAddress> destination = {}) -> bool;

  [[nodiscard]] auto copyDefaultedObject(
      const std::shared_ptr<ConstObject>& obj,
      const std::shared_ptr<ConstObject>& source, ClassSymbol* classSymbol)
      -> bool;

  [[nodiscard]] auto classInitializationValue(
      const Type* type, FunctionSymbol* constructor,
      const std::vector<ExpressionAST*>& arguments, bool valueInitialized,
      std::shared_ptr<ConstAddress> destination,
      ConstructedObject constructed = ConstructedObject::kMostDerivedObject)
      -> std::optional<ConstValue>;

  [[nodiscard]] auto constructionArray(
      const BoundedArrayType* type,
      const std::shared_ptr<ConstAddress>& destination)
      -> std::shared_ptr<InitializerList>;

  void applyMemInitializer(MemInitializerAST* ast,
                           const std::vector<ExpressionAST*>& arguments);

  void delegateConstruction(MemInitializerAST* ast,
                            const std::vector<ExpressionAST*>& arguments);

  [[nodiscard]] auto designatesVirtualBase(ClassSymbol* classSymbol) const
      -> bool;

  void initializeSubobject(MemInitializerAST* ast, Symbol* subobject,
                           const Type* type,
                           const std::vector<ExpressionAST*>& arguments);

  [[nodiscard]] auto hasEmptyInitializerSyntax(MemInitializerAST* ast) const
      -> bool;

  [[nodiscard]] auto constructSubobject(
      MemInitializerAST* ast, const Type* type,
      const std::vector<ExpressionAST*>& arguments,
      std::shared_ptr<ConstAddress> destination) -> std::optional<ConstValue>;

  [[nodiscard]] auto referenceBinding(ExpressionAST* initializer)
      -> std::optional<ConstValue>;
  [[nodiscard]] auto extendedReferenceBinding(
      const Type* referenceType, ExpressionAST* initializer,
      Symbol* extendingVariable = nullptr) -> std::optional<ConstValue>;
  [[nodiscard]] auto referenceInitializer(ExpressionAST* initializer)
      -> ExpressionAST*;
  [[nodiscard]] auto isPotentiallyUsableInConstantExpressions(
      VariableSymbol* var) -> bool;
  [[nodiscard]] auto definitionNeededForConstantEvaluation(
      VariableSymbol* variable) -> VariableSymbol*;
  [[nodiscard]] auto definitionNeededForConstantEvaluation(FieldSymbol* field)
      -> Symbol*;
  [[nodiscard]] auto isUsableInConstantExpressions(VariableSymbol* definition)
      -> bool;
  [[nodiscard]] auto absentFieldPath(const std::shared_ptr<ConstObject>& object,
                                     Symbol* field)
      -> std::optional<std::vector<Symbol*>>;

  [[nodiscard]] auto subobjectDestination(
      const std::shared_ptr<ConstAddress>& destination, Symbol* subobject)
      -> std::shared_ptr<ConstAddress>;
  [[nodiscard]] auto arrayElementDestination(
      const std::shared_ptr<ConstAddress>& destination, const Type* type,
      std::size_t index) -> std::shared_ptr<ConstAddress>;
  [[nodiscard]] auto constructionObject(
      const Type* type, const std::shared_ptr<ConstAddress>& destination,
      std::shared_ptr<ConstObject> object = {}) -> std::shared_ptr<ConstObject>;

  [[nodiscard]] auto pointeeObject(ConstValue value, const Type* pointeeType)
      -> std::shared_ptr<ConstObject>;

  [[nodiscard]] auto memberValue(const std::shared_ptr<ConstObject>& object,
                                 const Symbol* member)
      -> std::optional<ConstValue>;

  [[nodiscard]] auto memberSlot(const std::shared_ptr<ConstObject>& object,
                                const Symbol* member) -> ConstValue*;

  [[nodiscard]] auto memberAddress(MemberExpressionAST* ast)
      -> std::optional<ConstValue>;

  [[nodiscard]] auto memberAddress(const std::shared_ptr<ConstObject>& object,
                                   Symbol* member) -> std::optional<ConstValue>;

  [[nodiscard]] auto subscriptAddress(SubscriptExpressionAST* ast)
      -> std::optional<ConstValue>;
  [[nodiscard]] auto subscriptOperand(ExpressionAST* ast)
      -> std::optional<ConstValue>;

  struct DesignatedObject {
    std::shared_ptr<ConstObject> object;
    std::shared_ptr<ConstAddress> address;
  };

  [[nodiscard]] auto fieldAddress(const DesignatedObject& base,
                                  const Type* baseType, FieldSymbol* field)
      -> std::optional<ConstValue>;

  [[nodiscard]] auto designatedObjectAndAddress(ExpressionAST* ast,
                                                bool throughPointer)
      -> DesignatedObject;

  [[nodiscard]] auto memberBase(MemberExpressionAST* ast) -> DesignatedObject;

  [[nodiscard]] auto designatedThis() -> DesignatedObject;

  [[nodiscard]] auto implicitObjectFor(IdExpressionAST* ast, Symbol* member)
      -> DesignatedObject;
  [[nodiscard]] auto explicitClosureObject(FunctionSymbol* function,
                                           const Frame& frame)
      -> DesignatedObject;

  [[nodiscard]] auto locateSubobject(ConstValue& value,
                                     const ConstAddress& base,
                                     std::intmax_t displacement) -> bool;

  [[nodiscard]] auto restoreConstantAddress(
      ConstValue& value, const ConstValue& initializer,
      const std::shared_ptr<ConstAddress>& destination) -> bool;

  [[nodiscard]] static auto convertsBetweenClasses(
      ImplicitCastExpressionAST* cast) -> bool;

  [[nodiscard]] auto classConversionAddress(ImplicitCastExpressionAST* cast,
                                            const ConstValue& value)
      -> std::shared_ptr<ConstAddress>;
  [[nodiscard]] auto adjustedClassAddress(const ConstAddress& address,
                                          const Type* targetType,
                                          std::intmax_t displacement)
      -> std::shared_ptr<ConstAddress>;
  [[nodiscard]] auto completeClassOf(const ConstAddress& address)
      -> ClassSymbol*;
  [[nodiscard]] auto baseConversionOffset(const ConstAddress& address,
                                          const Type* targetType)
      -> std::optional<std::intmax_t>;
  [[nodiscard]] auto addressedFieldDisplacement(const ConstAddress& address,
                                                FieldSymbol* field)
      -> std::optional<std::intmax_t>;
  [[nodiscard]] auto completeClassAddress(const ConstAddress& address)
      -> std::shared_ptr<ConstAddress>;
  [[nodiscard]] auto callObjectAddress(
      FunctionSymbol* function, const std::shared_ptr<ConstObject>& object,
      const ConstAddress& address) -> std::shared_ptr<ConstAddress>;

  [[nodiscard]] auto fieldDisplacement(const Type* objectType,
                                       FieldSymbol* field)
      -> std::optional<std::intmax_t>;

  [[nodiscard]] static auto virtualBaseDisplacement(const Type* classType,
                                                    ClassSymbol* virtualBase)
      -> std::optional<std::intmax_t>;

  [[nodiscard]] auto elementAddress(const ConstAddress& base,
                                    std::intmax_t index,
                                    const Type* elementType)
      -> std::shared_ptr<ConstAddress>;

  [[nodiscard]] auto arrayAddress(const ConstAddress& base,
                                  const Type* arrayType)
      -> std::shared_ptr<ConstAddress>;
  [[nodiscard]] auto typedAddress(const ConstAddress& address)
      -> std::shared_ptr<ConstAddress>;
  [[nodiscard]] auto arrayExtent(const ConstAddress& address) const
      -> std::optional<std::uintmax_t>;
  [[nodiscard]] auto validPosition(const ConstAddress& address) const -> bool;
  [[nodiscard]] auto isOnePastEnd(const ConstAddress& address) const -> bool;
  [[nodiscard]] auto compareAddresses(TokenKind op, const Type* type,
                                      const ConstAddress& lhs,
                                      const ConstAddress& rhs)
      -> std::optional<ConstValue>;
  template <typename Value>
  [[nodiscard]] auto addressedElement(Value* storage,
                                      const ConstAddress& address) -> Value*;
  [[nodiscard]] auto addressStorage(const ConstAddress& address) -> ConstValue*;

  [[nodiscard]] auto subobjectAddress(const ConstAddress& base,
                                      std::intmax_t displacement)
      -> std::shared_ptr<ConstAddress>;

  [[nodiscard]] auto staticFieldAddress(FieldSymbol* field)
      -> std::optional<ConstValue>;

  [[nodiscard]] auto lvalue(ExpressionAST* ast) -> ConstValue*;

  [[nodiscard]] auto loadAddress(const ConstAddress& address,
                                 std::intmax_t extraIndex,
                                 const Type* objectType = nullptr)
      -> std::optional<ConstValue>;

  [[nodiscard]] auto pointeeCharacter(const ConstValue& pointer,
                                      std::intmax_t index)
      -> std::optional<std::intmax_t>;

  [[nodiscard]] auto nullTerminatedString(
      const ConstValue& pointer,
      std::size_t limit = std::numeric_limits<std::size_t>::max())
      -> std::optional<std::string>;

  [[nodiscard]] auto addressSlot(const ConstAddress& address,
                                 std::intmax_t extraIndex,
                                 const Type* objectType = nullptr)
      -> ConstValue*;

  [[nodiscard]] auto componentLane(MemberExpressionAST* ast)
      -> std::optional<std::size_t>;

  [[nodiscard]] auto componentVector(MemberExpressionAST* ast)
      -> std::shared_ptr<InitializerList>;

  [[nodiscard]] auto memberObject(MemberExpressionAST* ast)
      -> std::shared_ptr<ConstObject>;
  [[nodiscard]] auto memberOwner(const DesignatedObject& designated,
                                 Symbol* member)
      -> std::shared_ptr<ConstObject>;
  [[nodiscard]] auto reachedThroughVirtualBase(const Type* objectType,
                                               Symbol* member) -> bool;
  [[nodiscard]] auto memberDisplacement(const ConstAddress* address,
                                        const Type* objectType,
                                        FieldSymbol* field)
      -> std::optional<std::intmax_t>;

  struct ClassSubobject {
    std::shared_ptr<ConstObject> object;
    std::intmax_t displacement = 0;
    std::vector<Symbol*> path;
  };
  [[nodiscard]] auto mostDerivedObjectOf(
      const std::shared_ptr<ConstObject>& object, const ConstAddress& address)
      -> ClassSubobject;
  [[nodiscard]] auto addressedClassSubobject(
      const std::shared_ptr<ConstObject>& object,
      const std::shared_ptr<ConstAddress>& address,
      const Type* enclosingType = nullptr) -> ClassSubobject;

  [[nodiscard]] auto dispatchVirtualCall(
      FunctionSymbol* function, const std::shared_ptr<ConstObject>& object)
      -> FunctionSymbol*;

  [[nodiscard]] auto constexprUnknownObject(const Type* objectType)
      -> std::shared_ptr<ConstObject>;

  [[nodiscard]] auto constexprUnknownObject(const ConstAddress& address,
                                            const Type* objectType)
      -> std::shared_ptr<ConstObject>;

  [[nodiscard]] auto constexprUnknownObject(ExpressionAST* ast)
      -> std::shared_ptr<ConstObject>;

  [[nodiscard]] auto constexprUnknownAddress(ExpressionAST* ast)
      -> std::optional<ConstValue>;

  [[nodiscard]] auto designatedCallResult(CallExpressionAST* ast)
      -> std::optional<ConstValue>;

  [[nodiscard]] auto designatedValue(ExpressionAST* ast)
      -> std::optional<ConstValue>;

  [[nodiscard]] auto designatedObject(ExpressionAST* ast)
      -> std::shared_ptr<ConstObject>;

  [[nodiscard]] auto discardedValue(ExpressionAST* ast)
      -> std::optional<ConstValue>;

  [[nodiscard]] auto fieldOwner(ExpressionAST* ast)
      -> std::shared_ptr<ConstObject>;

  [[nodiscard]] auto typeInfoAddress(const Type* type)
      -> std::optional<ConstValue>;

  [[nodiscard]] auto addressOfLvalue(ExpressionAST* ast)
      -> std::optional<ConstValue>;

  [[nodiscard]] auto evaluateOperatorCall(
      FunctionSymbol* function, ExpressionAST* operand,
      ExpressionAST* extraArgument, bool rightToLeft, CallResultKind kind,
      std::shared_ptr<ConstAddress> destination = nullptr) -> CallResult;

  [[nodiscard]] auto overloadedOperatorCall(
      ExpressionAST* ast, CallResultKind kind,
      std::shared_ptr<ConstAddress> destination = nullptr)
      -> std::optional<CallResult>;

  [[nodiscard]] auto modificationTarget(ExpressionAST* ast) -> ExpressionAST*;

  [[nodiscard]] auto modificationOperand(ExpressionAST* ast)
      -> std::optional<std::optional<ConstValue>>;

  [[nodiscard]] auto modifiedSlot(ExpressionAST* ast, ExpressionAST* target)
      -> ConstValue*;

  [[nodiscard]] auto modifiedAddress(ExpressionAST* ast, ExpressionAST* target)
      -> std::optional<ConstValue>;

  [[nodiscard]] auto evaluateUnaryOperatorCall(
      UnaryExpressionAST* ast, CallResultKind kind,
      std::shared_ptr<ConstAddress> destination = nullptr) -> CallResult;

  void pushFrame();
  void popFrame();

  [[nodiscard]] auto hasReturnValue() const -> bool {
    return returnValue_.has_value();
  }

  [[nodiscard]] auto takeReturnValue() -> std::optional<ConstValue> {
    auto v = std::move(returnValue_);
    returnValue_.reset();
    return v;
  }

  void setReturnValue(ConstValue value) { returnValue_ = std::move(value); }

  [[nodiscard]] auto thisObject() const -> const std::shared_ptr<ConstObject>& {
    return thisObject_;
  }

  class ThisScope {
   public:
    ThisScope(ASTInterpreter& interp, std::shared_ptr<ConstObject> object,
              std::shared_ptr<ConstAddress> address = nullptr)
        : interp_(interp),
          savedObject_(std::exchange(interp.thisObject_, std::move(object))),
          savedAddress_(
              std::exchange(interp.thisAddress_, std::move(address))) {}

    ~ThisScope() {
      interp_.thisObject_ = std::move(savedObject_);
      interp_.thisAddress_ = std::move(savedAddress_);
    }

    ThisScope(const ThisScope&) = delete;
    auto operator=(const ThisScope&) -> ThisScope& = delete;

   private:
    ASTInterpreter& interp_;
    std::shared_ptr<ConstObject> savedObject_;
    std::shared_ptr<ConstAddress> savedAddress_;
  };

  [[nodiscard]] auto evaluateBuiltinCarryArithmetic(CallExpressionAST* ast)
      -> std::optional<ConstValue>;

  [[nodiscard]] auto evaluateBuiltinArithmeticOverflow(CallExpressionAST* ast)
      -> std::optional<ConstValue>;

  [[nodiscard]] auto evaluateBuiltinIsWithinLifetime(CallExpressionAST* ast)
      -> std::optional<ConstValue>;

  [[nodiscard]] auto evaluateBuiltinSaturatingArithmetic(CallExpressionAST* ast)
      -> std::optional<ConstValue>;

  [[nodiscard]] auto evaluateBuiltinConstantP(CallExpressionAST* ast)
      -> std::optional<ConstValue>;
  [[nodiscard]] auto evaluateBuiltinNanPayload(CallExpressionAST* ast)
      -> std::optional<std::string>;

  [[nodiscard]] auto evaluateBuiltinNan(CallExpressionAST* ast)
      -> std::optional<ConstValue>;

  [[nodiscard]] auto evaluateBuiltinNanf(CallExpressionAST* ast)
      -> std::optional<ConstValue>;

  [[nodiscard]] auto evaluateBuiltinNanl(CallExpressionAST* ast)
      -> std::optional<ConstValue>;

  [[nodiscard]] auto evaluateBuiltinFloatComparison(CallExpressionAST* ast)
      -> std::optional<ConstValue>;

  [[nodiscard]] auto evaluateBuiltinAddressof(CallExpressionAST* ast)
      -> std::optional<ConstValue>;

  [[nodiscard]] auto evaluateBuiltinMemmove(CallExpressionAST* ast)
      -> std::optional<ConstValue>;

  [[nodiscard]] auto evaluateBuiltinCharacterLength(CallExpressionAST* ast)
      -> std::optional<ConstValue>;

  [[nodiscard]] auto evaluateBuiltinCharacterComparison(CallExpressionAST* ast)
      -> std::optional<ConstValue>;

  struct MemoryRange {
    const Type* elementType = nullptr;
    std::uintmax_t count = 0;
    bool readOnly = false;
  };

  [[nodiscard]] auto memoryRange(const ConstAddress& address,
                                 const Type* elementType)
      -> std::optional<MemoryRange>;

  [[nodiscard]] auto assignMemoryValue(ConstValue& destination,
                                       const ConstValue& source) -> bool;

  [[nodiscard]] auto evaluateBuiltinLine(CallExpressionAST* ast)
      -> std::optional<ConstValue>;
  [[nodiscard]] auto evaluateBuiltinColumn(CallExpressionAST* ast)
      -> std::optional<ConstValue>;
  [[nodiscard]] auto evaluateBuiltinSourceLocation(CallExpressionAST* ast)
      -> std::optional<ConstValue>;
  [[nodiscard]] auto sourceLocation(CallExpressionAST* ast) const
      -> SourceLocation;
  [[nodiscard]] auto sourceFunction(CallExpressionAST* ast) const
      -> FunctionSymbol*;
  [[nodiscard]] auto evaluateBuiltinFile(CallExpressionAST* ast)
      -> std::optional<ConstValue>;
  [[nodiscard]] auto evaluateBuiltinFunction(CallExpressionAST* ast)
      -> std::optional<ConstValue>;

  [[nodiscard]] auto evaluateBuiltinShuffleVector(CallExpressionAST* ast)
      -> std::optional<ConstValue>;

  [[nodiscard]] auto vectorLaneValues(const ConstValue& value,
                                      const VectorType* vector)
      -> std::optional<std::vector<ConstValue>>;

  [[nodiscard]] auto evaluateBuiltinComplex(CallExpressionAST* ast)
      -> std::optional<ConstValue>;

  [[nodiscard]] auto evaluateBuiltinHugeVal(CallExpressionAST* ast)
      -> std::optional<ConstValue>;
  [[nodiscard]] auto evaluateBuiltinHugeValf(CallExpressionAST* ast)
      -> std::optional<ConstValue>;
  [[nodiscard]] auto fieldOffsetIn(const Type* type, FieldSymbol* field)
      -> std::optional<std::uintmax_t>;

  [[nodiscard]] auto offsetOfDesignated(BuiltinOffsetofExpressionAST* ast)
      -> std::optional<std::uintmax_t>;

  [[nodiscard]] auto evaluateBuiltinAssume(CallExpressionAST* ast)
      -> std::optional<ConstValue>;

  [[nodiscard]] auto evaluateBuiltinBitCount(CallExpressionAST* ast)
      -> std::optional<ConstValue>;

  [[nodiscard]] auto evaluateBuiltinLockFree(CallExpressionAST* ast,
                                             bool alwaysLockFree,
                                             bool ignoresPointerOperand)
      -> std::optional<ConstValue>;

  [[nodiscard]] auto evaluateBuiltinAtomicAlwaysLockFree(CallExpressionAST* ast)
      -> std::optional<ConstValue>;

  [[nodiscard]] auto evaluateBuiltinAtomicIsLockFree(CallExpressionAST* ast)
      -> std::optional<ConstValue>;

  [[nodiscard]] auto evaluateBuiltinC11AtomicIsLockFree(CallExpressionAST* ast)
      -> std::optional<ConstValue>;

  [[nodiscard]] auto evaluateBuiltinHugeVall(CallExpressionAST* ast)
      -> std::optional<ConstValue>;

  [[nodiscard]] auto bitCast(const ConstValue& value, const Type* sourceType,
                             const Type* targetType)
      -> std::optional<ConstValue>;

 private:
  [[nodiscard]] auto evaluateConversionFunctionCall(
      ImplicitCastExpressionAST* ast, CallResultKind kind,
      std::shared_ptr<ConstAddress> destination = nullptr) -> CallResult;

  [[nodiscard]] auto copyArrayElements(
      const Type* type, FunctionSymbol* constructor, const ConstValue& source,
      std::shared_ptr<ConstAddress> destination) -> std::optional<ConstValue>;

  TranslationUnit* unit_ = nullptr;
  TypeTraits traits;

  struct ReferenceBinding {
    std::optional<ConstValue> address;
    ConstValue* slot = nullptr;
  };
  [[nodiscard]] auto activeReference(const Symbol* symbol) const
      -> const ReferenceBinding*;
  struct Frame {
    std::unordered_map<const Symbol*, std::shared_ptr<ConstStorage>> locals;
    std::unordered_map<const Symbol*, ReferenceBinding> references;
    std::vector<const Symbol*> automaticObjects;
  };
  std::deque<Frame> frames_;

  struct Temporary {
    ExpressionAST* expression = nullptr;
    std::shared_ptr<ConstStorage> storage;
  };
  std::vector<Temporary> temporaries_;
  void endTemporaries(std::size_t mark);

  class FullExpressionScope {
   public:
    explicit FullExpressionScope(ASTInterpreter& interp)
        : interp_(interp), mark_(interp.temporaries_.size()) {}
    ~FullExpressionScope() { interp_.endTemporaries(mark_); }

   private:
    ASTInterpreter& interp_;
    std::size_t mark_;
  };

  class EvaluationScope {
   public:
    explicit EvaluationScope(ASTInterpreter& interp,
                             ExpressionAST* ast = nullptr);

    ~EvaluationScope() {
      if (--interp_.activeEvaluations_ == 0) {
        interp_.endTemporaries(0);
        interp_.usableConstants_.clear();
      }
    }

   private:
    ASTInterpreter& interp_;
  };

  int activeEvaluations_ = 0;
  std::unordered_map<FunctionSymbol*, std::unordered_set<VariableSymbol*>>
      usableConstants_;

  std::vector<const Frame*> framesBeingBound_;
  std::vector<std::shared_ptr<ConstStorage>> backingArrays_;

  class ParameterBindingScope {
   public:
    ParameterBindingScope(ASTInterpreter& interp, const Frame& frame)
        : interp_(interp) {
      interp_.framesBeingBound_.push_back(&frame);
    }

    ~ParameterBindingScope() { interp_.framesBeingBound_.pop_back(); }

   private:
    ASTInterpreter& interp_;
  };

  enum class AllocationForm { kAllocator, kNew, kNewArray };
  struct Allocation {
    std::shared_ptr<ConstStorage> storage;
    AllocationForm form;
  };
  std::vector<Allocation> allocations_;

  [[nodiscard]] auto newAllocation(const Type* type, AllocationForm form)
      -> std::shared_ptr<ConstStorage>;
  [[nodiscard]] auto deletesCompleteAllocation(const ConstAddress& address,
                                               AllocationForm form,
                                               ExpressionAST* operand) -> bool;

  [[nodiscard]] auto storageDurationBeganWithinEvaluation(
      const ConstAddress& address) const -> bool;
  [[nodiscard]] auto isTransparentlyReplaceable(const ConstAddress& address,
                                                const Type* type) const -> bool;
  [[nodiscard]] auto completeEvaluation(std::optional<ConstValue> result)
      -> std::optional<ConstValue>;
  [[nodiscard]] auto allocatorElementType(FunctionSymbol* function) const
      -> const Type*;
  [[nodiscard]] auto evaluateAllocatorCall(FunctionSymbol* function,
                                           const Frame& frame)
      -> std::optional<ConstValue>;

  std::optional<ConstValue> returnValue_;
  std::optional<ConstValue> assignmentValue_;

  bool captureReturnAddress_ = false;
  bool returnAddressFallsBackToValue_ = false;
  std::optional<ConstValue> returnAddress_;

  std::shared_ptr<ConstObject> thisObject_;
  std::shared_ptr<ConstAddress> thisAddress_;
  std::shared_ptr<ConstAddress> resultAddress_;
  std::vector<std::pair<Symbol*, ConstValue*>> initializations_;

  class ConstructionScope {
   public:
    ConstructionScope(ASTInterpreter& interpreter,
                      const std::shared_ptr<ConstObject>& object,
                      const std::shared_ptr<ConstAddress>& address);
    ~ConstructionScope();

   private:
    ASTInterpreter& interpreter_;
  };
  struct ConstructionPhase {
    std::shared_ptr<ConstObject> completeObject;
    std::shared_ptr<ConstObject> dynamicObject;
  };
  std::vector<ConstructionPhase> constructionPhases_;
  std::vector<std::shared_ptr<ConstObject>> objectsUnderDestruction_;

  ClassSymbol* currentConstructorClass_ = nullptr;

  FunctionSymbol* currentFunction_ = nullptr;
  ScopeSymbol* evaluationScope_ = nullptr;
  SourceLocation evaluationPoint_;
  ConstevalBlockDeclarationAST* constevalBlock_ = nullptr;
  DefaultInitializerContext defaultInitializerContext_;

  [[nodiscard]] auto hasConstantEvaluationContext(
      ScopeSymbol* scope, ConstantEvaluationKind kind) const -> bool;
  [[nodiscard]] auto scopeOfUse(ScopeSymbol* scope) const -> ScopeSymbol* {
    return defaultInitializerContext_.scope ? defaultInitializerContext_.scope
                                            : scope;
  }
  [[nodiscard]] auto pointOfUse(SourceLocation point) const -> SourceLocation {
    return defaultInitializerContext_.location
               ? defaultInitializerContext_.location
               : point;
  }

  class EvaluationContextScope {
   public:
    EvaluationContextScope(
        ASTInterpreter& interpreter, ScopeSymbol* scope, SourceLocation point,
        ConstantEvaluationKind kind =
            ConstantEvaluationKind::kManifestlyConstantEvaluated);
    ~EvaluationContextScope() {
      interpreter_.evaluationScope_ = saved_;
      interpreter_.evaluationPoint_ = savedPoint_;
      interpreter_.folding_ = savedFolding_;
    }

   private:
    ASTInterpreter& interpreter_;
    ScopeSymbol* saved_;
    SourceLocation savedPoint_;
    bool savedFolding_;
  };

  class InitializerContextGuard {
   public:
    InitializerContextGuard(ASTInterpreter& interpreter,
                            DefaultInitializerContext context)
        : interpreter_(interpreter),
          saved_(interpreter.defaultInitializerContext_) {
      if (!saved_.location) interpreter_.defaultInitializerContext_ = context;
    }
    ~InitializerContextGuard() {
      interpreter_.defaultInitializerContext_ = saved_;
    }

   private:
    ASTInterpreter& interpreter_;
    DefaultInitializerContext saved_;
  };
  std::vector<FieldSymbol*> fieldsUnderEvaluation_;
  int depth_ = 0;

  std::uint64_t fullExpressions_ = 0;
  bool aborted_ = false;
  bool folding_ = false;
  bool nominatesUnionMembers_ = false;
  bool constructsAtAddress_ = false;
  std::optional<ThrownException> thrown_;
  std::vector<std::shared_ptr<ConstStorage>> exceptionObjects_;
  std::vector<ThrownException> handled_;
};
}  // namespace cxx
