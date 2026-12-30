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
#include <cxx/ast_printer.h>
#include <cxx/builtin_arithmetic_overflow.h>
#include <cxx/builtin_bit_operations.h>
#include <cxx/codegen/codegen.h>
#include <cxx/control.h>
#include <cxx/decl.h>
#include <cxx/expression_side_effects.h>
#include <cxx/initialization.h>
#include <cxx/lambda_captures.h>
#include <cxx/literals.h>
#include <cxx/memory_layout.h>
#include <cxx/name_lookup.h>
#include <cxx/names.h>
#include <cxx/source_location.h>
#include <cxx/symbols.h>
#include <cxx/token.h>
#include <cxx/translation_unit.h>
#include <cxx/type_checker.h>
#include <cxx/type_traits.h>
#include <cxx/types.h>
#include <cxx/vector_components.h>
#include <cxx/views/symbols.h>

#include <format>

namespace cxx {
struct [[nodiscard]] Codegen::ExpressionVisitor {
  Codegen& gen;
  ExpressionFormat format = ExpressionFormat::kValue;

  [[nodiscard]] auto control() const -> Control* { return gen.control(); }

  [[nodiscard]] auto hasUndefinedOverflow(const Type* type) const -> bool;

  [[nodiscard]] auto integerOp(const Type* type, ir::BinaryOp op) const
      -> ir::BinaryOp;

  [[nodiscard]] auto incrementedValue(SourceLocation loc, const Type* type,
                                      TokenKind op, ir::ValueRef value)
      -> ir::ValueRef;
  [[nodiscard]] auto stepValue(SourceLocation loc, const Type* type, int step)
      -> ir::ValueRef;

  [[nodiscard]] auto emitMemberAccess(MemberExpressionAST* ast)
      -> std::optional<std::pair<ir::ValueRef, ClassLayout::MemberInfo>>;

  [[nodiscard]] auto emitFieldAddress(FieldSymbol* field, IdExpressionAST* ast)
      -> std::optional<std::pair<ir::ValueRef, ClassLayout::MemberInfo>>;

  [[nodiscard]] auto emitBitFieldAccess(ExpressionAST* ast)
      -> std::optional<BitFieldAccess>;

  [[nodiscard]] auto emitBitFieldLoad(SourceLocation loc,
                                      const BitFieldAccess& access,
                                      ir::TypeRef resultType) -> ir::ValueRef;

  auto emitBitFieldStore(SourceLocation loc, const BitFieldAccess& access,
                         ir::ValueRef value) -> ir::ValueRef;

  [[nodiscard]] auto emitVectorElementAccess(ExpressionAST* ast)
      -> std::optional<VectorElementAccess>;

  [[nodiscard]] auto extractLanes(SourceLocation loc, ir::TypeRef resultType,
                                  const Type* vectorType, ir::ValueRef vector,
                                  const VectorLanes& lanes) -> ir::ValueRef;

  [[nodiscard]] auto insertLanes(SourceLocation loc, const Type* vectorType,
                                 ir::ValueRef vector, ir::ValueRef value,
                                 const VectorLanes& lanes) -> ir::ValueRef;

  [[nodiscard]] auto vectorValue(ExpressionAST* expression,
                                 const ExpressionResult& result)
      -> ir::ValueRef;

  struct NonAddressableResult {
    NonAddressableAccess access;
    ir::ValueRef value;
  };

  [[nodiscard]] auto emitNonAddressableAccess(ExpressionAST* ast)
      -> std::optional<NonAddressableResult>;

  [[nodiscard]] auto emitConditionalDesignation(ConditionalExpressionAST* ast)
      -> std::optional<NonAddressableResult>;

  void relocateAccessValues(
      NonAddressableAccess& access,
      const std::function<void(ir::ValueRef&, std::uint64_t)>& relocate);

  [[nodiscard]] auto emitThroughConditionalAccess(
      SourceLocation loc, const ConditionalAccess& conditional,
      const std::function<ir::ValueRef(const NonAddressableAccess&)>& operation)
      -> ir::ValueRef;

  [[nodiscard]] auto compoundAssignedValue(
      CompoundAssignmentExpressionAST* ast, ir::ValueRef targetValue,
      const ExpressionResult& rightExpressionResult) -> ir::ValueRef;

  [[nodiscard]] auto emitNonAddressableLoad(SourceLocation loc,
                                            const NonAddressableAccess& access,
                                            ir::TypeRef resultType)
      -> ir::ValueRef;

  auto emitNonAddressableStore(SourceLocation loc,
                               const NonAddressableAccess& access,
                               ir::ValueRef value) -> ir::ValueRef;

  [[nodiscard]] auto emitNonAddressableIncrDecr(SourceLocation loc,
                                                ExpressionAST* operand,
                                                TokenKind op, bool postfix)
      -> std::optional<NonAddressableResult>;

  auto operator()(CharLiteralExpressionAST* ast) -> ExpressionResult;
  auto operator()(BoolLiteralExpressionAST* ast) -> ExpressionResult;
  auto operator()(IntLiteralExpressionAST* ast) -> ExpressionResult;
  auto operator()(FloatLiteralExpressionAST* ast) -> ExpressionResult;
  auto operator()(NullptrLiteralExpressionAST* ast) -> ExpressionResult;
  auto operator()(StringLiteralExpressionAST* ast) -> ExpressionResult;
  auto operator()(UserDefinedStringLiteralExpressionAST* ast)
      -> ExpressionResult;
  auto operator()(ObjectLiteralExpressionAST* ast) -> ExpressionResult;
  auto operator()(GenericSelectionExpressionAST* ast) -> ExpressionResult;
  auto operator()(ThisExpressionAST* ast) -> ExpressionResult;
  auto operator()(PackIndexExpressionAST* ast) -> ExpressionResult;
  auto operator()(NestedStatementExpressionAST* ast) -> ExpressionResult;
  auto operator()(DefaultInitializerExpressionAST* ast) -> ExpressionResult;
  auto operator()(NestedExpressionAST* ast) -> ExpressionResult;
  auto operator()(IdExpressionAST* ast) -> ExpressionResult;
  auto operator()(LambdaExpressionAST* ast) -> ExpressionResult;
  auto operator()(BlockLiteralExpressionAST* ast) -> ExpressionResult;
  auto operator()(FoldExpressionAST* ast) -> ExpressionResult;
  auto operator()(RightFoldExpressionAST* ast) -> ExpressionResult;
  auto operator()(LeftFoldExpressionAST* ast) -> ExpressionResult;
  auto operator()(RequiresExpressionAST* ast) -> ExpressionResult;
  auto operator()(VaArgExpressionAST* ast) -> ExpressionResult;
  auto operator()(SubscriptExpressionAST* ast) -> ExpressionResult;
  auto operator()(CallExpressionAST* ast) -> ExpressionResult;
  auto operator()(TypeConstructionAST* ast) -> ExpressionResult;
  auto operator()(BracedTypeConstructionAST* ast) -> ExpressionResult;
  auto operator()(SpliceMemberExpressionAST* ast) -> ExpressionResult;
  auto operator()(MemberExpressionAST* ast) -> ExpressionResult;
  auto operator()(PostIncrExpressionAST* ast) -> ExpressionResult;
  auto operator()(CppCastExpressionAST* ast) -> ExpressionResult;
  auto operator()(BuiltinBitCastExpressionAST* ast) -> ExpressionResult;
  auto operator()(BuiltinConvertVectorExpressionAST* ast) -> ExpressionResult;
  auto operator()(BuiltinOffsetofExpressionAST* ast) -> ExpressionResult;
  auto operator()(TypeidExpressionAST* ast) -> ExpressionResult;
  auto operator()(TypeidOfTypeExpressionAST* ast) -> ExpressionResult;
  auto operator()(SpliceExpressionAST* ast) -> ExpressionResult;
  auto operator()(GlobalScopeReflectExpressionAST* ast) -> ExpressionResult;
  auto operator()(NamespaceReflectExpressionAST* ast) -> ExpressionResult;
  auto operator()(TypeIdReflectExpressionAST* ast) -> ExpressionResult;
  auto operator()(ReflectExpressionAST* ast) -> ExpressionResult;
  auto operator()(LabelAddressExpressionAST* ast) -> ExpressionResult;
  auto operator()(UnaryExpressionAST* ast) -> ExpressionResult;
  auto operator()(AwaitExpressionAST* ast) -> ExpressionResult;
  auto operator()(SizeofExpressionAST* ast) -> ExpressionResult;
  auto operator()(SizeofTypeExpressionAST* ast) -> ExpressionResult;
  auto operator()(SizeofPackExpressionAST* ast) -> ExpressionResult;
  auto operator()(AlignofTypeExpressionAST* ast) -> ExpressionResult;
  auto operator()(AlignofExpressionAST* ast) -> ExpressionResult;
  auto operator()(NoexceptExpressionAST* ast) -> ExpressionResult;
  auto operator()(NewExpressionAST* ast) -> ExpressionResult;
  auto operator()(DeleteExpressionAST* ast) -> ExpressionResult;
  auto operator()(CastExpressionAST* ast) -> ExpressionResult;
  auto operator()(ImplicitCastExpressionAST* ast) -> ExpressionResult;
  auto operator()(ConstExpressionAST* ast) -> ExpressionResult;
  auto operator()(BinaryExpressionAST* ast) -> ExpressionResult;
  auto operator()(ThreeWayComparisonExpressionAST* ast) -> ExpressionResult;
  auto operator()(ConditionalExpressionAST* ast) -> ExpressionResult;
  auto operator()(YieldExpressionAST* ast) -> ExpressionResult;
  auto operator()(ThrowExpressionAST* ast) -> ExpressionResult;
  auto operator()(AssignmentExpressionAST* ast) -> ExpressionResult;
  auto operator()(TargetExpressionAST* ast) -> ExpressionResult;
  auto operator()(RightExpressionAST* ast) -> ExpressionResult;
  auto operator()(CompoundAssignmentExpressionAST* ast) -> ExpressionResult;
  auto emitAtomicCompoundAssignment(CompoundAssignmentExpressionAST* ast,
                                    ExpressionResult operand)
      -> ExpressionResult;
  auto operator()(PackExpansionExpressionAST* ast) -> ExpressionResult;
  auto operator()(DesignatedInitializerClauseAST* ast) -> ExpressionResult;
  auto operator()(TypeTraitExpressionAST* ast) -> ExpressionResult;
  auto operator()(ConditionExpressionAST* ast) -> ExpressionResult;
  auto operator()(EqualInitializerAST* ast) -> ExpressionResult;
  auto operator()(BracedInitListAST* ast) -> ExpressionResult;
  auto operator()(ParenInitializerAST* ast) -> ExpressionResult;

  auto emitUnaryOpNot(UnaryExpressionAST* ast) -> ExpressionResult;
  [[nodiscard]] auto emitVectorLaneTruth(SourceLocation loc, TokenKind op,
                                         const Type* vectorType,
                                         ir::ValueRef vector) -> ir::ValueRef;
  [[nodiscard]] auto emitVectorConditionMask(SourceLocation loc,
                                             const Type* vectorType,
                                             ir::ValueRef vector)
      -> ir::ValueRef;
  [[nodiscard]] auto emitVectorLogicalOp(BinaryExpressionAST* ast)
      -> ExpressionResult;
  [[nodiscard]] auto emitVectorConditional(ConditionalExpressionAST* ast)
      -> ExpressionResult;
  auto emitUnaryOpMinus(UnaryExpressionAST* ast) -> ExpressionResult;
  auto emitUnaryOpTilde(UnaryExpressionAST* ast) -> ExpressionResult;
  auto emitUnaryOpIncrDecr(UnaryExpressionAST* ast) -> ExpressionResult;
  auto emitUnaryOpIncrDecrFloat(UnaryExpressionAST* ast, ExpressionResult expr)
      -> ExpressionResult;
  auto emitUnaryOpIncrDecrIntegral(UnaryExpressionAST* ast,
                                   ExpressionResult expr) -> ExpressionResult;
  auto emitUnaryOpIncrDecrPointer(UnaryExpressionAST* ast,
                                  ExpressionResult expr) -> ExpressionResult;

  auto binaryExpression(SourceLocation opLoc, TokenKind op,
                        ir::TypeRef resultType, ExpressionAST* leftExpression,
                        ExpressionAST* rightExpression,
                        ExpressionResult leftExpressionResult,
                        ExpressionResult rightExpressionResult)
      -> ExpressionResult;

  auto emitBinaryArithmeticOp(SourceLocation loc, TokenKind op,
                              ir::TypeRef resultType, const Type* leftType,
                              ir::ValueRef left, ir::ValueRef right)
      -> ExpressionResult;
  auto emitBinaryArithmeticOpFloat(SourceLocation loc, TokenKind op,
                                   ir::TypeRef resultType, ir::ValueRef left,
                                   ir::ValueRef right) -> ExpressionResult;
  auto emitBinaryArithmeticOpIntegral(SourceLocation loc, TokenKind op,
                                      ir::TypeRef resultType,
                                      const Type* leftType, ir::ValueRef left,
                                      ir::ValueRef right) -> ExpressionResult;
  auto emitBinaryArithmeticOpPointer(SourceLocation loc, TokenKind op,
                                     const Type* leftType,
                                     const Type* rightType,
                                     ir::TypeRef resultType, ir::ValueRef left,
                                     ir::ValueRef right) -> ExpressionResult;

  auto emitBinaryShiftOp(SourceLocation loc, TokenKind op,
                         ir::TypeRef resultType, const Type* leftType,
                         ir::ValueRef left, ir::ValueRef right)
      -> ExpressionResult;

  auto emitBinaryComparisonOp(SourceLocation loc, TokenKind op,
                              ir::TypeRef resultType, const Type* leftType,
                              ir::ValueRef left, ir::ValueRef right)
      -> ExpressionResult;
  auto emitBinaryComparisonOpFloat(SourceLocation loc, TokenKind op,
                                   ir::TypeRef resultType, ir::ValueRef left,
                                   ir::ValueRef right) -> ExpressionResult;
  auto emitBinaryComparisonOpIntegral(SourceLocation loc, TokenKind op,
                                      ir::TypeRef resultType,
                                      const Type* leftType, ir::ValueRef left,
                                      ir::ValueRef right) -> ExpressionResult;
  auto emitBinaryComparisonOpPointer(SourceLocation loc, TokenKind op,
                                     ir::TypeRef resultType,
                                     const Type* leftType, ir::ValueRef left,
                                     ir::ValueRef right) -> ExpressionResult;
  auto emitBinaryComparisonOpMemberFunctionPointer(
      SourceLocation loc, TokenKind op,
      const MemberFunctionPointerType* pointerType, ir::ValueRef left,
      ir::ValueRef right) -> ExpressionResult;
  auto emitMemberFunctionPointerEquality(
      SourceLocation loc, const MemberFunctionPointerType* pointerType,
      ir::ValueRef left, ir::ValueRef right) -> ir::ValueRef;
  auto emitThreeWayComparison(ThreeWayComparisonExpressionAST* ast,
                              ExpressionResult left, ExpressionResult right)
      -> ExpressionResult;
  auto emitBinaryBitwiseOp(SourceLocation loc, TokenKind op,
                           ir::TypeRef resultType, ir::ValueRef left,
                           ir::ValueRef right) -> ExpressionResult;

  auto emitImplicitCast(ImplicitCastExpressionAST* ast) -> ExpressionResult;
  auto emitLValueToRValueConversion(ImplicitCastExpressionAST* ast)
      -> ExpressionResult;
  auto emitNumericConversion(ImplicitCastExpressionAST* ast)
      -> ExpressionResult;
  auto emitPointerConversion(ImplicitCastExpressionAST* ast)
      -> ExpressionResult;

  auto emitVectorSplat(ImplicitCastExpressionAST* ast) -> ExpressionResult;

  auto emitVectorConversion(ImplicitCastExpressionAST* ast) -> ExpressionResult;
  auto emitBaseToDerivedConversion(ImplicitCastExpressionAST* ast)
      -> ExpressionResult;
  auto emitDerivedToBaseConversion(ImplicitCastExpressionAST* ast)
      -> ExpressionResult;
  auto emitUserDefinedConversion(ImplicitCastExpressionAST* ast)
      -> ExpressionResult;

  auto emitPointerToMemberConversion(ImplicitCastExpressionAST* ast)
      -> ExpressionResult;

  auto emitBuiltinCall(CallExpressionAST* ast, BuiltinFunctionKind builtinKind)
      -> ExpressionResult;

  auto codegenBuiltinDispatch(CallExpressionAST* ast,
                              BuiltinFunctionKind builtinKind)
      -> std::optional<ExpressionResult>;

  auto emitArithmeticConversion(SourceLocation loc, ir::ValueRef value,
                                const Type* sourceType, const Type* targetType)
      -> ir::ValueRef;

  auto emitElementConversion(SourceLocation loc, ir::ValueRef value,
                             const Type* sourceType, const Type* targetType,
                             ir::TypeRef sourceScalar, ir::TypeRef resultType)
      -> ir::ValueRef;

  auto emitVectorBooleanConversion(SourceLocation loc, ir::ValueRef value,
                                   const Type* sourceType) -> ir::ValueRef;

  auto emitComplexPart(SourceLocation loc, ir::ValueRef value,
                       const ComplexType* complexType, std::int64_t position)
      -> ir::ValueRef;

  auto makeComplexValue(SourceLocation loc, const ComplexType* complexType,
                        ir::ValueRef real, ir::ValueRef imag) -> ir::ValueRef;

  auto emitComplexOperand(SourceLocation loc, ir::ValueRef value,
                          const Type* sourceType, const ComplexType* targetType)
      -> ir::ValueRef;

  auto emitComplexConversion(ImplicitCastExpressionAST* ast)
      -> ExpressionResult;

  auto emitComplexToBoolean(ImplicitCastExpressionAST* ast) -> ExpressionResult;

  auto emitAtomicLoad(SourceLocation loc, const Type* valueType,
                      ir::ValueRef address, bool isVolatile) -> ir::ValueRef;

  void emitAtomicStore(SourceLocation loc, ir::ValueRef address,
                       ir::ValueRef value, bool isVolatile);

  [[nodiscard]] auto atomicOperation(TokenKind binaryOp, const Type* objectType,
                                     const Type* operationType)
      -> std::optional<ir::AtomicOperation>;

  [[nodiscard]] auto emitAtomicPointerStep(
      SourceLocation loc, TokenKind binaryOp, const Type* pointerType,
      const Type* stepType, ir::ValueRef address, ir::ValueRef step,
      bool isVolatile, AtomicResult result) -> ir::ValueRef;

  auto emitAtomicIncrDecr(SourceLocation loc, TokenKind op,
                          const Type* atomicType, ir::ValueRef address,
                          bool postfix, bool isVolatile) -> ExpressionResult;

  auto emitRealImag(UnaryExpressionAST* ast) -> ExpressionResult;

  struct ComplexOperand {
    ir::ValueRef real;
    ir::ValueRef imag;
  };

  [[nodiscard]] auto complexOperand(SourceLocation loc, const Type* type,
                                    ir::ValueRef value) -> ComplexOperand;

  [[nodiscard]] auto emitComplexOperation(SourceLocation loc, TokenKind op,
                                          ExpressionAST* leftExpression,
                                          ExpressionAST* rightExpression,
                                          ir::ValueRef left, ir::ValueRef right)
      -> ExpressionResult;

  [[nodiscard]] auto emitComplexArithmeticOp(SourceLocation loc, TokenKind op,
                                             const ComplexType* complexType,
                                             const ComplexOperand& left,
                                             const ComplexOperand& right)
      -> ExpressionResult;

  [[nodiscard]] auto emitComplexProductRecovery(SourceLocation loc,
                                                const ComplexType* complexType,
                                                const ComplexOperand& left,
                                                const ComplexOperand& right,
                                                const ComplexOperand& product)
      -> ExpressionResult;

  [[nodiscard]] auto complexRuntimeCall(SourceLocation loc,
                                        std::string_view operation,
                                        const ComplexType* complexType,
                                        const ComplexOperand& left,
                                        const ComplexOperand& right)
      -> ir::ValueRef;

  [[nodiscard]] auto emitComplexEquality(SourceLocation loc, TokenKind op,
                                         const ComplexType* complexType,
                                         ComplexOperand left,
                                         ComplexOperand right)
      -> ExpressionResult;

  auto codegenBuiltinComplex(CallExpressionAST* ast) -> ExpressionResult;

  [[nodiscard]] auto emitImaginaryConstant(ExpressionAST* ast)
      -> ExpressionResult;
  auto codegenBuiltinHugeVal(CallExpressionAST* ast) -> ExpressionResult;
  auto codegenBuiltinHugeValf(CallExpressionAST* ast) -> ExpressionResult;
  auto codegenBuiltinHugeVall(CallExpressionAST* ast) -> ExpressionResult;
  auto codegenBuiltinNans(CallExpressionAST* ast) -> ExpressionResult;
  auto codegenBuiltinCFStringMakeConstantString(CallExpressionAST* ast)
      -> ExpressionResult;
  auto codegenBuiltinNansf(CallExpressionAST* ast) -> ExpressionResult;
  auto codegenBuiltinNansl(CallExpressionAST* ast) -> ExpressionResult;
  auto codegenBuiltinAlloca(CallExpressionAST* ast) -> ExpressionResult;
  auto codegenBuiltinBzero(CallExpressionAST* ast) -> ExpressionResult;
  auto codegenBuiltinAtomic(CallExpressionAST* ast) -> ExpressionResult;
  struct OverflowingResult {
    ir::ValueRef result;
    ir::ValueRef overflow;
  };

  [[nodiscard]] auto emitOverflowingOperation(
      SourceLocation loc, ArithmeticOverflowOperation operation,
      ir::ValueRef left, const Type* leftType, ir::ValueRef right,
      const Type* rightType, const Type* outputType)
      -> std::optional<OverflowingResult>;

  auto codegenBuiltinArithmeticOverflow(CallExpressionAST* ast)
      -> ExpressionResult;
  auto codegenBuiltinCarryArithmetic(CallExpressionAST* ast)
      -> ExpressionResult;
  auto codegenBuiltinFloatComparison(CallExpressionAST* ast)
      -> ExpressionResult;

  auto codegenBuiltinAddressof(CallExpressionAST* ast) -> ExpressionResult;
  [[nodiscard]] auto memberPointerDesignator(UnaryExpressionAST* ast)
      -> IdExpressionAST*;
  auto emitMemberPointerFormation(UnaryExpressionAST* ast)
      -> std::optional<ExpressionResult>;
  auto emitMemberFunctionPointerFormation(
      UnaryExpressionAST* ast, const MemberFunctionPointerType* pointerType)
      -> std::optional<ExpressionResult>;
  auto emitMemberPointerAccess(BinaryExpressionAST* ast) -> ExpressionResult;
  auto emitMemberFunctionPointerCall(CallExpressionAST* ast,
                                     BinaryExpressionAST* access)
      -> ExpressionResult;
  auto emitBlockCall(CallExpressionAST* ast, const BlockPointerType* blockType)
      -> ExpressionResult;
  auto codegenBuiltinAssumeDereferenceable(CallExpressionAST* ast)
      -> ExpressionResult;
  auto codegenBuiltinSaturatingArithmetic(CallExpressionAST* ast)
      -> ExpressionResult;
  auto codegenBuiltinAssume(CallExpressionAST* ast) -> ExpressionResult;
  auto codegenBuiltinAssumeAligned(CallExpressionAST* ast) -> ExpressionResult;
  auto codegenBuiltinVectorReduce(CallExpressionAST* ast) -> ExpressionResult;
  auto codegenBuiltinShuffleVector(CallExpressionAST* ast) -> ExpressionResult;
  auto emitDynamicShuffle(SourceLocation loc, const VectorType* vectorType,
                          ir::ValueRef vector, ir::ValueRef mask)
      -> ir::ValueRef;
  auto codegenBuiltinIsNan(CallExpressionAST* ast) -> ExpressionResult;
  auto codegenBuiltinIsInf(CallExpressionAST* ast) -> ExpressionResult;
  auto codegenBuiltinIsFinite(CallExpressionAST* ast) -> ExpressionResult;
  auto codegenBuiltinSignbit(CallExpressionAST* ast) -> ExpressionResult;
  [[nodiscard]] auto floatClassificationOperand(CallExpressionAST* ast)
      -> std::optional<std::pair<SourceLocation, ir::ValueRef>>;
  auto codegenBuiltinBitCount(CallExpressionAST* ast) -> ExpressionResult;

  auto emitClassConstruction(ExpressionAST* ast, SourceLocation loc,
                             const Type* classType,
                             List<ExpressionAST*>* argList,
                             FunctionSymbol* constructorSymbol = nullptr)
      -> ExpressionResult;
};

struct Codegen::NewInitializerVisitor {
  Codegen& gen;

  auto operator()(NewParenInitializerAST* ast) -> NewInitializerResult;
  auto operator()(NewBracedInitializerAST* ast) -> NewInitializerResult;
};

auto Codegen::expression(ExpressionAST* ast, ExpressionFormat format)
    -> ExpressionResult {
  if (!ast) return {};

  if (format == ExpressionFormat::kSideEffect) {
    switch (ast->kind()) {
      case ASTKind::IdExpression:
      case ASTKind::ThisExpression:
      case ASTKind::BoolLiteralExpression:
      case ASTKind::CharLiteralExpression:
      case ASTKind::IntLiteralExpression:
      case ASTKind::FloatLiteralExpression:
      case ASTKind::NullptrLiteralExpression:
      case ASTKind::StringLiteralExpression:
        return {};
      default:
        break;
    }
  }

  ir::ExpressionLocationGuard location{emitter_, ast};
  auto result = visit(ExpressionVisitor{*this, format}, ast);
  if (lifetimeExtension_) lifetimeExtension_->extend(ast, result.value);
  result.category = ast->valueCategory;
  result.type = ast->type;
  return result;
}

void Codegen::condition(ExpressionAST* ast, ir::BlockRef trueBlock,
                        ir::BlockRef falseBlock) {
  if (!ast) return;

  if (auto constant = ast_cast<ConstExpressionAST>(ast);
      constant && constant->constValue) {
    const auto& value = std::get<ConstInt>(*constant->constValue);
    emitConditionVariableInitialization(constant->expression);
    branch(ast->firstSourceLocation(), value.isZero() ? falseBlock : trueBlock);
    return;
  }

  if (auto nested = ast_cast<NestedExpressionAST>(ast)) {
    condition(nested->expression, trueBlock, falseBlock);
    return;
  }

  if (auto binop = ast_cast<BinaryExpressionAST>(ast);
      binop && !binop->symbol) {
    if (binop->op == TokenKind::T_AMP_AMP) {
      auto nextBlock = newBlock();
      condition(binop->leftExpression, nextBlock, falseBlock);
      emitter_.setInsertionBlock(nextBlock);
      auto conditionalEvaluation = ConditionalEvaluation{*this};
      condition(binop->rightExpression, trueBlock, falseBlock);
      return;
    }

    if (binop->op == TokenKind::T_BAR_BAR) {
      auto nextBlock = newBlock();
      condition(binop->leftExpression, trueBlock, nextBlock);
      emitter_.setInsertionBlock(nextBlock);
      auto conditionalEvaluation = ConditionalEvaluation{*this};
      condition(binop->rightExpression, trueBlock, falseBlock);
      return;
    }
  }

  auto value = expression(ast);

  emitter_.condBranch(ast->firstSourceLocation(), value.value, trueBlock,
                      falseBlock);
}

void Codegen::conditionWithCleanups(ExpressionAST* ast, ir::BlockRef trueBlock,
                                    ir::BlockRef falseBlock) {
  if (!ast) return;

  auto context = SourceContextGuard{options_.sourceObserver,
                                    SyntheticSourceContext::Condition};
  const auto outerDepth = cleanupStack_.size();
  const auto endLoc = lastTokenLocation(ast);

  auto trueCleanupBlock = newBlock();
  auto falseCleanupBlock = newBlock();

  pushFullExpressionCleanup();
  condition(ast, trueCleanupBlock, falseCleanupBlock);

  emitter_.setInsertionBlock(trueCleanupBlock);
  emitBranchWithCleanups(endLoc, trueBlock, outerDepth);

  emitter_.setInsertionBlock(falseCleanupBlock);
  emitBranchWithCleanups(endLoc, falseBlock, outerDepth);

  popCleanup(endLoc);
}

auto Codegen::newInitializer(NewInitializerAST* ast) -> NewInitializerResult {
  if (ast) return visit(NewInitializerVisitor{*this}, ast);
  return {};
}

auto Codegen::newPlacement(NewPlacementAST* ast) -> NewPlacementResult {
  if (!ast) return {};

  for (auto node : ListView{ast->expressionList}) {
    auto value = expression(node);
  }

  return {};
}

auto Codegen::ExpressionVisitor::operator()(CharLiteralExpressionAST* ast)
    -> ExpressionResult {
  if (ast->literalOperatorCall) {
    if (auto object = gen.emitIntoResultObject(ast, ast->literalOperatorCall))
      return {object};
    return gen.expression(ast->literalOperatorCall);
  }

  auto loc = ast->literalLoc;

  auto type = gen.convertType(ast->type);
  auto value = std::int64_t(ast->literal->charValue());
  auto op = gen.emitter_.constantInt(loc, type, value);

  return {op};
}

auto Codegen::ExpressionVisitor::operator()(BoolLiteralExpressionAST* ast)
    -> ExpressionResult {
  auto loc = ast->literalLoc;

  auto type = gen.convertType(ast->type);

  auto op = gen.emitter_.constantInt(loc, type, ast->isTrue ? 1 : 0);

  return {op};
}

auto Codegen::ExpressionVisitor::operator()(IntLiteralExpressionAST* ast)
    -> ExpressionResult {
  if (ast->literalOperatorCall) {
    if (auto object = gen.emitIntoResultObject(ast, ast->literalOperatorCall))
      return {object};
    return gen.expression(ast->literalOperatorCall);
  }

  if (ast->literal->components().hasComplexSuffix)
    return emitImaginaryConstant(ast);

  auto loc = ast->literalLoc;

  auto type = gen.convertType(ast->type);
  auto value = ast->literal->integerValue();

  auto op = gen.emitter_.constantInt(loc, type, value);

  return {op};
}

auto Codegen::ExpressionVisitor::operator()(FloatLiteralExpressionAST* ast)
    -> ExpressionResult {
  if (ast->literalOperatorCall) {
    if (auto object = gen.emitIntoResultObject(ast, ast->literalOperatorCall))
      return {object};
    return gen.expression(ast->literalOperatorCall);
  }

  if (ast->literal->components().hasComplexSuffix)
    return emitImaginaryConstant(ast);

  auto loc = ast->literalLoc;

  auto type = gen.convertType(ast->type);

  if (!gen.traits.is_floating_point(ast->type) ||
      type_cast<Float128Type>(gen.traits.remove_cv(ast->type))) {
    auto op =
        gen.emitTodoExpr(ast->firstSourceLocation(), "unsupported float type");
    return {op};
  }

  auto value =
      gen.getFloatAttr(ASTInterpreter{gen.unit_}.evaluate(ast), ast->type)
          .value();

  auto op = gen.emitter_.constantLiteral(loc, type, value);

  return {op};
}

auto Codegen::ExpressionVisitor::emitImaginaryConstant(ExpressionAST* ast)
    -> ExpressionResult {
  auto loc = ast->firstSourceLocation();
  auto value = ASTInterpreter{gen.unit_}.evaluate(ast);
  if (!value) return {gen.emitTodoExpr(loc, "imaginary constant")};
  return {gen.emitConstInitValue(loc, ast->type, *value)};
}

auto Codegen::ExpressionVisitor::operator()(NullptrLiteralExpressionAST* ast)
    -> ExpressionResult {
  auto loc = ast->literalLoc;
  auto resultType = gen.emitter_.pointerType(gen.emitter_.voidType());
  auto op = gen.emitter_.nullPointer(loc, resultType);
  return {op};
}

auto Codegen::ExpressionVisitor::operator()(StringLiteralExpressionAST* ast)
    -> ExpressionResult {
  auto type = gen.emitter_.pointerType(gen.convertType(ast->type));
  return {gen.emitStringLiteralAddress(ast->literalLoc, type, ast->literal)};
}

auto Codegen::ExpressionVisitor::operator()(
    UserDefinedStringLiteralExpressionAST* ast) -> ExpressionResult {
  if (ast->literalOperatorCall) {
    if (auto object = gen.emitIntoResultObject(ast, ast->literalOperatorCall))
      return {object};
    return gen.expression(ast->literalOperatorCall);
  }

  auto op =
      gen.emitTodoExpr(ast->firstSourceLocation(), to_string(ast->kind()));
  return {op};
}

auto Codegen::ExpressionVisitor::operator()(ObjectLiteralExpressionAST* ast)
    -> ExpressionResult {
  auto loc = ast->firstSourceLocation();
  auto type = ast->type;
  auto irType = gen.convertType(type);
  auto ptrType = gen.emitter_.pointerType(irType);
  auto allocaOp = gen.emitter_.allocate(loc, ptrType, gen.getAlignment(type));

  if (gen.traits.is_array(type) || gen.traits.is_vector(type)) {
    gen.arrayInit(allocaOp, type, ast->bracedInitList);
  } else if (gen.traits.is_class_or_union(type) && ast->bracedInitList) {
    ast->bracedInitList->type = type;
    gen.emitAggregateInit(allocaOp, type, ast->bracedInitList);
  } else if (ast->bracedInitList) {
    ExpressionAST* initExpr = nullptr;
    if (Initializer{ast->bracedInitList}.expressionList()) {
      initExpr = Initializer{ast->bracedInitList}.expressionList()->value;
    }
    if (initExpr) {
      auto initResult = gen.expression(initExpr);
      if (initResult.value) {
        gen.emitter_.store(loc, initResult.value, allocaOp,
                           gen.getAlignment(type));
      }
    } else {
      auto zero = gen.emitter_.constantZero(loc, irType);
      gen.emitter_.store(loc, zero, allocaOp, gen.getAlignment(type));
    }
  }

  return {allocaOp};
}

auto Codegen::ExpressionVisitor::operator()(ThisExpressionAST* ast)
    -> ExpressionResult {
  auto loc = ast->firstSourceLocation();

  if (auto thisClassType = unqualified_cast<ClassType>(
          gen.traits.get_element_type(gen.traits.remove_cv(ast->type)));
      thisClassType && thisClassType->symbol()) {
    auto thisClass = thisClassType->symbol()->resolvedDefinition();

    ClassSymbol* objectClass = nullptr;
    if (auto object = gen.loadEnclosingObject(loc, thisClass, objectClass);
        object) {
      return {gen.navigateToClass(loc, object, objectClass, thisClass)};
    }
  }

  auto ptrType = gen.convertType(ast->type);

  auto loadOp = gen.emitter_.load(loc, ptrType, gen.thisValue_,
                                  gen.getAlignment(ast->type));

  return {loadOp};
}

auto Codegen::ExpressionVisitor::operator()(PackIndexExpressionAST* ast)
    -> ExpressionResult {
  auto op =
      gen.emitTodoExpr(ast->firstSourceLocation(), to_string(ast->kind()));
  return {op};
}

auto Codegen::ExpressionVisitor::operator()(GenericSelectionExpressionAST* ast)
    -> ExpressionResult {
  auto selected = getGenericSelectionExpression(ast);

  if (!selected) {
    return {
        gen.emitTodoExpr(ast->firstSourceLocation(), to_string(ast->kind()))};
  }

  return gen.expression(selected);
}

auto Codegen::ExpressionVisitor::operator()(NestedStatementExpressionAST* ast)
    -> ExpressionResult {
  if (!ast->statement) {
    return {
        gen.emitTodoExpr(ast->firstSourceLocation(), to_string(ast->kind()))};
  }

  std::vector<StatementAST*> stmts;
  for (auto node : ListView{ast->statement->statementList})
    stmts.push_back(node);

  ExpressionStatementAST* lastExprStmt = nullptr;
  if (!stmts.empty() && !gen.traits.is_void(ast->type)) {
    if (auto last = ast_cast<ExpressionStatementAST>(stmts.back()))
      if (last->expression && last->expression->type) lastExprStmt = last;
  }

  const auto loc = ast->firstSourceLocation();
  const auto yieldsObject = lastExprStmt && gen.holdsClassValue(ast->type);
  auto object = yieldsObject ? gen.takeResultObject(ast) : ir::ValueRef{};
  auto subobject = object ? gen.resultObjectSubobject() : nullptr;
  const auto ownsTemporary = yieldsObject && !object;
  if (ownsTemporary) object = gen.newTemp(ast->type, loc);

  gen.pushCleanup();

  auto count = lastExprStmt ? stmts.size() - 1 : stmts.size();
  for (std::size_t i = 0; i < count; ++i) gen.statement(stmts[i]);

  auto result = object;
  if (lastExprStmt) {
    auto fullExpression =
        FullExpression{gen, lastExprStmt->lastSourceLocation()};
    if (yieldsObject) {
      (void)gen.emitPrvalueInto(object, ast->type, lastExprStmt->expression,
                                loc, subobject);
    } else {
      result =
          gen.expression(lastExprStmt->expression, ExpressionFormat::kValue)
              .value;
    }
  }

  gen.popCleanup(ast->statement->rbraceLoc);

  if (ownsTemporary) gen.addTemporaryCleanup(object, ast->type);
  if (result) return {result};
  return {};
}

auto Codegen::ExpressionVisitor::operator()(
    DefaultInitializerExpressionAST* ast) -> ExpressionResult {
  std::optional<CurrentObjectGuard> currentObject;
  if (gen.defaultInitializerObject_.thisValue)
    currentObject.emplace(gen, gen.defaultInitializerObject_);

  if (auto object = gen.emitIntoResultObject(ast, ast->expression))
    return {object};

  return gen.expression(ast->expression, format);
}

auto Codegen::ExpressionVisitor::operator()(NestedExpressionAST* ast)
    -> ExpressionResult {
  if (auto object = gen.takeResultObject(ast)) {
    (void)gen.emitPrvalueInto(object, ast->type, ast->expression,
                              ast->firstSourceLocation());
    return {object};
  }

  return gen.expression(ast->expression, format);
}

auto Codegen::ExpressionVisitor::operator()(IdExpressionAST* ast)
    -> ExpressionResult {
  if (auto alias = gen.uncapturedStructuredBindingAlias(ast->symbol))
    return gen.expression(alias->initializer(), format);

  if (auto var = symbol_cast<VariableSymbol>(ast->symbol)) {
    if (auto referent = gen.constantReferent(ast->firstSourceLocation(), var))
      return {referent};
    ir::ValueRef val;
    bool found = false;

    if (auto local = gen.findOrCreateLocal(var)) {
      val = local.value();
      found = true;
    } else if (auto global = gen.findOrCreateGlobal(var)) {
      auto loc = ast->firstSourceLocation();
      return {gen.globalObjectAddress(loc, var, *global)};
    }

    if (found) {
      return {gen.loadReferenceBinding(ast->firstSourceLocation(), var->type(),
                                       val)};
    }
  } else if (auto param = symbol_cast<ParameterSymbol>(ast->symbol)) {
    if (auto local = gen.findOrCreateLocal(ast->symbol)) {
      return {gen.loadReferenceBinding(ast->firstSourceLocation(),
                                       param->type(), local.value())};
    }
  } else if (auto field = symbol_cast<FieldSymbol>(ast->symbol)) {
    if (field->isStatic()) {
      if (auto address =
              gen.staticStorageAddress(ast->firstSourceLocation(), field))
        return {address};
    }

    if (!field->isStatic()) {
      auto access = emitFieldAddress(field, ast);
      if (!access) {
        return {gen.emitTodoExpr(ast->firstSourceLocation(),
                                 "could not access member through 'this'")};
      }
      auto [op, info] = *access;

      if (info.bitWidth > 0) {
        auto loc = ast->firstSourceLocation();
        const auto representation =
            gen.traits.integral_representation(field->type());
        const bool isSigned = representation && representation->isSigned;
        auto loadOp = gen.emitter_.loadBitfield(
            loc, gen.convertType(ast->type), op,
            bitfieldInfo(symbol_cast<ClassSymbol>(field->parent()), info),
            isSigned, gen.traits.is_volatile(ast->type));
        return {loadOp, ValueCategory::kPrValue,
                /*isRValueMaterialized=*/true};
      }

      if (gen.traits.is_reference(field->type())) {
        auto loc = ast->firstSourceLocation();
        auto type = gen.convertType(field->type());
        op = gen.emitter_.load(loc, type, op, gen.getAlignment(field->type()));
      }
      return {op};
    }
  } else if (auto enumerator = symbol_cast<EnumeratorSymbol>(ast->symbol)) {
    if (enumerator->value().has_value()) {
      if (auto val = std::get_if<ConstInt>(&enumerator->value().value())) {
        auto loc = ast->firstSourceLocation();
        auto type = gen.convertType(enumerator->type());
        auto op = gen.emitter_.constantInt(loc, type, val->toIntMax());
        return {op};
      }
    }
  }

  if (ast->symbol) {
    if (auto funcSymbol = symbol_cast<FunctionSymbol>(ast->symbol)) {
      auto funcOp = gen.findOrCreateFunction(funcSymbol);
      auto loc = ast->firstSourceLocation();
      auto type =
          gen.convertType(gen.control()->getPointerType(funcSymbol->type()));
      auto name = gen.functionName(funcOp);
      auto op = gen.emitter_.addressOfSymbol(loc, type, name);
      return {op};
    }

    auto op = gen.emitTodoExpr(
        ast->firstSourceLocation(),
        std::format("{}: did fail to generate MLIR code for symbol '{}'",
                    to_string(ast->kind()),
                    to_string(ast->symbol->type(), ast->symbol->name())));
    return {op};
  }

  auto name = get_name(control(), ast->unqualifiedId);

  auto op =
      gen.emitTodoExpr(ast->firstSourceLocation(),
                       std::format("{}: did fail to resolve name '{}'",
                                   to_string(ast->kind()), to_string(name)));

  return {op};
}

auto Codegen::ExpressionVisitor::operator()(LambdaExpressionAST* ast)
    -> ExpressionResult {
  if (auto classType = type_cast<ClassType>(ast->type)) {
    auto classSymbol = classType->symbol();
    auto closure = gen.takeResultObject(ast);
    const auto ownsTemporary = !closure;
    if (!closure) closure = gen.newTemp(classType, ast->firstSourceLocation());

    if (ast->constructorSymbol) {
      (void)gen.emitCtorCall(ast->firstSourceLocation(), ast->constructorSymbol,
                             closure, /*args=*/{},
                             /*completeObject=*/true);
    }

    {
      auto constructionScope =
          CleanupScopeGuard{gen, ast->lastSourceLocation()};
      for (auto captureNode : ListView{ast->captureList}) {
        auto initExpr = capture_initializer(captureNode);
        if (!initExpr) continue;
        gen.emitCaptureInit(classSymbol, closure, captureNode, initExpr);
      }
    }

    if (ownsTemporary) gen.addTemporaryCleanup(closure, classType);
    return {closure};
  }

  auto op =
      gen.emitTodoExpr(ast->firstSourceLocation(), to_string(ast->kind()));

  return {op};
}

auto Codegen::ExpressionVisitor::operator()(BlockLiteralExpressionAST* ast)
    -> ExpressionResult {
  auto block = ast->symbol;
  if (!block->capturedEntities().empty() || block->capturesThis()) {
    auto op =
        gen.emitTodoExpr(ast->firstSourceLocation(), to_string(ast->kind()));
    return {op};
  }
  return {gen.emitter_.addressOfSymbol(ast->caretLoc,
                                       gen.convertType(ast->type),
                                       gen.globalBlockLiteral(block))};
}

auto Codegen::ExpressionVisitor::operator()(FoldExpressionAST* ast)
    -> ExpressionResult {
  auto op =
      gen.emitTodoExpr(ast->firstSourceLocation(), to_string(ast->kind()));

  return {op};
}

auto Codegen::ExpressionVisitor::operator()(RightFoldExpressionAST* ast)
    -> ExpressionResult {
  auto op =
      gen.emitTodoExpr(ast->firstSourceLocation(), to_string(ast->kind()));

  return {op};
}

auto Codegen::ExpressionVisitor::operator()(LeftFoldExpressionAST* ast)
    -> ExpressionResult {
  auto op =
      gen.emitTodoExpr(ast->firstSourceLocation(), to_string(ast->kind()));

  return {op};
}

auto Codegen::ExpressionVisitor::operator()(RequiresExpressionAST* ast)
    -> ExpressionResult {
  auto loc = ast->firstSourceLocation();

  auto interp = ASTInterpreter{gen.unit_};
  if (auto value = interp.evaluate(ast)) {
    if (auto cst = gen.emitConstInitValue(loc, ast->type, *value)) return {cst};
  }

  return {gen.emitTodoExpr(ast->firstSourceLocation(), to_string(ast->kind()))};
}

auto Codegen::ExpressionVisitor::operator()(VaArgExpressionAST* ast)
    -> ExpressionResult {
  auto loc = ast->vaArgLoc;

  auto expressionResult = gen.expression(ast->expression);

  if (gen.control()->memoryLayout()->classValueAbiKind() ==
          ClassValueAbiKind::kAArch64 &&
      !gen.control()->memoryLayout()->isDarwin())
    return gen.emitAArch64VaArg(loc, expressionResult.value, ast->type);

  std::vector<ir::ValueRef> arguments;
  if (gen.traits.is_pointer(ast->expression->type) &&
      gen.traits.is_array(gen.control()->getBuiltinVaListType()) &&
      is_glvalue(ast->expression)) {
    expressionResult.value = gen.emitter_.load(
        loc, gen.convertType(ast->expression->type), expressionResult.value,
        gen.getAlignment(ast->expression->type));
  }
  if (gen.control()->memoryLayout()->classValueAbiKind() ==
      ClassValueAbiKind::kX86_64)
    return gen.emitX86VaArg(loc, expressionResult.value, ast->type);
  if (usesClassValueAbi(ast->type))
    return gen.emitPointerVaArg(loc, expressionResult.value, ast->type);
  arguments.push_back(expressionResult.value);

  std::vector<ir::TypeRef> resultTypes;
  if (ast->type && !gen.traits.is_void(ast->type)) {
    resultTypes.push_back(gen.convertType(ast->type));
  }

  auto op =
      gen.emitter_.builtinCall(loc, resultTypes, "__builtin_va_arg", arguments);

  return {op};
}

auto Codegen::ExpressionVisitor::operator()(SubscriptExpressionAST* ast)
    -> ExpressionResult {
  if (ast->symbol) {
    auto base = gen.expression(ast->baseExpression);
    std::vector<ExpressionResult> arguments;
    if (ast->symbol->hasExplicitObjectParameter()) arguments.push_back(base);
    for (auto argument : ListView{ast->expressionList})
      arguments.push_back(gen.expression(argument));
    if (ast->symbol->isImplicitObjectMemberFunction())
      return gen.emitCall(ast->lbracketLoc, ast->symbol, base, arguments,
                          ast->isVirtualDispatch, ast);
    return gen.emitCall(ast->lbracketLoc, ast->symbol, {}, arguments, false,
                        ast);
  }
  auto baseExpression = ast->baseExpression;
  auto indexExpression = ast->expressionList->value;

  const auto isSubscriptable = [&](const Type* type) {
    return gen.traits.is_pointer(type) || gen.traits.is_array(type) ||
           gen.traits.is_vector(type);
  };
  if (!isSubscriptable(baseExpression->type) &&
      isSubscriptable(indexExpression->type)) {
    std::swap(baseExpression, indexExpression);
  }

  auto baseExpressionResult = gen.expression(baseExpression);
  auto indexExpressionResult = gen.expression(indexExpression);

  auto loc = ast->firstSourceLocation();

  auto resultType = gen.convertType(gen.traits.add_pointer(ast->type));

  auto baseType = baseExpression->type;
  ir::ValueRef index = indexExpressionResult.value;

  if (unqualified_cast<VectorType>(baseType)) {
    auto vector = vectorValue(baseExpression, baseExpressionResult);
    auto element = gen.emitter_.vectorExtract(
        loc, gen.convertType(ast->type), vector, index,
        gen.traits.is_signed(indexExpression->type));
    return {element, ValueCategory::kPrValue, /*isRValueMaterialized=*/true};
  }

  index = gen.pointerIndex(loc, indexExpression->type, index);

  const Type* strideBaseType = nullptr;
  if (gen.traits.is_pointer(baseType))
    strideBaseType = gen.traits.get_element_type(baseType);
  else if (auto vla = type_cast<UnresolvedBoundedArrayType>(baseType))
    strideBaseType = vla->elementType();

  if (strideBaseType) {
    ir::ValueRef stride;
    const Type* cur = strideBaseType;
    while (auto vla = type_cast<UnresolvedBoundedArrayType>(cur)) {
      auto countResult = gen.expression(vla->size());
      auto countVal = countResult.value;
      if ((gen.emitter_.typeKind(gen.emitter_.typeOf(countVal)) ==
           ir::TypeKind::Pointer)) {
        auto valueType = gen.convertType(vla->size()->type);
        countVal = gen.emitter_.load(loc, valueType, countVal,
                                     gen.getAlignment(vla->size()->type));
      }
      if (gen.emitter_.typeOf(countVal) != gen.emitter_.typeOf(index))
        countVal =
            gen.emitter_.signExtend(loc, countVal, gen.emitter_.typeOf(index));
      stride = stride ? gen.emitter_.binaryOp(loc, ir::BinaryOp::MulInt, stride,
                                              countVal)
                      : countVal;
      cur = vla->elementType();
    }
    if (stride)
      index = gen.emitter_.binaryOp(loc, ir::BinaryOp::MulInt, index, stride);
  }

  if (gen.traits.is_pointer(baseType) ||
      type_cast<UnresolvedBoundedArrayType>(baseType)) {
    auto op = gen.emitter_.pointerAdd(loc, resultType,
                                      baseExpressionResult.value, index);
    return {op};
  }

  auto op = gen.emitter_.subscript(loc, resultType, baseExpressionResult.value,
                                   index);

  return {op};
}

auto Codegen::pointerOffset(SourceLocation loc, const Type* type,
                            ir::ValueRef index) -> ir::ValueRef {
  auto offsetType = pointerSizedIntType();
  const auto width = emitter_.scalarWidth(emitter_.typeOf(index));
  const auto offsetWidth = emitter_.scalarWidth(offsetType);
  if (width == offsetWidth) return index;
  if (width > offsetWidth) return emitter_.truncate(loc, index, offsetType);
  auto representation = traits.value_representation(type);
  if (representation && representation->isSigned)
    return emitter_.signExtend(loc, index, offsetType);
  return emitter_.zeroExtend(loc, index, offsetType);
}

auto Codegen::pointerIndex(SourceLocation loc, const Type* type,
                           ir::ValueRef index) -> ir::ValueRef {
  auto representation = traits.value_representation(type);
  if (!representation || representation->isSigned) return index;
  return pointerOffset(loc, type, index);
}

auto Codegen::builtinOperand(ExpressionAST* expression, ir::ValueRef value)
    -> ir::ValueRef {
  auto type = traits.remove_cvref(expression->type);
  if (!traits.is_class_or_union(type) || !is_prvalue(expression)) return value;
  return emitter_.load(expression->firstSourceLocation(), convertType(type),
                       value, getAlignment(type));
}

auto Codegen::ExpressionVisitor::emitBuiltinCall(
    CallExpressionAST* ast, BuiltinFunctionKind builtinKind)
    -> ExpressionResult {
  if (auto result = codegenBuiltinDispatch(ast, builtinKind)) {
    return *result;
  }

  auto loc = ast->lparenLoc;

  if (builtinKind == BuiltinFunctionKind::T___BUILTIN_UNREACHABLE) {
    gen.emitter_.unreachable(loc);
    return {};
  }

  if (builtinKind == BuiltinFunctionKind::T___BUILTIN_IS_CONSTANT_EVALUATED) {
    auto boolType = gen.convertType(control()->getBoolType());
    auto falseVal = gen.emitter_.constantInt(loc, boolType, 0);
    return {falseVal};
  }

  if (builtinKind == BuiltinFunctionKind::T___BUILTIN_CONSTANT_P) {
    auto intType = gen.convertType(control()->getIntType());
    int result = 0;
    auto args = ListView{ast->expressionList};
    auto it = args.begin();
    if (it != args.end()) {
      auto interp = ASTInterpreter{gen.unit_};
      result = interp.evaluate(*it).has_value() ? 1 : 0;
    }
    auto val = gen.emitter_.constantInt(loc, intType, result);
    return {val};
  }

  if (builtinKind == BuiltinFunctionKind::T___BUILTIN_EXPECT) {
    auto args = ListView{ast->expressionList};
    auto it = args.begin();
    if (it != args.end()) {
      return gen.expression(*it);
    }
    return {};
  }

  if (ast->constructorSymbol) {
    std::vector<ExpressionResult> callArgs;
    for (auto node : ListView{ast->expressionList})
      callArgs.push_back(gen.expression(node));
    return gen.emitCall(ast->lparenLoc, ast->constructorSymbol, {},
                        std::move(callArgs));
  }

  const auto& name = Token::spell(builtinKind);

  std::vector<ir::ValueRef> arguments;
  for (auto node : ListView{ast->expressionList}) {
    auto value = gen.expression(node);
    arguments.push_back(gen.builtinOperand(node, value.value));
  }

  std::vector<ir::TypeRef> resultTypes;
  if (ast->type && !gen.traits.is_void(ast->type)) {
    resultTypes.push_back(gen.convertType(ast->type));
  }

  auto op = gen.emitter_.builtinCall(loc, resultTypes, name, arguments);

  return {op};
}

auto Codegen::ExpressionVisitor::operator()(CallExpressionAST* ast)
    -> ExpressionResult {
  auto func = stripParentheses(ast->baseExpression);

  if (auto id = ast_cast<IdExpressionAST>(func)) {
    auto builtinKind = resolveBuiltinFunctionKind(id);
    if (builtinKind != BuiltinFunctionKind::T_NONE) {
      return emitBuiltinCall(ast, builtinKind);
    }
  }

  if (auto blockType =
          unqualified_cast<BlockPointerType>(ast->baseExpression->type))
    return emitBlockCall(ast, blockType);

  if (auto access = ast_cast<BinaryExpressionAST>(func);
      access && !access->symbol &&
      (access->op == TokenKind::T_DOT_STAR ||
       access->op == TokenKind::T_MINUS_GREATER_STAR)) {
    if (type_cast<MemberFunctionPointerType>(
            gen.traits.remove_cvref(access->rightExpression->type)))
      return emitMemberFunctionPointerCall(ast, access);
    return gen.expression(access, format);
  }

  auto id = ast_cast<IdExpressionAST>(func);
  auto member = ast_cast<MemberExpressionAST>(func);
  ExpressionResult thisValue;

  if (member && ast_cast<DestructorIdAST>(member->unqualifiedId) &&
      !symbol_cast<FunctionSymbol>(member->symbol)) {
    (void)gen.expression(member->baseExpression);
    return {};
  }

  FunctionSymbol* functionSymbol = nullptr;
  if (id) {
    if (auto classSym = symbol_cast<ClassSymbol>(id->symbol)) {
      return emitClassConstruction(ast, ast->lparenLoc, classSym->type(),
                                   ast->expressionList, ast->constructorSymbol);
    }
    if ((functionSymbol = symbol_cast<FunctionSymbol>(id->symbol))) {
      if (functionSymbol->isImplicitObjectMemberFunction()) {
        auto loc = ast->firstSourceLocation();
        auto classSymbol = symbol_cast<ClassSymbol>(functionSymbol->parent());

        ClassSymbol* currentClass = nullptr;
        auto loadedThis = gen.loadImplicitObject(id, classSymbol, currentClass);

        auto adjustedThis = gen.emitBaseClassAddress(loc, loadedThis,
                                                     currentClass, classSymbol);
        thisValue = {adjustedThis};
      }
    }

  } else if (member) {
    functionSymbol = symbol_cast<FunctionSymbol>(member->symbol);

    if (functionSymbol && !functionSymbol->hasExplicitObjectParameter()) {
      auto baseResult = gen.expression(member->baseExpression);

      if (functionSymbol->isImplicitObjectMemberFunction()) {
        thisValue = baseResult;

        if (auto targetClass =
                symbol_cast<ClassSymbol>(functionSymbol->parent())) {
          auto baseType = gen.traits.remove_cv(member->baseExpression->type);
          if (member->accessOp == TokenKind::T_MINUS_GREATER) {
            baseType =
                gen.traits.remove_cv(gen.traits.get_element_type(baseType));
          }
          if (auto fromClassType = type_cast<ClassType>(baseType)) {
            thisValue = {gen.emitBaseClassAddress(
                member->firstSourceLocation(), thisValue.value,
                fromClassType->symbol(), targetClass)};
          }
        }
      }
    }
  }

  const FunctionType* functionType = nullptr;
  ir::ValueRef calleeValue;

  if (functionSymbol) {
    functionType = type_cast<FunctionType>(functionSymbol->type());
  } else if (gen.traits.is_pointer(ast->baseExpression->type)) {
    calleeValue = gen.expression(ast->baseExpression).value;

    auto elementType = gen.traits.get_element_type(ast->baseExpression->type);
    functionType = type_cast<cxx::FunctionType>(elementType);
  }

  if (!functionType) {
    auto op =
        gen.emitTodoExpr(ast->firstSourceLocation(), "invalid function call");
    return {op};
  }

  std::vector<ExpressionResult> callArguments;
  for (auto node : ListView{ast->expressionList}) {
    callArguments.push_back(gen.expression(node));
  }

  const bool isVirtualCall =
      ast->isVirtualDispatch && functionSymbol && thisValue.value;

  return gen.emitCall(ast->lparenLoc, functionType, functionSymbol,
                      isVirtualCall, thisValue, std::move(callArguments),
                      gen.takeIndirectResultObject(ast, functionType),
                      calleeValue);
}

auto Codegen::ExpressionVisitor::operator()(TypeConstructionAST* ast)
    -> ExpressionResult {
  const Type* targetType = ast->type;

  if (!targetType) {
    return {
        gen.emitTodoExpr(ast->firstSourceLocation(), to_string(ast->kind()))};
  }

  auto loc = ast->firstSourceLocation();

  if (gen.traits.is_void(targetType)) {
    for (auto node : ListView{ast->expressionList}) {
      (void)gen.expression(node);
    }
    return {};
  }

  if (is_glvalue(ast) && ast->expressionList && !ast->expressionList->next) {
    return gen.expression(ast->expressionList->value);
  }

  if (gen.traits.is_class_or_union(targetType)) {
    if (ast->constructorSymbol) {
      return emitClassConstruction(ast, ast->firstSourceLocation(), targetType,
                                   ast->expressionList, ast->constructorSymbol);
    }

    auto object = gen.takeResultObject(ast);
    auto subobject = object ? gen.resultObjectSubobject() : nullptr;
    const bool ownsTemporary = !object;
    if (ownsTemporary) object = gen.newTemp(targetType, loc);

    if (auto prvalue =
            initializingPrvalue(gen.traits, targetType, ast->expressionList)) {
      (void)gen.emitPrvalueInto(object, targetType, prvalue, loc, subobject);
    } else {
      gen.emitAggregateInit(object, targetType, ast->expressionList, loc,
                            subobject);
    }

    if (ownsTemporary) gen.addTemporaryCleanup(object, targetType);
    return {object};
  }

  auto resultType = gen.convertType(targetType);

  const auto sourceLoc = ast->firstSourceLocation();
  const auto resultKind = gen.emitter_.typeKind(resultType);

  if (!ast->expressionList) {
    switch (resultKind) {
      case ir::TypeKind::Integer: {
        auto op = gen.emitter_.constantInt(loc, resultType, 0);
        return {op};
      }

      case ir::TypeKind::Floating:
      case ir::TypeKind::Vector: {
        auto op = gen.emitter_.constantZero(loc, resultType);
        return {op};
      }

      case ir::TypeKind::Pointer:
        return {gen.emitter_.nullPointer(loc, resultType)};

      default:
        break;
    }
    return {gen.emitTodoExpr(sourceLoc, to_string(ast->kind()))};
  }

  auto argResult = gen.expression(ast->expressionList->value);
  auto argType = gen.emitter_.typeOf(argResult.value);

  if (argType == resultType) return argResult;

  const auto argKind = gen.emitter_.typeKind(argType);

  if (argKind == ir::TypeKind::Integer &&
      resultKind == ir::TypeKind::Floating) {
    return {
        gen.emitter_.signedIntToFloat(sourceLoc, argResult.value, resultType)};
  }

  if (argKind == ir::TypeKind::Floating &&
      resultKind == ir::TypeKind::Integer) {
    return {
        gen.emitter_.floatToSignedInt(sourceLoc, argResult.value, resultType)};
  }

  if (argKind == ir::TypeKind::Floating &&
      resultKind == ir::TypeKind::Floating) {
    if (gen.emitter_.scalarWidth(argType) <
        gen.emitter_.scalarWidth(resultType))
      return {gen.emitter_.floatExtend(sourceLoc, argResult.value, resultType)};
    return {gen.emitter_.floatTruncate(sourceLoc, argResult.value, resultType)};
  }

  if (argKind == ir::TypeKind::Integer && resultKind == ir::TypeKind::Integer) {
    if (gen.emitter_.scalarWidth(argType) <
        gen.emitter_.scalarWidth(resultType))
      return {gen.emitter_.signExtend(sourceLoc, argResult.value, resultType)};
    return {gen.emitter_.truncate(sourceLoc, argResult.value, resultType)};
  }

  return argResult;
}

auto Codegen::ExpressionVisitor::operator()(BracedTypeConstructionAST* ast)
    -> ExpressionResult {
  const Type* targetType = ast->type;

  if (!targetType) {
    return {
        gen.emitTodoExpr(ast->firstSourceLocation(), to_string(ast->kind()))};
  }

  if (gen.traits.is_void(targetType)) {
    if (ast->bracedInitList) {
      for (auto node :
           ListView{Initializer{ast->bracedInitList}.expressionList()}) {
        (void)gen.expression(node);
      }
    }
    return {};
  }

  if (is_glvalue(ast)) return gen.expression(ast->initialization.expression);

  if (gen.traits.is_class_or_union(targetType)) {
    if (ast->constructorSymbol) {
      return emitClassConstruction(
          ast, ast->firstSourceLocation(), targetType,
          ast->initialization.expression
              ? Initializer{ast->initialization.expression}.expressionList()
              : gen.constructorArgumentList(ast->bracedInitList),
          ast->constructorSymbol);
    }

    return {gen.emitAggregateObject(ast, targetType, ast->bracedInitList,
                                    ast->firstSourceLocation())};
  }

  auto bracedInitListResult = gen.expression(ast->bracedInitList);
  return bracedInitListResult;
}

auto Codegen::ExpressionVisitor::operator()(SpliceMemberExpressionAST* ast)
    -> ExpressionResult {
  return gen.expression(ast->splice.expression, format);
}

static auto isReachableViaAnonymous(ClassSymbol* from, ClassSymbol* target)
    -> bool {
  if (from == target) return true;
  for (auto member : from->members()) {
    auto nested = symbol_cast<ClassSymbol>(member);
    if (!nested || nested->name()) continue;
    if (isReachableViaAnonymous(nested, target)) return true;
  }
  return false;
}

static auto isReachableFrom(ClassSymbol* from, ClassSymbol* target) -> bool {
  if (from == target) return true;
  if (isReachableViaAnonymous(from, target)) return true;
  for (auto b : from->baseClasses()) {
    auto bs = symbol_cast<ClassSymbol>(b->symbol());
    if (bs && isReachableFrom(bs, target)) return true;
  }
  return false;
}

auto Codegen::navigateToClass(SourceLocation loc, ir::ValueRef value,
                              ClassSymbol* from, ClassSymbol* to)
    -> ir::ValueRef {
  if (from == to) return value;

  auto fromLayout = from->layout();

  if (fromLayout) {
    for (auto member : from->members()) {
      auto nested = symbol_cast<ClassSymbol>(member);
      if (!nested || nested->name()) continue;
      if (!isReachableViaAnonymous(nested, to)) continue;

      FieldSymbol* anonField = nullptr;
      for (auto m : from->members()) {
        auto f = symbol_cast<FieldSymbol>(m);
        if (!f) continue;
        if (auto ct = type_cast<ClassType>(f->type())) {
          if (ct->symbol() == nested) {
            anonField = f;
            break;
          }
        }
      }
      if (!anonField) continue;

      auto anonInfo = fromLayout->getFieldInfo(anonField);
      if (!anonInfo) continue;

      auto op = memberAddress(loc, value, nested->type(), anonInfo->index);
      return navigateToClass(loc, op, nested, to);
    }
  }

  for (auto base : from->baseClasses()) {
    auto baseSym = symbol_cast<ClassSymbol>(base->symbol());
    if (!baseSym) continue;

    if (!isReachableFrom(baseSym, to)) continue;

    auto op = emitBaseClassAddress(loc, value, from, baseSym);
    return navigateToClass(loc, op, baseSym, to);
  }

  return value;
}

auto Codegen::ExpressionVisitor::emitFieldAddress(FieldSymbol* field,
                                                  IdExpressionAST* ast)
    -> std::optional<std::pair<ir::ValueRef, ClassLayout::MemberInfo>> {
  if (!field || field->isStatic()) return std::nullopt;

  auto classSymbol = symbol_cast<ClassSymbol>(field->parent());
  if (!classSymbol) return std::nullopt;

  auto layout = classSymbol->layout();
  if (!layout) return std::nullopt;

  auto fieldInfo = layout->getFieldInfo(field);
  if (!fieldInfo) return std::nullopt;

  auto loc = ast->firstSourceLocation();

  if (auto variable = classSymbol->anonymousVariable()) {
    ir::ValueRef address;
    if (auto local = gen.findOrCreateLocal(variable)) {
      address = *local;
    } else if (auto global = gen.findOrCreateGlobal(variable)) {
      address = gen.globalObjectAddress(loc, variable, *global);
    }
    if (!address) return std::nullopt;
    auto member = gen.fieldAddress(loc, address, field, *fieldInfo);
    return std::pair{member, *fieldInfo};
  }

  ClassSymbol* currentClass = nullptr;
  auto thisPtr = gen.loadImplicitObject(ast, classSymbol, currentClass);
  if (!thisPtr) return std::nullopt;

  auto adjustedThis =
      gen.navigateToClass(loc, thisPtr, currentClass, classSymbol);

  auto op = gen.fieldAddress(loc, adjustedThis, field, *fieldInfo);
  return std::pair{op, *fieldInfo};
}

auto Codegen::ExpressionVisitor::emitMemberAccess(MemberExpressionAST* ast)
    -> std::optional<std::pair<ir::ValueRef, ClassLayout::MemberInfo>> {
  if (auto field = symbol_cast<FieldSymbol>(ast->symbol);
      field && !field->isStatic()) {
    auto baseExpressionResult = gen.expression(ast->baseExpression);

    auto baseType = gen.traits.remove_cv(ast->baseExpression->type);

    if (ast->accessOp == TokenKind::T_MINUS_GREATER) {
      baseType = gen.traits.remove_cv(gen.traits.get_element_type(baseType));
    }

    if (!(gen.emitter_.typeKind(gen.emitter_.typeOf(
              baseExpressionResult.value)) == ir::TypeKind::Pointer)) {
      auto tempLoc = ast->baseExpression->firstSourceLocation();
      auto temp =
          gen.newTemp(baseType, ast->baseExpression->firstSourceLocation());
      gen.emitter_.store(tempLoc, baseExpressionResult.value, temp,
                         gen.getAlignment(baseType));
      baseExpressionResult = {temp};
    }

    auto classType = unqualified_cast<ClassType>(baseType);

    if (!classType) {
      (void)gen.emitTodoExpr(
          ast->firstSourceLocation(),
          std::format("base not class type '{}'", to_string(baseType)));
      return std::nullopt;
    }

    auto startClass = classType->symbol();
    auto fieldClass = symbol_cast<ClassSymbol>(field->parent());

    if (startClass != fieldClass) {
      auto loc = ast->firstSourceLocation();
      baseExpressionResult.value = gen.navigateToClass(
          loc, baseExpressionResult.value, startClass, fieldClass);
    }

    auto layout = fieldClass->layout();
    if (!layout) {
      (void)gen.emitTodoExpr(ast->firstSourceLocation(),
                             "class layout not computed");
      return std::nullopt;
    }

    auto fieldInfo = layout->getFieldInfo(field);
    if (!fieldInfo) {
      (void)gen.emitTodoExpr(ast->firstSourceLocation(),
                             "field not found in layout");
      return std::nullopt;
    }

    auto loc = ast->firstSourceLocation();
    auto op =
        gen.fieldAddress(loc, baseExpressionResult.value, field, *fieldInfo);
    return std::pair{op, *fieldInfo};
  }
  return std::nullopt;
}

auto Codegen::ExpressionVisitor::emitBitFieldAccess(ExpressionAST* ast)
    -> std::optional<Codegen::BitFieldAccess> {
  ast = stripParentheses(ast);
  auto idExpr = ast_cast<IdExpressionAST>(ast);
  auto member = ast_cast<MemberExpressionAST>(ast);
  if (!idExpr && !member) return std::nullopt;

  if (idExpr) {
    if (auto alias = gen.uncapturedStructuredBindingAlias(idExpr->symbol))
      return emitBitFieldAccess(alias->initializer());
  }

  auto field =
      symbol_cast<FieldSymbol>(idExpr ? idExpr->symbol : member->symbol);
  if (!field || field->isStatic() || !field->isBitField()) return std::nullopt;

  auto access =
      idExpr ? emitFieldAddress(field, idExpr) : emitMemberAccess(member);
  if (!access) return std::nullopt;

  return BitFieldAccess{access->first, access->second, field,
                        gen.traits.is_volatile(ast->type)};
}

auto Codegen::nonAddressableAccess(ExpressionAST* expression)
    -> std::optional<NonAddressableAccess> {
  auto designated =
      ExpressionVisitor{*this}.emitNonAddressableAccess(expression);
  if (!designated) return std::nullopt;
  return std::move(designated->access);
}

auto Codegen::loadNonAddressable(SourceLocation loc,
                                 const NonAddressableAccess& access,
                                 ir::TypeRef resultType) -> ir::ValueRef {
  return ExpressionVisitor{*this}.emitNonAddressableLoad(loc, access,
                                                         resultType);
}

void Codegen::storeNonAddressable(SourceLocation loc,
                                  const NonAddressableAccess& access,
                                  ir::ValueRef value) {
  (void)ExpressionVisitor{*this, ExpressionFormat::kSideEffect}
      .emitNonAddressableStore(loc, access, value);
}

auto Codegen::ExpressionVisitor::hasUndefinedOverflow(const Type* type) const
    -> bool {
  if (!gen.traits.is_integral(type)) return false;
  if (!gen.traits.is_signed(type)) return false;
  const auto promoted = gen.traits.promoted_integer_type(type);
  return gen.traits.is_same(promoted, gen.traits.remove_cv(type));
}

auto Codegen::ExpressionVisitor::integerOp(const Type* type,
                                           ir::BinaryOp op) const
    -> ir::BinaryOp {
  if (!hasUndefinedOverflow(type)) return op;
  switch (op) {
    case ir::BinaryOp::AddInt:
      return ir::BinaryOp::AddSignedInt;
    case ir::BinaryOp::SubInt:
      return ir::BinaryOp::SubSignedInt;
    case ir::BinaryOp::MulInt:
      return ir::BinaryOp::MulSignedInt;
    default:
      return op;
  }
}

auto Codegen::ExpressionVisitor::emitNonAddressableIncrDecr(
    SourceLocation loc, ExpressionAST* operand, TokenKind op, bool postfix)
    -> std::optional<NonAddressableResult> {
  auto designated = emitNonAddressableAccess(operand);
  if (!designated) return std::nullopt;

  auto resultType = gen.convertType(operand->type);
  auto oldValue = emitNonAddressableLoad(loc, designated->access, resultType);
  auto stored = emitNonAddressableStore(
      loc, designated->access,
      incrementedValue(loc, operand->type, op, oldValue));

  designated->value = postfix ? oldValue : stored;
  return designated;
}

auto Codegen::ExpressionVisitor::incrementedValue(SourceLocation loc,
                                                  const Type* type,
                                                  TokenKind op,
                                                  ir::ValueRef value)
    -> ir::ValueRef {
  auto valueType = gen.convertType(type);
  if (gen.traits.is_bool(type)) {
    auto one = gen.emitter_.constantInt(loc, valueType, 1);
    if (op == TokenKind::T_PLUS_PLUS) return one;
    return gen.emitter_.binaryOp(loc, ir::BinaryOp::XorInt, value, one);
  }
  const auto step = op == TokenKind::T_MINUS_MINUS ? -1 : 1;
  auto amount = stepValue(loc, type, step);
  if (gen.traits.is_floating_point(type))
    return gen.emitter_.binaryOp(loc, ir::BinaryOp::AddFloat, value, amount);
  return gen.emitter_.binaryOp(loc, integerOp(type, ir::BinaryOp::AddInt),
                               value, amount);
}

auto Codegen::ExpressionVisitor::stepValue(SourceLocation loc, const Type* type,
                                           int step) -> ir::ValueRef {
  auto valueType = gen.convertType(type);
  if (!gen.traits.is_floating_point(type))
    return gen.emitter_.constantInt(loc, valueType, step);
  return gen.emitter_.constantLiteral(
      loc, valueType,
      gen.getFloatAttr(ConstValue{static_cast<double>(step)}, type).value());
}

auto Codegen::ExpressionVisitor::vectorValue(ExpressionAST* expression,
                                             const ExpressionResult& result)
    -> ir::ValueRef {
  auto isAddress = gen.emitter_.typeKind(gen.emitter_.typeOf(result.value)) ==
                   ir::TypeKind::Pointer;
  if (result.isRValueMaterialized || !is_glvalue(expression) || !isAddress)
    return result.value;
  return gen.emitter_.load(expression->firstSourceLocation(),
                           gen.convertType(expression->type), result.value,
                           gen.lvalueAccess(expression));
}

auto Codegen::ExpressionVisitor::emitVectorElementAccess(ExpressionAST* ast)
    -> std::optional<VectorElementAccess> {
  ast = stripParentheses(ast);
  if (StandardConversion::nonAddressableDesignation(ast) !=
      NonAddressableDesignation::kVectorElement)
    return std::nullopt;
  if (auto member = ast_cast<MemberExpressionAST>(ast)) {
    auto access = vectorComponentAccess(member);
    if (!access) return std::nullopt;
    auto address = gen.expression(member->baseExpression).value;
    auto alignment = member->accessOp == TokenKind::T_MINUS_GREATER
                         ? gen.getAlignment(access->vectorType)
                         : gen.lvalueAlignment(member->baseExpression);
    return VectorElementAccess{
        .vectorAddress = address,
        .vectorType = access->vectorType,
        .access = gen.objectAccess(member->type, alignment),
        .lanes = std::move(access->components.lanes),
    };
  }
  auto subscript = ast_cast<SubscriptExpressionAST>(ast);
  if (!subscript) return std::nullopt;
  auto vector = subscript->baseExpression;
  auto index = subscript->expressionList->value;
  auto vectorAddress = gen.expression(vector).value;
  auto indexValue = gen.expression(index).value;
  return VectorElementAccess{
      .vectorAddress = vectorAddress,
      .vectorType = vector->type,
      .access = gen.objectAccess(ast->type, gen.lvalueAlignment(vector)),
      .lanes = DynamicLane{.index = indexValue, .indexType = index->type},
  };
}

auto Codegen::ExpressionVisitor::extractLanes(
    SourceLocation loc, ir::TypeRef resultType, const Type* vectorType,
    ir::ValueRef vector, const VectorLanes& lanes) -> ir::ValueRef {
  if (auto lane = std::get_if<DynamicLane>(&lanes))
    return gen.emitter_.vectorExtract(loc, resultType, vector, lane->index,
                                      gen.traits.is_signed(lane->indexType));
  const auto& constant = std::get<std::vector<std::int64_t>>(lanes);
  if (constant.size() == 1) {
    auto index = gen.emitter_.constantInt(loc, gen.emitter_.integerType(32),
                                          constant.front());
    return gen.emitter_.vectorExtract(loc, resultType, vector, index,
                                      /*indexIsSigned=*/false);
  }
  auto padding = gen.emitter_.constant(loc, gen.convertType(vectorType),
                                       ir::Initializer::undef());
  return gen.emitter_.vectorShuffle(loc, vector, padding, constant);
}

auto Codegen::ExpressionVisitor::insertLanes(
    SourceLocation loc, const Type* vectorType, ir::ValueRef vector,
    ir::ValueRef value, const VectorLanes& lanes) -> ir::ValueRef {
  if (auto lane = std::get_if<DynamicLane>(&lanes))
    return gen.emitter_.vectorInsert(loc, vector, value, lane->index,
                                     gen.traits.is_signed(lane->indexType));
  const auto& constant = std::get<std::vector<std::int64_t>>(lanes);
  const auto laneCount = static_cast<std::int64_t>(
      unqualified_cast<VectorType>(vectorType)->elementCount());
  auto indexType = gen.emitter_.integerType(32);
  auto laneType = gen.emitter_.elementType(gen.convertType(vectorType));
  for (std::size_t source = 0; source < constant.size(); ++source) {
    if (constant[source] >= laneCount) continue;
    auto element = value;
    if (constant.size() > 1) {
      auto position = gen.emitter_.constantInt(
          loc, indexType, static_cast<std::int64_t>(source));
      element = gen.emitter_.vectorExtract(loc, laneType, value, position,
                                           /*indexIsSigned=*/false);
    }
    auto target = gen.emitter_.constantInt(loc, indexType, constant[source]);
    vector = gen.emitter_.vectorInsert(loc, vector, element, target,
                                       /*indexIsSigned=*/false);
  }
  return vector;
}

auto Codegen::ExpressionVisitor::emitNonAddressableAccess(ExpressionAST* ast)
    -> std::optional<NonAddressableResult> {
  const auto designation = StandardConversion::nonAddressableDesignation(ast);
  if (designation == NonAddressableDesignation::kNone) return std::nullopt;
  ast = stripParentheses(ast);

  if (auto comma = ast_cast<BinaryExpressionAST>(ast)) {
    (void)gen.expression(comma->leftExpression, ExpressionFormat::kSideEffect);
    return emitNonAddressableAccess(comma->rightExpression);
  }

  if (auto assignment = ast_cast<AssignmentExpressionAST>(ast)) {
    auto value = gen.expression(assignment->rightExpression).value;
    auto designated = emitNonAddressableAccess(assignment->leftExpression);
    if (!designated) return std::nullopt;
    designated->value =
        emitNonAddressableStore(assignment->opLoc, designated->access, value);
    return designated;
  }

  if (auto compound = ast_cast<CompoundAssignmentExpressionAST>(ast)) {
    auto rightExpressionResult = gen.expression(compound->rightExpression);
    auto designated = emitNonAddressableAccess(compound->targetExpression);
    if (!designated) return std::nullopt;
    auto target = compound->targetExpression;
    auto targetValue = emitNonAddressableLoad(target->firstSourceLocation(),
                                              designated->access,
                                              gen.convertType(target->type));
    designated->value = emitNonAddressableStore(
        compound->opLoc, designated->access,
        compoundAssignedValue(compound, targetValue, rightExpressionResult));
    return designated;
  }

  if (auto unary = ast_cast<UnaryExpressionAST>(ast))
    return emitNonAddressableIncrDecr(unary->opLoc, unary->expression,
                                      unary->op, /*postfix=*/false);

  if (auto conditional = ast_cast<ConditionalExpressionAST>(ast))
    return emitConditionalDesignation(conditional);

  if (designation == NonAddressableDesignation::kBitField) {
    auto bitField = emitBitFieldAccess(ast);
    if (!bitField) return std::nullopt;
    return NonAddressableResult{.access = *bitField};
  }

  auto element = emitVectorElementAccess(ast);
  if (!element) return std::nullopt;
  return NonAddressableResult{.access = *element};
}

auto Codegen::ExpressionVisitor::emitConditionalDesignation(
    ConditionalExpressionAST* ast) -> std::optional<NonAddressableResult> {
  auto boolType = control()->getBoolType();
  auto conditional = std::make_shared<ConditionalAccess>();
  conditional->selector = gen.newTemp(boolType, ast->questionLoc);
  conditional->type = ast->type;

  auto trueBlock = gen.newBlock();
  auto falseBlock = gen.newBlock();
  auto endBlock = gen.newBlock();

  gen.condition(ast->condition, trueBlock, falseBlock);

  auto endLoc = lastTokenLocation(ast);

  auto emitArm =
      [&](ExpressionAST* arm, ir::BlockRef armBlock,
          std::int64_t selected) -> std::optional<NonAddressableAccess> {
    gen.emitter_.setInsertionBlock(armBlock);
    auto conditionalEvaluation = ConditionalEvaluation{gen};
    auto loc = arm->firstSourceLocation();

    gen.emitter_.store(
        loc, gen.emitter_.constantInt(loc, gen.convertType(boolType), selected),
        conditional->selector, gen.getAlignment(boolType));

    std::optional<NonAddressableAccess> access;
    if (auto designated = emitNonAddressableAccess(arm)) {
      access = std::move(designated->access);
    } else if (auto address = gen.expression(arm).value) {
      access =
          AddressAccess{.address = address, .access = gen.lvalueAccess(arm)};
    }

    if (access) {
      relocateAccessValues(
          *access, [&](ir::ValueRef& value, std::uint64_t alignment) {
            auto slot = gen.emitter_.allocate(
                loc, gen.emitter_.pointerType(gen.emitter_.typeOf(value)),
                alignment);
            gen.emitter_.store(loc, value, slot, alignment);
            value = slot;
          });
    }

    gen.branch(endLoc, endBlock);
    return access;
  };

  auto iftrue = emitArm(ast->iftrueExpression, trueBlock, 1);
  auto iffalse = emitArm(ast->iffalseExpression, falseBlock, 0);

  gen.emitter_.setInsertionBlock(endBlock);

  if (!iftrue || !iffalse) return std::nullopt;

  conditional->iftrue = std::move(*iftrue);
  conditional->iffalse = std::move(*iffalse);

  return NonAddressableResult{
      .access =
          std::shared_ptr<const ConditionalAccess>(std::move(conditional))};
}

void Codegen::ExpressionVisitor::relocateAccessValues(
    NonAddressableAccess& access,
    const std::function<void(ir::ValueRef&, std::uint64_t)>& relocate) {
  const auto pointerAlignment =
      gen.getAlignment(control()->getPointerType(control()->getVoidType()));

  if (auto bitField = std::get_if<BitFieldAccess>(&access))
    relocate(bitField->address, pointerAlignment);

  if (auto address = std::get_if<AddressAccess>(&access))
    relocate(address->address, pointerAlignment);

  if (auto element = std::get_if<VectorElementAccess>(&access)) {
    relocate(element->vectorAddress, pointerAlignment);
    if (auto lane = std::get_if<DynamicLane>(&element->lanes))
      relocate(lane->index, gen.getAlignment(lane->indexType));
  }
}

auto Codegen::ExpressionVisitor::emitThroughConditionalAccess(
    SourceLocation loc, const ConditionalAccess& conditional,
    const std::function<ir::ValueRef(const NonAddressableAccess&)>& operation)
    -> ir::ValueRef {
  auto boolType = control()->getBoolType();
  auto selected =
      gen.emitter_.load(loc, gen.convertType(boolType), conditional.selector,
                        gen.getAlignment(boolType));

  auto trueBlock = gen.newBlock();
  auto falseBlock = gen.newBlock();
  auto endBlock = gen.newBlock();

  gen.emitter_.condBranch(loc, selected, trueBlock, falseBlock);

  auto result = gen.newTemp(conditional.type, loc);
  const auto alignment = gen.getAlignment(conditional.type);
  ir::ValueRef produced;

  auto emitArm = [&](const NonAddressableAccess& arm, ir::BlockRef armBlock) {
    gen.emitter_.setInsertionBlock(armBlock);
    auto reloaded = arm;
    relocateAccessValues(
        reloaded, [&](ir::ValueRef& slot, std::uint64_t slotAlignment) {
          slot = gen.emitter_.load(
              loc, gen.emitter_.elementType(gen.emitter_.typeOf(slot)), slot,
              slotAlignment);
        });
    if (auto value = operation(reloaded)) {
      gen.emitter_.store(loc, value, result, alignment);
      produced = value;
    }
    gen.branch(loc, endBlock);
  };

  emitArm(conditional.iftrue, trueBlock);
  emitArm(conditional.iffalse, falseBlock);

  gen.emitter_.setInsertionBlock(endBlock);

  if (!produced) return {};
  return gen.emitter_.load(loc, gen.emitter_.typeOf(produced), result,
                           alignment);
}

auto Codegen::ExpressionVisitor::emitNonAddressableLoad(
    SourceLocation loc, const NonAddressableAccess& access,
    ir::TypeRef resultType) -> ir::ValueRef {
  if (auto bitField = std::get_if<BitFieldAccess>(&access))
    return emitBitFieldLoad(loc, *bitField, resultType);
  if (auto address = std::get_if<AddressAccess>(&access))
    return gen.emitter_.load(loc, resultType, address->address,
                             address->access);
  if (auto conditional =
          std::get_if<std::shared_ptr<const ConditionalAccess>>(&access))
    return emitThroughConditionalAccess(
        loc, **conditional, [&](const NonAddressableAccess& arm) {
          return emitNonAddressableLoad(loc, arm, resultType);
        });
  const auto& element = std::get<VectorElementAccess>(access);
  auto vector = gen.emitter_.load(loc, gen.convertType(element.vectorType),
                                  element.vectorAddress, element.access);
  return extractLanes(loc, resultType, element.vectorType, vector,
                      element.lanes);
}

auto Codegen::ExpressionVisitor::emitNonAddressableStore(
    SourceLocation loc, const NonAddressableAccess& access, ir::ValueRef value)
    -> ir::ValueRef {
  if (auto bitField = std::get_if<BitFieldAccess>(&access))
    return emitBitFieldStore(loc, *bitField, value);
  if (auto address = std::get_if<AddressAccess>(&access)) {
    gen.emitter_.store(loc, value, address->address, address->access);
    return value;
  }
  if (auto conditional =
          std::get_if<std::shared_ptr<const ConditionalAccess>>(&access))
    return emitThroughConditionalAccess(
        loc, **conditional, [&](const NonAddressableAccess& arm) {
          return emitNonAddressableStore(loc, arm, value);
        });
  const auto& element = std::get<VectorElementAccess>(access);
  auto vector = gen.emitter_.load(loc, gen.convertType(element.vectorType),
                                  element.vectorAddress, element.access);
  auto updated =
      insertLanes(loc, element.vectorType, vector, value, element.lanes);
  gen.emitter_.store(loc, updated, element.vectorAddress, element.access);
  if (format == ExpressionFormat::kSideEffect) return {};
  return value;
}

auto Codegen::ExpressionVisitor::emitBitFieldLoad(SourceLocation loc,
                                                  const BitFieldAccess& access,
                                                  ir::TypeRef resultType)
    -> ir::ValueRef {
  const auto representation =
      gen.traits.integral_representation(access.field->type());
  const bool isSigned = representation && representation->isSigned;
  return gen.emitter_.loadBitfield(
      loc, resultType, access.address,
      bitfieldInfo(symbol_cast<ClassSymbol>(access.field->parent()),
                   access.info),
      isSigned, access.isVolatile);
}

auto Codegen::ExpressionVisitor::emitBitFieldStore(SourceLocation loc,
                                                   const BitFieldAccess& access,
                                                   ir::ValueRef value)
    -> ir::ValueRef {
  gen.emitter_.storeBitfield(
      loc, value, access.address,
      bitfieldInfo(symbol_cast<ClassSymbol>(access.field->parent()),
                   access.info),
      access.isVolatile);

  if (format == ExpressionFormat::kSideEffect) return {};

  return emitBitFieldLoad(loc, access, gen.emitter_.typeOf(value));
}

auto Codegen::ExpressionVisitor::operator()(MemberExpressionAST* ast)
    -> ExpressionResult {
  if (auto access = vectorComponentAccess(ast)) {
    auto loc = ast->firstSourceLocation();
    auto base = gen.expression(ast->baseExpression);
    auto vector = ast->accessOp == TokenKind::T_MINUS_GREATER
                      ? gen.emitter_.load(
                            loc, gen.convertType(access->vectorType),
                            base.value, gen.getAlignment(access->vectorType))
                      : vectorValue(ast->baseExpression, base);
    auto value =
        extractLanes(loc, gen.convertType(ast->type), access->vectorType,
                     vector, VectorLanes{access->components.lanes});
    return {value, ValueCategory::kPrValue, /*isRValueMaterialized=*/true};
  }

  auto symbol = resolve_using_declaration(ast->symbol);

  if (auto field = symbol_cast<FieldSymbol>(symbol);
      field && field->isStatic()) {
    (void)gen.expression(ast->baseExpression, ExpressionFormat::kSideEffect);
    if (format == ExpressionFormat::kSideEffect) return {};
    if (auto address =
            gen.staticStorageAddress(ast->firstSourceLocation(), field))
      return {address};
  }

  if (auto function = symbol_cast<FunctionSymbol>(symbol);
      function && function->isStatic()) {
    (void)gen.expression(ast->baseExpression, ExpressionFormat::kSideEffect);
    auto loc = ast->firstSourceLocation();
    auto funcOp = gen.findOrCreateFunction(function);
    auto type =
        gen.convertType(gen.control()->getPointerType(function->type()));
    return {gen.emitter_.addressOfSymbol(loc, type, gen.functionName(funcOp))};
  }

  if (auto enumerator = symbol_cast<EnumeratorSymbol>(symbol)) {
    (void)gen.expression(ast->baseExpression, ExpressionFormat::kSideEffect);
    if (enumerator->value().has_value()) {
      if (auto val = std::get_if<ConstInt>(&enumerator->value().value())) {
        auto loc = ast->firstSourceLocation();
        auto type = gen.convertType(enumerator->type());
        auto op = gen.emitter_.constantInt(loc, type, val->toIntMax());
        return {op};
      }
    }
  }

  if (auto access = emitMemberAccess(ast)) {
    auto [op, info] = *access;

    if (info.bitWidth > 0) {
      auto loc = ast->firstSourceLocation();
      auto fieldSym = symbol_cast<FieldSymbol>(ast->symbol);
      const auto representation = gen.traits.integral_representation(
          fieldSym ? fieldSym->type() : nullptr);
      const bool isSigned = representation && representation->isSigned;
      auto loadOp = gen.emitter_.loadBitfield(
          loc, gen.convertType(ast->type), op,
          bitfieldInfo(symbol_cast<ClassSymbol>(fieldSym->parent()), info),
          isSigned, gen.traits.is_volatile(ast->type));
      return {loadOp, ValueCategory::kPrValue,
              /*isRValueMaterialized=*/true};
    }

    if (auto field = symbol_cast<FieldSymbol>(ast->symbol);
        field && gen.traits.is_reference(field->type())) {
      auto loc = ast->firstSourceLocation();
      auto type = gen.convertType(field->type());
      op = gen.emitter_.load(loc, type, op, gen.getAlignment(field->type()));
    }

    return {op};
  }

  auto op =
      gen.emitTodoExpr(ast->firstSourceLocation(), to_string(ast->kind()));

  return {op};
}

auto Codegen::ExpressionVisitor::operator()(PostIncrExpressionAST* ast)
    -> ExpressionResult {
  if (!ast->symbol) {
    if (auto designated = emitNonAddressableIncrDecr(
            ast->firstSourceLocation(), ast->baseExpression, ast->op,
            /*postfix=*/true))
      return {designated->value};
  }

  auto expressionResult = gen.expression(ast->baseExpression);

  if (ast->symbol) {
    auto loc = ast->opLoc;
    auto intTy = gen.emitter_.integerType(32);
    auto zeroOp = gen.emitter_.constantInt(loc, intTy, 0);
    if (ast->symbol->isImplicitObjectMemberFunction()) {
      return gen.emitCall(ast->opLoc, ast->symbol, expressionResult, {{zeroOp}},
                          ast->isVirtualDispatch, ast);
    } else {
      return gen.emitCall(ast->opLoc, ast->symbol, {},
                          {expressionResult, {zeroOp}}, false, ast);
    }
  }

  if (gen.traits.is_atomic(ast->baseExpression->type)) {
    return emitAtomicIncrDecr(ast->opLoc, ast->op, ast->baseExpression->type,
                              expressionResult.value, /*postfix=*/true,
                              gen.lvalueAccess(ast->baseExpression).isVolatile);
  }

  if (gen.traits.is_integral_or_unscoped_enum(ast->baseExpression->type) ||
      gen.traits.is_floating_point(ast->baseExpression->type)) {
    auto loc = ast->firstSourceLocation();
    auto valueType = gen.convertType(ast->baseExpression->type);
    auto loadOp = gen.emitter_.load(loc, valueType, expressionResult.value,
                                    gen.lvalueAccess(ast->baseExpression));
    auto addOp =
        incrementedValue(loc, ast->baseExpression->type, ast->op, loadOp);
    gen.emitter_.store(loc, addOp, expressionResult.value,
                       gen.lvalueAccess(ast->baseExpression));
    return {loadOp};
  }
  if (gen.traits.is_pointer(ast->baseExpression->type)) {
    auto loc = ast->firstSourceLocation();
    auto resultTy = gen.convertType(ast->baseExpression->type);
    auto loadOp = gen.emitter_.load(loc, resultTy, expressionResult.value,
                                    gen.lvalueAccess(ast->baseExpression));
    auto intTy = gen.emitter_.integerType(32);
    auto oneOp = gen.emitter_.constantInt(
        loc, intTy, ast->op == TokenKind::T_PLUS_PLUS ? 1 : -1);
    auto addOp = gen.emitter_.pointerAdd(loc, resultTy, loadOp, oneOp);
    gen.emitter_.store(loc, addOp, expressionResult.value,
                       gen.lvalueAccess(ast->baseExpression));
    return {loadOp};
  }

  auto op =
      gen.emitTodoExpr(ast->firstSourceLocation(), to_string(ast->kind()));

  return {op};
}

auto Codegen::ExpressionVisitor::operator()(CppCastExpressionAST* ast)
    -> ExpressionResult {
  if (gen.dynamicCastNeedsRuntimeCheck(ast)) {
    return {gen.emitDynamicCast(ast), ast->valueCategory};
  }
  if (auto object = gen.emitIntoResultObject(ast, ast->expression))
    return {object};
  auto expressionResult = gen.expression(ast->expression);
  return expressionResult;
}

auto Codegen::ExpressionVisitor::operator()(BuiltinBitCastExpressionAST* ast)
    -> ExpressionResult {
  auto source = gen.expression(ast->expression);
  if (!source.value) return source;
  auto loc = ast->firstSourceLocation();
  auto sourceType = gen.convertType(ast->expression->type);
  auto targetType = gen.convertType(ast->type);
  auto alignment = std::max(gen.getAlignment(ast->expression->type),
                            gen.getAlignment(ast->type));
  auto storage = gen.emitter_.allocate(
      loc, gen.emitter_.pointerType(sourceType), alignment);
  if (is_glvalue(ast->expression) ||
      (gen.traits.is_class_or_union(ast->expression->type) &&
       gen.emitter_.typeKind(gen.emitter_.typeOf(source.value)) ==
           ir::TypeKind::Pointer))
    source.value = gen.emitter_.load(loc, sourceType, source.value,
                                     gen.getAlignment(ast->expression->type));
  gen.emitter_.store(loc, source.value, storage, alignment);
  auto target =
      gen.emitter_.bitcast(loc, gen.emitter_.pointerType(targetType), storage);
  return {gen.emitter_.load(loc, targetType, target, alignment)};
}

auto Codegen::ExpressionVisitor::operator()(
    BuiltinConvertVectorExpressionAST* ast) -> ExpressionResult {
  auto source = gen.expression(ast->expression);
  if (!source.value) return source;

  auto loc = ast->firstSourceLocation();
  auto sourceVector = unqualified_cast<VectorType>(ast->expression->type);
  auto targetVector = unqualified_cast<VectorType>(ast->type);

  if (!sourceVector || !targetVector) {
    return {gen.emitTodoExpr(loc, "__builtin_convertvector requires vectors")};
  }

  auto sourceElement = sourceVector->elementType();
  auto targetElement = targetVector->elementType();

  if (gen.traits.is_bool(targetElement)) {
    return {emitVectorBooleanConversion(loc, source.value, sourceElement)};
  }

  auto resultType = gen.convertType(ast->type);
  auto sourceScalar = gen.convertType(sourceElement);
  return {emitElementConversion(loc, source.value, sourceElement, targetElement,
                                sourceScalar, resultType)};
}

auto Codegen::ExpressionVisitor::codegenBuiltinVectorReduce(
    CallExpressionAST* ast) -> ExpressionResult {
  auto idExpr = ast_cast<IdExpressionAST>(ast->baseExpression);
  auto name = std::string{Token::spell(resolveBuiltinFunctionKind(idExpr))};

  auto args = ListView{ast->expressionList};
  auto it = args.begin();
  if (it == args.end()) return {};

  auto operand = gen.expression(*it);
  if (!operand.value) return {};

  auto reduction = gen.emitter_.builtinCall(
      ast->firstSourceLocation(),
      std::vector<ir::TypeRef>{gen.convertType(ast->type)}, name,
      std::vector<ir::ValueRef>{operand.value});

  return {reduction};
}

auto Codegen::ExpressionVisitor::emitDynamicShuffle(
    SourceLocation loc, const VectorType* vectorType, ir::ValueRef vector,
    ir::ValueRef mask) -> ir::ValueRef {
  auto& emitter = gen.emitter_;
  auto irVectorType = gen.convertType(vectorType);
  auto elementType = gen.convertType(vectorType->elementType());
  const auto count = vectorType->elementCount();
  auto lanes = static_cast<std::int64_t>(std::bit_ceil(count) - 1);
  auto limit = emitter.vectorSplat(
      loc, irVectorType, emitter.constantInt(loc, elementType, lanes));
  auto indices = emitter.binaryOp(loc, ir::BinaryOp::AndInt, mask, limit);
  auto indexType = emitter.integerType(64);
  ir::ValueRef result = emitter.undef(loc, irVectorType);
  for (std::size_t lane = 0; lane < count; ++lane) {
    auto position =
        emitter.constantInt(loc, indexType, static_cast<std::int64_t>(lane));
    auto index =
        emitter.vectorExtract(loc, elementType, indices, position, false);
    auto element =
        emitter.vectorExtract(loc, elementType, vector, index, false);
    result = emitter.vectorInsert(loc, result, element, position, false);
  }
  return result;
}

auto Codegen::ExpressionVisitor::codegenBuiltinShuffleVector(
    CallExpressionAST* ast) -> ExpressionResult {
  std::vector<ExpressionAST*> arguments;
  for (auto argument : ListView{ast->expressionList})
    arguments.push_back(argument);
  if (arguments.size() < 2) return {};

  auto loc = ast->firstSourceLocation();
  auto first = gen.expression(arguments[0]);
  auto second = gen.expression(arguments[1]);
  if (!first.value || !second.value) return {};

  auto vectorType = unqualified_cast<VectorType>(arguments[0]->type);
  if (!vectorType) return {};

  if (arguments.size() == 2)
    return {emitDynamicShuffle(loc, vectorType, first.value, second.value)};

  std::vector<std::int64_t> mask;
  for (auto argument : arguments | std::views::drop(2)) {
    auto constant = ast_cast<ConstExpressionAST>(argument);
    auto value = constant && constant->constValue
                     ? std::get_if<ConstInt>(&*constant->constValue)
                     : nullptr;
    if (!value) return {gen.emitTodoExpr(loc, "shufflevector index")};
    mask.push_back(static_cast<std::int64_t>(value->toIntMax()));
  }
  return {gen.emitter_.vectorShuffle(loc, first.value, second.value, mask)};
}

auto Codegen::ExpressionVisitor::operator()(BuiltinOffsetofExpressionAST* ast)
    -> ExpressionResult {
  auto loc = ast->firstSourceLocation();

  auto interp = ASTInterpreter{gen.unit_};
  auto value = interp.evaluate(ast);
  auto offset = value ? interp.toUInt(*value) : std::nullopt;
  if (!offset) {
    return {gen.emitTodoExpr(loc, "__builtin_offsetof is not a constant")};
  }

  return {gen.emitter_.constantInt(loc, gen.convertType(ast->type), *offset)};
}

auto Codegen::ExpressionVisitor::operator()(TypeidExpressionAST* ast)
    -> ExpressionResult {
  return {gen.emitTypeid(ast), ValueCategory::kLValue};
}

auto Codegen::ExpressionVisitor::operator()(TypeidOfTypeExpressionAST* ast)
    -> ExpressionResult {
  auto loc = ast->firstSourceLocation();
  auto type = gen.traits.remove_reference(ast->typeId->type);
  return {gen.typeInfoAddress(loc, type), ValueCategory::kLValue};
}

auto Codegen::ExpressionVisitor::operator()(SpliceExpressionAST* ast)
    -> ExpressionResult {
  return gen.expression(ast->splice.expression, format);
}

auto Codegen::ExpressionVisitor::operator()(
    GlobalScopeReflectExpressionAST* ast) -> ExpressionResult {
  auto op =
      gen.emitTodoExpr(ast->firstSourceLocation(), to_string(ast->kind()));

  return {op};
}

auto Codegen::ExpressionVisitor::operator()(NamespaceReflectExpressionAST* ast)
    -> ExpressionResult {
  auto op =
      gen.emitTodoExpr(ast->firstSourceLocation(), to_string(ast->kind()));

  return {op};
}

auto Codegen::ExpressionVisitor::operator()(TypeIdReflectExpressionAST* ast)
    -> ExpressionResult {
  auto op =
      gen.emitTodoExpr(ast->firstSourceLocation(), to_string(ast->kind()));

  auto typeIdResult = gen.typeId(ast->typeId);

  return {op};
}

auto Codegen::ExpressionVisitor::operator()(ReflectExpressionAST* ast)
    -> ExpressionResult {
  auto op =
      gen.emitTodoExpr(ast->firstSourceLocation(), to_string(ast->kind()));

  return {op};
}

auto Codegen::ExpressionVisitor::emitRealImag(UnaryExpressionAST* ast)
    -> ExpressionResult {
  auto loc = ast->opLoc;
  const std::uint32_t index = ast->op == TokenKind::T___REAL__ ? 0 : 1;

  auto complexType = unqualified_cast<ComplexType>(ast->expression->type);

  if (!complexType) {
    if (index == 0) return gen.expression(ast->expression);
    (void)gen.expression(ast->expression);
    return {gen.emitter_.constantZero(loc, gen.convertType(ast->type))};
  }

  auto operand = gen.expression(ast->expression);
  if (!operand.value) return {};

  if (operand.category == ValueCategory::kLValue ||
      operand.category == ValueCategory::kXValue) {
    auto address = gen.memberAddress(loc, operand.value,
                                     complexType->elementType(), index);
    return {address, operand.category};
  }

  return {emitComplexPart(loc, operand.value, complexType, index)};
}

auto Codegen::ExpressionVisitor::emitVectorLaneTruth(SourceLocation loc,
                                                     TokenKind op,
                                                     const Type* vectorType,
                                                     ir::ValueRef vector)
    -> ir::ValueRef {
  auto vectorTypeRef = gen.convertType(vectorType);
  auto zero = gen.emitter_.constantZero(loc, vectorTypeRef);
  return emitBinaryComparisonOp(loc, op, vectorTypeRef,
                                gen.traits.get_element_type(vectorType), vector,
                                zero)
      .value;
}

auto Codegen::ExpressionVisitor::emitVectorConditionMask(SourceLocation loc,
                                                         const Type* vectorType,
                                                         ir::ValueRef vector)
    -> ir::ValueRef {
  auto condition = unqualified_cast<VectorType>(vectorType);
  if (gen.traits.is_bool(condition->elementType())) return vector;
  if (condition->vectorKind() == VectorKind::kGnu)
    return emitVectorLaneTruth(loc, TokenKind::T_EXCLAIM_EQUAL, vectorType,
                               vector);
  auto zero = gen.emitter_.constantZero(loc, gen.convertType(vectorType));
  return gen.emitter_.compareInt(loc, ir::IntPredicate::SignedLess, vector,
                                 zero);
}

auto Codegen::ExpressionVisitor::emitVectorLogicalOp(BinaryExpressionAST* ast)
    -> ExpressionResult {
  auto loc = ast->opLoc;
  auto left = gen.expression(ast->leftExpression);
  auto right = gen.expression(ast->rightExpression);
  auto leftMask = emitVectorLaneTruth(loc, TokenKind::T_EXCLAIM_EQUAL,
                                      ast->leftExpression->type, left.value);
  auto rightMask = emitVectorLaneTruth(loc, TokenKind::T_EXCLAIM_EQUAL,
                                       ast->rightExpression->type, right.value);
  auto op = ast->op == TokenKind::T_AMP_AMP ? ir::BinaryOp::AndInt
                                            : ir::BinaryOp::OrInt;
  auto mask = gen.emitter_.binaryOp(loc, op, leftMask, rightMask);
  return {gen.emitter_.signExtend(loc, mask, gen.convertType(ast->type))};
}

auto Codegen::ExpressionVisitor::emitVectorConditional(
    ConditionalExpressionAST* ast) -> ExpressionResult {
  auto condition = gen.expression(ast->condition);
  auto ifTrue = gen.expression(ast->iftrueExpression);
  auto ifFalse = gen.expression(ast->iffalseExpression);
  auto mask = emitVectorConditionMask(ast->questionLoc, ast->condition->type,
                                      condition.value);
  return {
      gen.emitter_.select(ast->questionLoc, mask, ifTrue.value, ifFalse.value)};
}

auto Codegen::ExpressionVisitor::emitUnaryOpNot(UnaryExpressionAST* ast)
    -> ExpressionResult {
  if (gen.traits.is_vector(ast->type)) {
    auto loc = ast->opLoc;
    auto operand = gen.expression(ast->expression);
    auto mask = emitVectorLaneTruth(loc, TokenKind::T_EQUAL_EQUAL,
                                    ast->expression->type, operand.value);
    return {gen.emitter_.signExtend(loc, mask, gen.convertType(ast->type))};
  }
  if (gen.traits.is_bool(ast->type)) {
    auto loc = ast->opLoc;
    auto expressionResult = gen.expression(ast->expression);
    auto resultType = gen.convertType(ast->type);
    auto c1 = gen.emitter_.constantInt(loc, resultType, 1);
    auto op = gen.emitter_.binaryOp(loc, ir::BinaryOp::XorInt,
                                    expressionResult.value, c1);
    return {op};
  }
  return {gen.emitTodoExpr(ast->firstSourceLocation(), to_string(ast->kind()))};
}

auto Codegen::ExpressionVisitor::emitUnaryOpMinus(UnaryExpressionAST* ast)
    -> ExpressionResult {
  auto expressionResult = gen.expression(ast->expression);
  auto resultType = gen.convertType(ast->type);
  auto loc = ast->opLoc;

  if (auto complexType = unqualified_cast<ComplexType>(ast->type)) {
    auto elementType = complexType->elementType();
    auto zero = gen.emitter_.constantZero(loc, gen.convertType(elementType));
    auto real = emitBinaryArithmeticOp(
        loc, TokenKind::T_MINUS, gen.convertType(elementType), elementType,
        zero, emitComplexPart(loc, expressionResult.value, complexType, 0));
    auto imag = emitBinaryArithmeticOp(
        loc, TokenKind::T_MINUS, gen.convertType(elementType), elementType,
        zero, emitComplexPart(loc, expressionResult.value, complexType, 1));
    if (!real.value || !imag.value) return {};
    return {makeComplexValue(loc, complexType, real.value, imag.value)};
  }

  auto scalarType = gen.traits.is_vector(ast->type)
                        ? gen.traits.get_element_type(ast->type)
                        : ast->type;

  if (gen.traits.is_floating_point(scalarType)) {
    auto op = gen.emitter_.negateFloat(loc, resultType, expressionResult.value);

    return {op};
  }

  if (gen.traits.is_integral_or_unscoped_enum(scalarType)) {
    auto zero = gen.emitter_.constantZero(loc, resultType);
    auto op =
        gen.emitter_.binaryOp(loc, integerOp(ast->type, ir::BinaryOp::SubInt),
                              zero, expressionResult.value);

    return {op};
  }

  return {gen.emitTodoExpr(ast->firstSourceLocation(), to_string(ast->kind()))};
}

auto Codegen::ExpressionVisitor::emitUnaryOpTilde(UnaryExpressionAST* ast)
    -> ExpressionResult {
  auto expressionResult = gen.expression(ast->expression);
  auto resultType = gen.convertType(ast->type);

  auto loc = ast->opLoc;

  if (auto complexType = unqualified_cast<ComplexType>(ast->type)) {
    auto elementType = complexType->elementType();
    auto zero = gen.emitter_.constantZero(loc, gen.convertType(elementType));
    auto imag = emitBinaryArithmeticOp(
        loc, TokenKind::T_MINUS, gen.convertType(elementType), elementType,
        zero, emitComplexPart(loc, expressionResult.value, complexType, 1));
    if (!imag.value) return {};
    return {makeComplexValue(
        loc, complexType,
        emitComplexPart(loc, expressionResult.value, complexType, 0),
        imag.value)};
  }
  auto allOnes =
      gen.traits.is_vector(ast->type)
          ? gen.emitter_.vectorSplat(
                loc, resultType,
                gen.emitter_.constantInt(
                    loc,
                    gen.convertType(gen.traits.get_element_type(ast->type)),
                    -1))
          : gen.emitter_.constantInt(loc, resultType, -1);
  auto op = gen.emitter_.binaryOp(loc, ir::BinaryOp::XorInt,
                                  expressionResult.value, allOnes);

  return {op};
}

auto Codegen::ExpressionVisitor::emitUnaryOpIncrDecrFloat(
    UnaryExpressionAST* ast, ExpressionResult expressionResult)
    -> ExpressionResult {
  auto loc = ast->opLoc;
  auto resultType = gen.convertType(ast->type);

  auto loadOp = gen.emitter_.load(loc, resultType, expressionResult.value,
                                  gen.lvalueAccess(ast->expression));
  auto addOp = incrementedValue(loc, ast->expression->type, ast->op, loadOp);

  gen.emitter_.store(loc, addOp, expressionResult.value,
                     gen.lvalueAccess(ast->expression));

  if (is_glvalue(ast)) {
    return expressionResult;
  }

  auto op = gen.emitter_.load(loc, resultType, expressionResult.value,
                              gen.lvalueAccess(ast->expression));

  return {op};
}

auto Codegen::ExpressionVisitor::emitUnaryOpIncrDecrIntegral(
    UnaryExpressionAST* ast, ExpressionResult expressionResult)
    -> ExpressionResult {
  auto loc = ast->opLoc;

  auto resultType = gen.convertType(ast->type);

  auto loadOp = gen.emitter_.load(loc, resultType, expressionResult.value,
                                  gen.lvalueAccess(ast->expression));
  auto addOp = incrementedValue(loc, ast->expression->type, ast->op, loadOp);

  gen.emitter_.store(loc, addOp, expressionResult.value,
                     gen.lvalueAccess(ast->expression));

  if (is_glvalue(ast)) {
    return expressionResult;
  }

  auto op = gen.emitter_.load(loc, resultType, expressionResult.value,
                              gen.lvalueAccess(ast->expression));

  return {op};
}

auto Codegen::ExpressionVisitor::emitUnaryOpIncrDecrPointer(
    UnaryExpressionAST* ast, ExpressionResult expressionResult)
    -> ExpressionResult {
  auto loc = ast->firstSourceLocation();
  auto intTy = gen.emitter_.integerType(32);
  auto one = gen.emitter_.constantInt(
      loc, intTy, ast->op == TokenKind::T_MINUS_MINUS ? -1 : 1);
  auto resultType = gen.convertType(ast->expression->type);
  auto loadOp = gen.emitter_.load(loc, resultType, expressionResult.value,
                                  gen.lvalueAccess(ast->expression));
  auto addOp = gen.emitter_.pointerAdd(loc, resultType, loadOp, one);
  gen.emitter_.store(loc, addOp, expressionResult.value,
                     gen.lvalueAccess(ast->expression));

  if (is_glvalue(ast)) {
    return expressionResult;
  }

  auto op = gen.emitter_.load(loc, resultType, expressionResult.value,
                              gen.lvalueAccess(ast->expression));
  return {op};
}

auto Codegen::ExpressionVisitor::emitUnaryOpIncrDecr(UnaryExpressionAST* ast)
    -> ExpressionResult {
  if (auto designated = emitNonAddressableAccess(ast))
    return {designated->value};

  auto expressionResult = gen.expression(ast->expression);

  if (ast->symbol) {
    if (ast->symbol->isImplicitObjectMemberFunction()) {
      return gen.emitCall(ast->opLoc, ast->symbol, expressionResult, {},
                          ast->isVirtualDispatch, ast);
    } else {
      return gen.emitCall(ast->opLoc, ast->symbol, {}, {expressionResult},
                          false, ast);
    }
  }

  if (gen.traits.is_atomic(ast->expression->type)) {
    return emitAtomicIncrDecr(ast->opLoc, ast->op, ast->expression->type,
                              expressionResult.value, /*postfix=*/false,
                              gen.lvalueAccess(ast->expression).isVolatile);
  }

  if (gen.traits.is_floating_point(ast->expression->type)) {
    return emitUnaryOpIncrDecrFloat(ast, expressionResult);
  }

  if (gen.traits.is_integral_or_unscoped_enum(ast->expression->type)) {
    return emitUnaryOpIncrDecrIntegral(ast, expressionResult);
  }

  if (gen.traits.is_pointer(ast->expression->type)) {
    return emitUnaryOpIncrDecrPointer(ast, expressionResult);
  }

  return {gen.emitTodoExpr(ast->firstSourceLocation(), to_string(ast->kind()))};
}

auto Codegen::ExpressionVisitor::operator()(LabelAddressExpressionAST* ast)
    -> ExpressionResult {
  auto loc = ast->firstSourceLocation();
  return {gen.emitter_.labelAddress(loc, gen.convertType(ast->type),
                                    ast->identifier->name(), gen.function_)};
}

auto Codegen::ExpressionVisitor::operator()(UnaryExpressionAST* ast)
    -> ExpressionResult {
  if (ast->op == TokenKind::T_MINUS_MINUS ||
      ast->op == TokenKind::T_PLUS_PLUS) {
    return emitUnaryOpIncrDecr(ast);
  }

  if (ast->symbol) {
    auto expressionResult = gen.expression(ast->expression);
    if (ast->symbol->isImplicitObjectMemberFunction()) {
      return gen.emitCall(ast->opLoc, ast->symbol, expressionResult, {},
                          ast->isVirtualDispatch, ast);
    } else {
      return gen.emitCall(ast->opLoc, ast->symbol, {}, {expressionResult},
                          false, ast);
    }
  }

  switch (ast->op) {
    case TokenKind::T_EXCLAIM:
      return emitUnaryOpNot(ast);

    case TokenKind::T___REAL__:
    case TokenKind::T___IMAG__:
      return emitRealImag(ast);

    case TokenKind::T_PLUS:
      return {gen.expression(ast->expression).value};

    case TokenKind::T_MINUS:
      return emitUnaryOpMinus(ast);

    case TokenKind::T_TILDE:
      return emitUnaryOpTilde(ast);

    case TokenKind::T_AMP:
      if (auto memberPointer = emitMemberPointerFormation(ast)) {
        return *memberPointer;
      }
      [[fallthrough]];

    case TokenKind::T_STAR:
      return {gen.expression(ast->expression).value};

    default:
      break;
  }

  return {gen.emitTodoExpr(ast->firstSourceLocation(), to_string(ast->kind()))};
}

auto Codegen::ExpressionVisitor::operator()(AwaitExpressionAST* ast)
    -> ExpressionResult {
  auto op =
      gen.emitTodoExpr(ast->firstSourceLocation(), to_string(ast->kind()));

  return {op};
}

auto Codegen::ExpressionVisitor::operator()(SizeofExpressionAST* ast)
    -> ExpressionResult {
  if (auto size = ast->value) {
    auto resultlType = gen.convertType(ast->type);
    auto loc = ast->firstSourceLocation();
    auto op = gen.emitter_.constantInt(loc, resultlType, size.value());
    return {op};
  }

  if (ast->expression && ast->expression->type) {
    auto loc = ast->firstSourceLocation();
    auto resultType = gen.convertType(ast->type);
    ir::ValueRef totalElements;
    const Type* cur = ast->expression->type;
    while (auto vla = type_cast<UnresolvedBoundedArrayType>(cur)) {
      auto countResult = gen.expression(vla->size());
      if (!countResult.value) break;
      auto countVal = countResult.value;
      if ((gen.emitter_.typeKind(gen.emitter_.typeOf(countVal)) ==
           ir::TypeKind::Pointer)) {
        auto valueType = gen.convertType(vla->size()->type);
        countVal = gen.emitter_.load(loc, valueType, countVal,
                                     gen.getAlignment(vla->size()->type));
      }
      if (gen.emitter_.typeOf(countVal) != resultType)
        countVal = gen.emitter_.signExtend(vla->size()->firstSourceLocation(),
                                           countVal, resultType);
      totalElements = totalElements
                          ? gen.emitter_.binaryOp(loc, ir::BinaryOp::MulInt,
                                                  totalElements, countVal)
                          : countVal;
      cur = vla->elementType();
    }
    if (totalElements) {
      auto leafSize = static_cast<int64_t>(
          gen.control()->memoryLayout()->sizeOf(cur).value_or(1));
      if (leafSize > 1) {
        auto leafConst = gen.emitter_.constantInt(loc, resultType, leafSize);
        totalElements = gen.emitter_.binaryOp(loc, ir::BinaryOp::MulInt,
                                              totalElements, leafConst);
      }
      return {totalElements};
    }
  }

  auto op =
      gen.emitTodoExpr(ast->firstSourceLocation(), to_string(ast->kind()));

  return {op};
}

auto Codegen::ExpressionVisitor::operator()(SizeofTypeExpressionAST* ast)
    -> ExpressionResult {
  if (auto size = ast->value) {
    auto resultlType = gen.convertType(ast->type);
    auto loc = ast->firstSourceLocation();
    auto op = gen.emitter_.constantInt(loc, resultlType, size.value());
    return {op};
  }

  auto typeIdType = ast->typeId ? ast->typeId->type : nullptr;
  if (typeIdType) {
    auto loc = ast->firstSourceLocation();
    auto resultType = gen.convertType(ast->type);
    ir::ValueRef totalElements;
    const Type* cur = typeIdType;
    while (auto vla = type_cast<UnresolvedBoundedArrayType>(cur)) {
      auto countResult = gen.expression(vla->size());
      if (!countResult.value) break;
      auto countVal = countResult.value;
      if ((gen.emitter_.typeKind(gen.emitter_.typeOf(countVal)) ==
           ir::TypeKind::Pointer)) {
        auto valueType = gen.convertType(vla->size()->type);
        countVal = gen.emitter_.load(loc, valueType, countVal,
                                     gen.getAlignment(vla->size()->type));
      }
      if (gen.emitter_.typeOf(countVal) != resultType)
        countVal = gen.emitter_.signExtend(vla->size()->firstSourceLocation(),
                                           countVal, resultType);
      totalElements = totalElements
                          ? gen.emitter_.binaryOp(loc, ir::BinaryOp::MulInt,
                                                  totalElements, countVal)
                          : countVal;
      cur = vla->elementType();
    }
    if (totalElements) {
      auto leafSize = static_cast<int64_t>(
          gen.control()->memoryLayout()->sizeOf(cur).value_or(1));
      if (leafSize > 1) {
        auto leafConst = gen.emitter_.constantInt(loc, resultType, leafSize);
        totalElements = gen.emitter_.binaryOp(loc, ir::BinaryOp::MulInt,
                                              totalElements, leafConst);
      }
      return {totalElements};
    }
  }

  auto op =
      gen.emitTodoExpr(ast->firstSourceLocation(), to_string(ast->kind()));

  return {op};
}

auto Codegen::ExpressionVisitor::operator()(SizeofPackExpressionAST* ast)
    -> ExpressionResult {
  auto op =
      gen.emitTodoExpr(ast->firstSourceLocation(), to_string(ast->kind()));

  return {op};
}

auto Codegen::ExpressionVisitor::operator()(AlignofTypeExpressionAST* ast)
    -> ExpressionResult {
  if (ast->typeId && ast->typeId->type) {
    auto alignment =
        gen.unit_->typeTraits().alignment_of(ast->typeId->type).value();

    auto resultlType = gen.convertType(ast->type);
    auto loc = ast->firstSourceLocation();
    auto op = gen.emitter_.constantInt(loc, resultlType, alignment);
    return {op};
  }

  auto op =
      gen.emitTodoExpr(ast->firstSourceLocation(), to_string(ast->kind()));

  return {op};
}

auto Codegen::ExpressionVisitor::operator()(AlignofExpressionAST* ast)
    -> ExpressionResult {
  if (ast->expression && ast->expression->type) {
    auto alignment =
        gen.unit_->typeTraits().alignment_of(ast->expression->type).value();
    auto resultlType = gen.convertType(ast->type);
    auto loc = ast->firstSourceLocation();
    auto op = gen.emitter_.constantInt(loc, resultlType, alignment);
    return {op};
  }

  auto op =
      gen.emitTodoExpr(ast->firstSourceLocation(), to_string(ast->kind()));

  return {op};
}

auto Codegen::ExpressionVisitor::operator()(NoexceptExpressionAST* ast)
    -> ExpressionResult {
  if (ast->value.has_value()) {
    auto resultType = gen.convertType(ast->type);
    auto loc = ast->firstSourceLocation();
    auto op = gen.emitter_.constantInt(loc, resultType, *ast->value ? 1 : 0);
    return {op};
  }
  return {gen.emitTodoExpr(ast->firstSourceLocation(), to_string(ast->kind()))};
}

auto Codegen::loadReferenceBinding(SourceLocation loc, const Type* type,
                                   ir::ValueRef value) -> ir::ValueRef {
  if (!traits.is_reference(type)) return value;
  return emitter_.load(loc, convertType(type), value, getAlignment(type));
}

auto Codegen::requiresZeroInitialization(const Type* type,
                                         FunctionSymbol* constructor) -> bool {
  return traits.requires_zero_initialization(type, constructor);
}

void Codegen::emitZeroInitialization(SourceLocation loc, ir::ValueRef address,
                                     const Type* type, Symbol* subobject) {
  if (!control()->memoryLayout()->sizeOf(type)) return;
  if (!is_potentially_overlapping_subobject(subobject)) {
    emitter_.zeroInitialize(loc, address, convertType(type));
    return;
  }
  if (auto storageSize = subobjectStorageSize(type, subobject))
    emitter_.memsetZero(loc, address, storageSize,
                        addressAlignment(address, type));
}

auto Codegen::arrayCookieSize() -> std::uint64_t {
  auto size = getSize(control()->getSizeType());
  if (control()->memoryLayout()->arrayCookieHasElementSize()) size *= 2;
  return size;
}

auto Codegen::arrayCookiePrefixSize(const Type* elementType,
                                    bool cookieRequired) -> std::uint64_t {
  if (!cookieRequired) return 0;
  return std::max(arrayCookieSize(), getAlignment(elementType));
}

auto Codegen::arrayCookieCountOffset(std::uint64_t prefixSize) const
    -> std::uint64_t {
  auto wordSize = control()->memoryLayout()->sizeOfSizeType();
  if (control()->memoryLayout()->arrayCookieHasElementSize()) return wordSize;
  return prefixSize - wordSize;
}

auto Codegen::arrayElementCount(SourceLocation loc, const Type* allocatedType,
                                ir::TypeRef countType) -> ir::ValueRef {
  std::uint64_t constantExtents = 1;
  ir::ValueRef runtimeExtent;

  for (auto type = traits.remove_cv(allocatedType); traits.is_array(type);) {
    if (auto bounded = type_cast<BoundedArrayType>(type)) {
      constantExtents *= bounded->size();
      type = traits.remove_cv(bounded->elementType());
      continue;
    }

    if (auto unresolved = type_cast<UnresolvedBoundedArrayType>(type)) {
      auto sizeResult = expression(unresolved->size());
      auto value = sizeResult.value;

      if (value &&
          emitter_.typeKind(emitter_.typeOf(value)) == ir::TypeKind::Pointer) {
        value = emitter_.load(loc, convertType(unresolved->size()->type), value,
                              getAlignment(unresolved->size()->type));
      }

      if (value && emitter_.typeOf(value) != countType) {
        const auto fromWidth = emitter_.scalarWidth(emitter_.typeOf(value));
        const auto toWidth = emitter_.scalarWidth(countType);
        value = fromWidth < toWidth ? emitter_.zeroExtend(loc, value, countType)
                                    : emitter_.truncate(loc, value, countType);
      }

      runtimeExtent = value;
      type = traits.remove_cv(unresolved->elementType());
      continue;
    }

    if (auto unbounded = type_cast<UnboundedArrayType>(type)) {
      type = traits.remove_cv(unbounded->elementType());
      continue;
    }

    break;
  }

  auto constantValue = emitter_.constantInt(
      loc, countType, static_cast<std::int64_t>(constantExtents));

  if (!runtimeExtent) return constantValue;
  if (constantExtents == 1) return runtimeExtent;

  return emitter_.binaryOp(loc, ir::BinaryOp::MulInt, runtimeExtent,
                           constantValue);
}

void Codegen::emitArrayLoop(SourceLocation loc, ir::ValueRef base,
                            const Type* elementType, ir::ValueRef count,
                            bool reverse,
                            const std::function<void(ir::ValueRef)>& body) {
  if (!base) return;
  auto elementPtrType = emitter_.rebindPointerType(emitter_.typeOf(base),
                                                   convertType(elementType));
  emitIndexLoop(loc, count, reverse, [&](ir::ValueRef index) {
    body(emitter_.pointerAdd(loc, elementPtrType, base, index));
  });
}

void Codegen::emitIndexLoop(SourceLocation loc, ir::ValueRef count,
                            bool reverse,
                            const std::function<void(ir::ValueRef)>& body) {
  if (!count) return;

  auto countType = emitter_.typeOf(count);
  auto countAlignment = getAlignment(control()->getSizeType());

  auto index =
      emitter_.allocate(loc, emitter_.pointerType(countType), countAlignment);

  emitter_.store(loc, reverse ? count : emitter_.constantZero(loc, countType),
                 index, countAlignment);

  auto conditionBlock = newBlock();
  auto bodyBlock = newBlock();
  auto endBlock = newBlock();

  branch(loc, conditionBlock);

  emitter_.setInsertionBlock(conditionBlock);
  auto position = emitter_.load(loc, countType, index, countAlignment);
  auto more =
      reverse ? emitter_.compareInt(loc, ir::IntPredicate::NotEqual, position,
                                    emitter_.constantZero(loc, countType))
              : emitter_.compareInt(loc, ir::IntPredicate::UnsignedLess,
                                    position, count);
  emitter_.condBranch(loc, more, bodyBlock, endBlock);

  emitter_.setInsertionBlock(bodyBlock);
  auto one = emitter_.constantInt(loc, countType, 1);
  auto elementIndex =
      reverse ? emitter_.binaryOp(loc, ir::BinaryOp::SubInt, position, one)
              : position;
  emitter_.store(
      loc,
      reverse ? elementIndex
              : emitter_.binaryOp(loc, ir::BinaryOp::AddInt, position, one),
      index, countAlignment);
  body(elementIndex);
  branch(loc, conditionBlock);

  emitter_.setInsertionBlock(endBlock);
}

auto Codegen::ExpressionVisitor::operator()(NewExpressionAST* ast)
    -> ExpressionResult {
  auto loc = ast->firstSourceLocation();
  auto allocatedType = ast->objectType;
  if (!allocatedType) {
    return {gen.emitTodoExpr(ast->firstSourceLocation(),
                             "new: missing objectType")};
  }

  const bool isArrayNew = gen.traits.is_array(allocatedType);

  auto objectType =
      isArrayNew ? gen.traits.remove_all_extents(allocatedType) : allocatedType;

  auto sizeTy = gen.convertType(control()->getSizeType());
  auto objectIrType = gen.convertType(objectType);
  auto ptrType = gen.emitter_.pointerType(objectIrType);

  const auto objectSize = gen.getSize(objectType);
  const auto prefixSize =
      gen.arrayCookiePrefixSize(objectType, ast->arrayCookieRequired);

  ir::ValueRef elementCount;
  ir::ValueRef sizeVal;

  if (isArrayNew) {
    elementCount = gen.arrayElementCount(loc, allocatedType, sizeTy);
    auto elementSize = gen.emitter_.constantInt(
        loc, sizeTy, static_cast<std::int64_t>(objectSize));
    sizeVal = gen.emitter_.binaryOp(loc, ir::BinaryOp::MulInt, elementCount,
                                    elementSize);
    if (prefixSize) {
      auto prefix = gen.emitter_.constantInt(
          loc, sizeTy, static_cast<std::int64_t>(prefixSize));
      sizeVal =
          gen.emitter_.binaryOp(loc, ir::BinaryOp::AddInt, sizeVal, prefix);
    }
  } else {
    sizeVal = gen.emitter_.constantInt(
        loc, sizeTy, static_cast<std::int64_t>(objectSize ? objectSize : 1));
  }

  if (!ast->symbol) {
    return {gen.emitTodoExpr(loc, "new: missing allocation function")};
  }

  std::vector<ExpressionResult> allocationArguments;
  allocationArguments.push_back({sizeVal});

  if (ast->hasAlignmentArgument) {
    const auto& parameterTypes =
        type_cast<FunctionType>(ast->symbol->type())->parameterTypes();
    auto alignment = gen.emitter_.constantInt(
        loc, gen.convertType(parameterTypes[1]),
        static_cast<std::int64_t>(gen.getAlignment(objectType)));
    allocationArguments.push_back({alignment});
  }

  for (auto node : ListView{
           ast->newPlacement ? ast->newPlacement->expressionList : nullptr})
    allocationArguments.push_back(gen.expression(node));

  auto allocation =
      gen.emitCall(ast->newLoc, ast->symbol, {}, allocationArguments).value;

  if (!allocation) return {};

  auto initializationScope = CleanupScopeGuard{gen, loc};
  if (ast->deallocationFunction && gen.unit_->config().exceptionsEnabled) {
    auto function = ast->deallocationFunction;
    auto functionType = type_cast<FunctionType>(function->type());
    auto functionAbi = gen.computeFunctionAbi(functionType, function);
    const auto& parameters = functionType->parameterTypes();
    std::vector<ExpressionResult> arguments{{allocation}};

    if (isPlacementAllocationFunction(gen.unit_, ast->symbol)) {
      arguments.insert(arguments.end(), allocationArguments.begin() + 1,
                       allocationArguments.end());
    } else {
      auto signature = deallocationSignatureOf(gen.unit_, function);
      if (signature->hasSize) arguments.push_back({sizeVal});
      if (signature->hasAlignment) {
        auto alignment = gen.emitter_.constantInt(
            loc, gen.convertType(parameters[arguments.size()]),
            static_cast<std::int64_t>(gen.getAlignment(objectType)));
        arguments.push_back({alignment});
      }
    }

    auto lowered =
        gen.lowerCallArguments(loc, functionType, functionAbi, arguments);
    auto variadicType =
        functionType->isVariadic()
            ? gen.variadicCalleeType(lowered.values, lowered.ellipsisCount, {})
            : ir::TypeRef{};
    lowered.values.erase(lowered.values.begin());
    gen.pushCleanupEntry(gen.cleanupStack_.back(),
                         {.address = allocation,
                          .destructor = {.function = function},
                          .additionalArguments = std::move(lowered.values),
                          .parameters = std::move(lowered.parameters),
                          .variadicCalleeType = variadicType,
                          .exceptionalOnly = true});
  }

  auto rawPtr = allocation;

  if (prefixSize) {
    auto byteType = gen.emitter_.integerType(8);
    auto bytePtrType = gen.emitter_.pointerType(byteType);
    auto base = gen.emitter_.bitcast(loc, bytePtrType, allocation);

    auto cookieOffset = gen.emitter_.constantInt(
        loc, sizeTy,
        static_cast<std::int64_t>(gen.arrayCookieCountOffset(prefixSize)));
    auto cookieAddress = gen.emitter_.bitcast(
        loc, gen.emitter_.pointerType(sizeTy),
        gen.emitter_.pointerAdd(loc, bytePtrType, base, cookieOffset));

    gen.emitter_.store(loc, elementCount, cookieAddress,
                       std::min(gen.getAlignment(objectType),
                                gen.getAlignment(control()->getSizeType())));

    if (control()->memoryLayout()->arrayCookieHasElementSize()) {
      auto sizeOffset = gen.emitter_.constantInt(loc, sizeTy, 0);
      auto sizeAddress = gen.emitter_.bitcast(
          loc, gen.emitter_.pointerType(sizeTy),
          gen.emitter_.pointerAdd(loc, bytePtrType, base, sizeOffset));
      gen.emitter_.store(
          loc,
          gen.emitter_.constantInt(loc, sizeTy,
                                   static_cast<std::int64_t>(objectSize)),
          sizeAddress,
          std::min(gen.getAlignment(objectType),
                   gen.getAlignment(control()->getSizeType())));
    }

    auto prefix = gen.emitter_.constantInt(
        loc, sizeTy, static_cast<std::int64_t>(prefixSize));
    rawPtr = gen.emitter_.pointerAdd(loc, bytePtrType, base, prefix);
  }

  rawPtr = gen.emitter_.bitcast(loc, ptrType, rawPtr);

  List<ExpressionAST*>* constructorInitializers =
      ast->constructorSymbol ? Initializer{ast->newInitalizer}.expressionList()
                             : nullptr;

  const bool valueInitialized = ast->newInitalizer && !constructorInitializers;

  if (isArrayNew) {
    if (ast->constructorSymbol) {
      const bool zeroFirst =
          valueInitialized &&
          gen.requiresZeroInitialization(objectType, ast->constructorSymbol);

      auto shape = gen.classSubobjectShape(objectType);
      auto initializedCount =
          shape ? gen.beginConstructionRange(loc, rawPtr, *shape, true)
                : ir::ValueRef{};

      gen.emitArrayLoop(
          loc, rawPtr, objectType, elementCount,
          /*reverse=*/false, [&](ir::ValueRef element) {
            auto fullExpression = FullExpression{gen, loc};
            std::vector<ExpressionResult> ctorArgs;
            for (auto node : ListView{constructorInitializers})
              ctorArgs.push_back(gen.expression(node));
            if (zeroFirst) gen.emitZeroInitialization(loc, element, objectType);
            (void)gen.emitCtorCall(loc, ast->constructorSymbol, element,
                                   ctorArgs,
                                   /*completeObject=*/true);
            gen.advanceArrayConstruction(loc, initializedCount, objectType);
          });
      return {rawPtr};
    }

    if (auto braced = ast_cast<NewBracedInitializerAST>(ast->newInitalizer);
        braced && braced->bracedInitList) {
      gen.emitAggregateInit(rawPtr, allocatedType, braced->bracedInitList,
                            elementCount);
      return {rawPtr};
    }

    if (auto single = Initializer{ast->newInitalizer}.singleExpression()) {
      gen.arrayInit(rawPtr, allocatedType, single, elementCount);
      return {rawPtr};
    }

    if (ast->newInitalizer && objectSize) {
      gen.emitArrayLoop(loc, rawPtr, objectType, elementCount,
                        /*reverse=*/false, [&](ir::ValueRef element) {
                          gen.emitter_.zeroInitialize(
                              loc, element, gen.convertType(objectType));
                        });
    }

    return {rawPtr};
  }

  if (ast->constructorSymbol) {
    std::vector<ExpressionResult> ctorArgs;
    for (auto node : ListView{constructorInitializers})
      ctorArgs.push_back(gen.expression(node));
    if (valueInitialized &&
        gen.requiresZeroInitialization(objectType, ast->constructorSymbol)) {
      gen.emitZeroInitialization(loc, rawPtr, objectType);
    }

    (void)gen.emitCtorCall(ast->newLoc, ast->constructorSymbol, rawPtr,
                           std::move(ctorArgs), /*completeObject=*/true);
  } else if (gen.traits.is_class_or_union(gen.traits.remove_cv(objectType))) {
    if (auto paren = ast_cast<NewParenInitializerAST>(ast->newInitalizer)) {
      if (auto prvalue = initializingPrvalue(gen.traits, objectType,
                                             paren->expressionList)) {
        (void)gen.emitPrvalueInto(rawPtr, objectType, prvalue, loc);
      } else {
        gen.emitAggregateInit(rawPtr, objectType, paren->expressionList, loc);
      }
    } else if (auto braced =
                   ast_cast<NewBracedInitializerAST>(ast->newInitalizer)) {
      if (auto bracedList =
              ast_cast<BracedInitListAST>(braced->bracedInitList)) {
        gen.emitAggregateInit(rawPtr, objectType, bracedList);
      }
    } else if (objectSize) {
      gen.emitter_.zeroInitialize(loc, rawPtr, gen.convertType(objectType));
    }
  } else if (ast->newInitalizer) {
    if (auto paren = ast_cast<NewParenInitializerAST>(ast->newInitalizer)) {
      if (paren->expressionList) {
        auto initExpr = paren->expressionList->value;
        if (gen.holdsClassValue(objectType)) {
          (void)gen.emitPrvalueInto(rawPtr, objectType, initExpr, loc);
          return {rawPtr};
        }
        auto initVal = gen.expression(initExpr);
        auto val = initVal.value;
        if (initExpr->valueCategory == ValueCategory::kLValue) {
          auto loadedType = gen.convertType(initExpr->type);
          val = gen.emitter_.load(loc, loadedType, val,
                                  gen.getAlignment(initExpr->type));
        }
        gen.emitter_.store(loc, val, rawPtr, gen.getAlignment(objectType));
      } else if (objectSize) {
        gen.emitter_.zeroInitialize(loc, rawPtr, gen.convertType(objectType));
      }
    } else if (auto braced =
                   ast_cast<NewBracedInitializerAST>(ast->newInitalizer)) {
      if (braced->bracedInitList && gen.holdsClassValue(objectType)) {
        gen.emitAggregateInit(rawPtr, objectType, braced->bracedInitList);
      } else if (braced->bracedInitList) {
        auto initVal = gen.expression(braced->bracedInitList);
        gen.emitter_.store(loc, initVal.value, rawPtr,
                           gen.getAlignment(objectType));
      }
    }
  }

  return {rawPtr};
}

auto Codegen::ExpressionVisitor::operator()(DeleteExpressionAST* ast)
    -> ExpressionResult {
  auto loc = ast->firstSourceLocation();

  auto ptrResult = gen.expression(ast->expression);
  if (!ptrResult.value) return {};

  auto ptrValue = ptrResult.value;

  const Type* pointeeType = nullptr;
  if (auto ptrTy = unqualified_cast<PointerType>(ast->expression->type)) {
    pointeeType = gen.traits.remove_cv(ptrTy->elementType());
  }

  auto notNullBlock = gen.newBlock();
  auto endBlock = gen.newBlock();

  auto isNull = gen.emitter_.compareInt(
      loc, ir::IntPredicate::Equal,
      gen.emitter_.pointerToInt(loc, gen.convertType(control()->getSizeType()),
                                ptrValue),
      gen.emitter_.constantZero(loc,
                                gen.convertType(control()->getSizeType())));

  gen.emitter_.condBranch(loc, isNull, endBlock, notNullBlock);
  gen.emitter_.setInsertionBlock(notNullBlock);

  const bool isArrayDelete = static_cast<bool>(ast->lbracketLoc);
  auto destructionType =
      isArrayDelete ? gen.traits.remove_all_extents(pointeeType) : pointeeType;

  std::optional<DeallocationSignature> signature;
  if (ast->symbol) signature = deallocationSignatureOf(gen.unit_, ast->symbol);

  FunctionSymbol* destructor = nullptr;
  if (!signature || !signature->isDestroying)
    destructor = gen.objectDestructor(destructionType);

  auto deallocationPtr = ptrValue;
  ir::ValueRef deallocationSize;
  ir::ValueRef arrayCount;

  if (isArrayDelete) {
    const auto prefixSize =
        gen.arrayCookiePrefixSize(destructionType, ast->arrayCookieRequired);

    if (ast->arrayCookieRequired) {
      auto sizeTy = gen.convertType(control()->getSizeType());
      auto byteType = gen.emitter_.integerType(8);
      auto bytePtrType = gen.emitter_.pointerType(byteType);
      auto base = gen.emitter_.bitcast(loc, bytePtrType, ptrValue);

      auto cookieOffset = gen.emitter_.constantInt(
          loc, sizeTy,
          static_cast<std::int64_t>(gen.arrayCookieCountOffset(prefixSize)) -
              static_cast<std::int64_t>(prefixSize));
      auto cookieAddress = gen.emitter_.bitcast(
          loc, gen.emitter_.pointerType(sizeTy),
          gen.emitter_.pointerAdd(loc, bytePtrType, base, cookieOffset));

      auto count = gen.emitter_.load(
          loc, sizeTy, cookieAddress,
          std::min(gen.getAlignment(destructionType),
                   gen.getAlignment(control()->getSizeType())));

      arrayCount = count;

      auto prefixOffset = gen.emitter_.constantInt(
          loc, sizeTy, -static_cast<std::int64_t>(prefixSize));
      deallocationPtr =
          gen.emitter_.pointerAdd(loc, bytePtrType, base, prefixOffset);

      auto elementSize = gen.emitter_.constantInt(
          loc, sizeTy,
          static_cast<std::int64_t>(
              control()->memoryLayout()->sizeOf(destructionType).value_or(0)));
      deallocationSize = gen.emitter_.binaryOp(
          loc, ir::BinaryOp::AddInt,
          gen.emitter_.binaryOp(loc, ir::BinaryOp::MulInt, count, elementSize),
          gen.emitter_.constantInt(loc, sizeTy,
                                   static_cast<std::int64_t>(prefixSize)));
    }
  } else if (destructor && destructor->isVirtual()) {
    auto i8Type = gen.emitter_.integerType(8);
    auto i8PtrType = gen.emitter_.pointerType(i8Type);
    auto i8PtrPtrType = gen.emitter_.pointerType(i8PtrType);

    auto vtablePtr =
        gen.emitter_.load(loc, i8PtrPtrType, gen.vptrAddress(loc, ptrValue),
                          gen.getAlignment(destructor->parent()->type()));

    int slotIndex = gen.vtableSlotIndex(destructor) + 1;

    auto intTy = gen.convertType(control()->getIntType());
    auto offsetOp = gen.emitter_.constantInt(loc, intTy, slotIndex);
    auto funcPtrAddr =
        gen.emitter_.pointerAdd(loc, i8PtrPtrType, vtablePtr, offsetOp);
    auto funcPtr =
        gen.emitter_.load(loc, i8PtrType, funcPtrAddr, gen.pointerSize());

    const ir::ValueRef dtorArguments[] = {ptrValue};
    ir::CallInfo dtorCall;
    dtorCall.indirectCallee = funcPtr;
    dtorCall.arguments = dtorArguments;
    (void)gen.emitCallWithUnwind(gen.implicitLocation(loc), dtorCall,
                                 gen.isNonThrowingCall(destructor, nullptr));

    gen.branch(loc, endBlock);
    gen.emitter_.setInsertionBlock(endBlock);
    return {};
  }

  {
    auto deletionScope = CleanupScopeGuard{gen, loc};
    std::vector<ExpressionResult> deallocationArguments;
    if (ast->symbol) {
      deallocationArguments.push_back({deallocationPtr});

      const auto& parameterTypes =
          type_cast<FunctionType>(ast->symbol->type())->parameterTypes();

      if (signature->isDestroying)
        deallocationArguments.push_back({gen.newTemp(parameterTypes[1], loc)});

      auto appendArgument = [&](std::uint64_t value) {
        auto type =
            gen.convertType(parameterTypes[deallocationArguments.size()]);
        deallocationArguments.push_back({gen.emitter_.constantInt(
            loc, type, static_cast<std::int64_t>(value))});
      };

      auto memoryLayout = control()->memoryLayout();

      if (signature->hasSize) {
        if (deallocationSize)
          deallocationArguments.push_back({deallocationSize});
        else
          appendArgument(memoryLayout->sizeOf(pointeeType).value_or(0));
      }

      if (signature->hasAlignment)
        appendArgument(memoryLayout->alignmentOf(pointeeType).value_or(1));

      CleanupScope::Entry cleanup{.address = deallocationPtr,
                                  .destructor = {.function = ast->symbol},
                                  .exceptionalOnly = true};
      for (std::size_t index = 1; index < deallocationArguments.size(); ++index)
        cleanup.additionalArguments.push_back(
            deallocationArguments[index].value);
      gen.pushCleanupEntry(gen.cleanupStack_.back(), std::move(cleanup));
    }

    if (isArrayDelete) {
      if (arrayCount && destructor)
        gen.emitArrayDestruction(loc, ptrValue, destructionType, arrayCount);
    } else if (destructor) {
      (void)gen.emitCall(ast->deleteLoc,
                         Codegen::completeObjectDtor(destructor), {ptrValue},
                         {});
    }
    if (ast->symbol) {
      gen.cancelCleanup(deallocationPtr);
      (void)gen.emitCall(ast->deleteLoc, ast->symbol, {},
                         std::move(deallocationArguments));
    }
  }

  gen.branch(loc, endBlock);
  gen.emitter_.setInsertionBlock(endBlock);

  return {};
}

auto Codegen::ExpressionVisitor::operator()(CastExpressionAST* ast)
    -> ExpressionResult {
  if (auto object = gen.emitIntoResultObject(ast, ast->expression))
    return {object};

  auto expressionResult = gen.expression(ast->expression);
  if (!expressionResult.value) return expressionResult;

  auto loc = ast->firstSourceLocation();
  auto type = is_glvalue(ast) ? gen.traits.add_pointer(ast->type) : ast->type;
  auto resultType = gen.convertType(type);
  if (!resultType) return expressionResult;

  const auto sourceLoc = ast->firstSourceLocation();
  const auto srcType = gen.emitter_.typeOf(expressionResult.value);
  const auto resultKind = gen.emitter_.typeKind(resultType);
  const auto srcKind = gen.emitter_.typeKind(srcType);

  if (resultKind == ir::TypeKind::Pointer && srcKind == ir::TypeKind::Integer) {
    auto wordType = gen.emitter_.integerType(64);
    auto intVal = expressionResult.value;
    const auto srcWidth = gen.emitter_.scalarWidth(srcType);
    if (srcWidth < 64) {
      intVal = gen.traits.is_signed(ast->expression->type)
                   ? gen.emitter_.signExtend(sourceLoc, intVal, wordType)
                   : gen.emitter_.zeroExtend(sourceLoc, intVal, wordType);
    } else if (srcWidth > 64) {
      intVal = gen.emitter_.truncate(sourceLoc, intVal, wordType);
    }
    return {gen.emitter_.intToPointer(loc, resultType, intVal)};
  }

  if (resultKind == ir::TypeKind::Integer && srcKind == ir::TypeKind::Pointer) {
    auto wordType = gen.emitter_.integerType(64);
    auto ptrInt =
        gen.emitter_.pointerToInt(loc, wordType, expressionResult.value);
    const auto dstWidth = gen.emitter_.scalarWidth(resultType);
    if (dstWidth < 64)
      return {gen.emitter_.truncate(sourceLoc, ptrInt, resultType)};
    if (dstWidth > 64)
      return {gen.emitter_.zeroExtend(sourceLoc, ptrInt, resultType)};
    return {ptrInt};
  }

  if (resultKind == ir::TypeKind::Pointer && srcKind == ir::TypeKind::Pointer &&
      resultType != srcType) {
    return {gen.emitter_.bitcast(loc, resultType, expressionResult.value)};
  }

  return expressionResult;
}

auto Codegen::ExpressionVisitor::emitLValueToRValueConversion(
    ImplicitCastExpressionAST* ast) -> ExpressionResult {
  auto loc = ast->firstSourceLocation();

  auto expressionResult = gen.expression(ast->expression);

  if (gen.traits.is_reference(ast->expression->type)) {
    return {expressionResult.value};
  }

  if (expressionResult.isRValueMaterialized) {
    return {expressionResult.value};
  }

  if (expressionResult.category != ValueCategory::kLValue &&
      expressionResult.category != ValueCategory::kXValue) {
    return {expressionResult.value};
  }

  if (!(gen.emitter_.typeKind(gen.emitter_.typeOf(expressionResult.value)) ==
        ir::TypeKind::Pointer)) {
    return {expressionResult.value};
  }

  if (gen.traits.is_atomic(ast->type) &&
      ast_cast<TargetExpressionAST>(ast->expression)) {
    auto valueType = gen.traits.remove_cv(gen.traits.remove_atomic(ast->type));
    return {gen.emitter_.load(loc, gen.convertType(valueType),
                              expressionResult.value,
                              gen.getAlignment(valueType))};
  }

  if (gen.traits.is_atomic(ast->type)) {
    return {emitAtomicLoad(loc, ast->type, expressionResult.value,
                           gen.lvalueAccess(ast->expression).isVolatile)};
  }

  auto resultType = gen.convertType(ast->type);

  auto op = gen.emitter_.load(loc, resultType, expressionResult.value,
                              gen.lvalueAccess(ast->expression));

  return {op};
}

auto Codegen::ExpressionVisitor::emitNumericConversion(
    ImplicitCastExpressionAST* ast) -> ExpressionResult {
  auto loc = ast->firstSourceLocation();
  auto expressionResult = gen.expression(ast->expression);
  auto resultType = gen.convertType(ast->type);
  auto targetType = gen.traits.underlying_type(ast->type);
  if (!targetType) targetType = ast->type;

  if (gen.traits.is_bool(targetType)) {
    auto zero = gen.emitter_.constantZero(
        loc, gen.emitter_.typeOf(expressionResult.value));
    if (gen.traits.is_floating_point(ast->expression->type))
      return {gen.emitter_.compareFloat(loc,
                                        ir::FloatPredicate::UnorderedNotEqual,
                                        expressionResult.value, zero)};
    return {gen.emitter_.compareInt(loc, ir::IntPredicate::NotEqual,
                                    expressionResult.value, zero)};
  }

  switch (ast->castKind) {
    case ImplicitCastKind::kIntegralConversion:
    case ImplicitCastKind::kIntegralPromotion: {
      if ((gen.emitter_.typeKind(gen.emitter_.typeOf(expressionResult.value)) ==
           ir::TypeKind::Pointer)) {
        auto intVal =
            gen.emitter_.pointerToInt(loc, resultType, expressionResult.value);
        return {intVal};
      }

      if (gen.traits.is_bool(ast->expression->type)) {
        return {
            gen.emitter_.zeroExtend(loc, expressionResult.value, resultType)};
      }

      auto srcType = gen.emitter_.typeOf(expressionResult.value);

      auto dstType = resultType;

      if (gen.emitter_.scalarWidth(srcType) ==
          gen.emitter_.scalarWidth(dstType)) {
        return expressionResult;
      }

      if (gen.emitter_.scalarWidth(dstType) <
          gen.emitter_.scalarWidth(srcType)) {
        return {gen.emitter_.truncate(loc, expressionResult.value, resultType)};
      }

      if (auto representation =
              gen.traits.integral_representation(ast->expression->type);
          representation && representation->isSigned) {
        return {
            gen.emitter_.signExtend(loc, expressionResult.value, resultType)};
      }

      return {gen.emitter_.zeroExtend(loc, expressionResult.value, resultType)};
    }

    case ImplicitCastKind::kFloatingPointPromotion:
    case ImplicitCastKind::kFloatingPointConversion: {
      auto srcWidth =
          gen.emitter_.scalarWidth(gen.emitter_.typeOf(expressionResult.value));
      auto dstWidth = gen.emitter_.scalarWidth(resultType);

      if (srcWidth == dstWidth) {
        return expressionResult;
      }

      if (srcWidth < dstWidth) {
        auto op =
            gen.emitter_.floatExtend(loc, expressionResult.value, resultType);
        return {op};
      }

      auto op =
          gen.emitter_.floatTruncate(loc, expressionResult.value, resultType);

      return {op};
    }

    case ImplicitCastKind::kFloatingIntegralConversion:
      if (gen.traits.is_floating_point(targetType)) {
        if (auto representation =
                gen.traits.integral_representation(ast->expression->type);
            representation && representation->isSigned) {
          auto op = gen.emitter_.signedIntToFloat(loc, expressionResult.value,
                                                  resultType);
          return {op};
        }

        auto op = gen.emitter_.unsignedIntToFloat(loc, expressionResult.value,
                                                  resultType);

        return {op};
      }

      if (gen.traits.is_integral(targetType)) {
        if (gen.traits.is_signed(targetType)) {
          auto op = gen.emitter_.floatToSignedInt(loc, expressionResult.value,
                                                  resultType);
          return {op};
        }

        auto op = gen.emitter_.floatToUnsignedInt(loc, expressionResult.value,
                                                  resultType);

        return {op};
      }
      break;

    default:
      break;
  }
  return {gen.emitTodoExpr(ast->firstSourceLocation(), to_string(ast->kind()))};
}

auto Codegen::ExpressionVisitor::emitVectorSplat(ImplicitCastExpressionAST* ast)
    -> ExpressionResult {
  auto loc = ast->firstSourceLocation();
  auto scalar = gen.expression(ast->expression);
  if (!scalar.value) return scalar;
  auto resultType = gen.convertType(ast->type);
  return {gen.emitter_.vectorSplat(loc, resultType, scalar.value)};
}

auto Codegen::ExpressionVisitor::emitVectorConversion(
    ImplicitCastExpressionAST* ast) -> ExpressionResult {
  auto loc = ast->firstSourceLocation();
  auto operand = gen.expression(ast->expression);
  if (!operand.value) return operand;
  auto resultType = gen.convertType(ast->type);
  if (gen.emitter_.typeOf(operand.value) == resultType) return operand;
  return {gen.emitter_.bitcast(loc, resultType, operand.value)};
}

auto Codegen::ExpressionVisitor::emitPointerConversion(
    ImplicitCastExpressionAST* ast) -> ExpressionResult {
  auto loc = ast->firstSourceLocation();
  auto expressionResult = gen.expression(ast->expression);
  auto resultType = gen.convertType(ast->type);

  switch (ast->castKind) {
    case ImplicitCastKind::kFunctionToPointerConversion:
    case ImplicitCastKind::kFunctionPointerConversion:
    case ImplicitCastKind::kQualificationConversion:
    case ImplicitCastKind::kBlockPointerConversion:
      return expressionResult;

    case ImplicitCastKind::kPointerConversion: {
      if (gen.traits.is_null_pointer(ast->expression->type))
        return {gen.emitter_.nullPointer(loc, resultType)};
      if (expressionResult.value &&
          (gen.emitter_.typeKind(gen.emitter_.typeOf(expressionResult.value)) ==
           ir::TypeKind::Integer)) {
        auto sourceType = gen.traits.underlying_type(ast->expression->type);
        if (!sourceType) sourceType = ast->expression->type;
        auto value = emitArithmeticConversion(
            loc, expressionResult.value, sourceType, control()->getSizeType());
        return {gen.emitter_.intToPointer(loc, resultType, value)};
      }

      if (expressionResult.value &&
          gen.emitter_.typeOf(expressionResult.value) != resultType) {
        auto value =
            gen.emitter_.bitcast(loc, resultType, expressionResult.value);
        return {value};
      }

      return expressionResult;
    }

    case ImplicitCastKind::kArrayToPointerConversion: {
      auto op =
          gen.emitter_.arrayToPointer(loc, resultType, expressionResult.value);

      return {op};
    }

    case ImplicitCastKind::kBooleanConversion: {
      if (gen.traits.is_null_pointer(ast->expression->type))
        return {gen.emitter_.constantInt(loc, gen.emitter_.integerType(1), 0)};
      if (gen.traits.is_member_pointer(ast->expression->type)) {
        auto value = expressionResult.value;
        auto nullValue = gen.nullMemberObjectPointer();
        if (auto pointerType = unqualified_cast<MemberFunctionPointerType>(
                ast->expression->type)) {
          value =
              gen.memberFunctionPointerFields(loc, pointerType, value).first;
          nullValue = 0;
        }
        auto null = gen.emitter_.constantInt(loc, gen.emitter_.typeOf(value),
                                             nullValue);
        return {gen.emitter_.compareInt(loc, ir::IntPredicate::NotEqual, value,
                                        null)};
      }
      if (!gen.traits.is_pointer(ast->expression->type) &&
          !gen.traits.is_block_pointer(ast->expression->type))
        break;
      auto ptrIntTy = gen.emitter_.integerType(64);
      auto ptrInt =
          gen.emitter_.pointerToInt(loc, ptrIntTy, expressionResult.value);
      auto zero = gen.emitter_.constantInt(loc, ptrIntTy, 0);

      auto op = gen.emitter_.compareInt(loc, ir::IntPredicate::NotEqual, ptrInt,
                                        zero);

      return {op};
    }

    default:
      break;
  }

  auto op =
      gen.emitTodoExpr(ast->firstSourceLocation(), to_string(ast->kind()));

  return {op};
}

auto Codegen::ExpressionVisitor::emitDerivedToBaseConversion(
    ImplicitCastExpressionAST* ast) -> ExpressionResult {
  auto loc = ast->firstSourceLocation();
  auto expressionResult = gen.expression(ast->expression);
  if (!expressionResult.value) return expressionResult;

  auto traits = gen.traits;
  auto sourceClass = unqualified_cast<ClassType>(
      traits.remove_pointer(traits.remove_reference(ast->expression->type)));
  auto targetClass = unqualified_cast<ClassType>(
      traits.remove_pointer(traits.remove_reference(ast->type)));

  ir::ValueRef value = expressionResult.value;
  if (sourceClass && targetClass &&
      sourceClass->symbol() != targetClass->symbol()) {
    if (traits.is_pointer(ast->type)) {
      value = gen.emitNullPreservingClassAddress(
          loc, value, sourceClass->symbol(), targetClass->symbol(),
          Codegen::ClassPointerConversion::kDerivedToBase);
    } else {
      value = gen.emitBaseClassAddress(loc, value, sourceClass->symbol(),
                                       targetClass->symbol());
    }
  }

  if (traits.is_pointer(ast->type)) {
    auto resultType = gen.convertType(ast->type);
    if (gen.emitter_.typeOf(value) != resultType) {
      value = gen.emitter_.bitcast(loc, resultType, value);
    }
  }

  return {value};
}

auto Codegen::ExpressionVisitor::emitBaseToDerivedConversion(
    ImplicitCastExpressionAST* ast) -> ExpressionResult {
  auto loc = ast->firstSourceLocation();
  auto expressionResult = gen.expression(ast->expression);
  if (!expressionResult.value) return expressionResult;

  auto traits = gen.traits;
  auto sourceClass = unqualified_cast<ClassType>(
      traits.remove_pointer(traits.remove_reference(ast->expression->type)));
  auto targetClass = unqualified_cast<ClassType>(
      traits.remove_pointer(traits.remove_reference(ast->type)));

  if (!sourceClass || !targetClass) return expressionResult;

  if (traits.is_pointer(ast->type)) {
    return {gen.emitNullPreservingClassAddress(
        loc, expressionResult.value, sourceClass->symbol(),
        targetClass->symbol(),
        Codegen::ClassPointerConversion::kBaseToDerived)};
  }

  return {gen.emitDerivedClassAddress(loc, expressionResult.value,
                                      sourceClass->symbol(),
                                      targetClass->symbol())};
}

auto Codegen::ExpressionVisitor::emitPointerToMemberConversion(
    ImplicitCastExpressionAST* ast) -> ExpressionResult {
  auto loc = ast->firstSourceLocation();

  if (auto targetType = type_cast<MemberFunctionPointerType>(ast->type)) {
    auto sourceType =
        ast->expression
            ? type_cast<MemberFunctionPointerType>(ast->expression->type)
            : nullptr;

    if (!sourceType) {
      (void)gen.expression(ast->expression, ExpressionFormat::kSideEffect);
      return {gen.emitMemberFunctionPointerValue(loc, targetType, nullptr, 0)};
    }

    auto operand = gen.expression(ast->expression);
    if (!operand.value) return operand;

    auto adjustment = memberPointerBaseAdjustment(sourceType, targetType);
    if (!adjustment.has_value() || *adjustment == 0) return operand;

    auto [pointerField, adjustmentField] =
        gen.memberFunctionPointerFields(loc, sourceType, operand.value);

    auto wordType = gen.pointerSizedIntType();
    auto delta = gen.emitter_.constantInt(loc, wordType, *adjustment * 2);

    auto adjusted = gen.emitter_.binaryOp(loc, ir::BinaryOp::AddInt,
                                          adjustmentField, delta);

    return {
        gen.makeMemberFunctionPointer(loc, targetType, pointerField, adjusted)};
  }

  auto resultType = gen.convertType(ast->type);

  auto nullValue =
      gen.emitter_.constantInt(loc, resultType, gen.nullMemberObjectPointer());

  auto sourceType =
      ast->expression
          ? type_cast<MemberObjectPointerType>(ast->expression->type)
          : nullptr;

  if (!sourceType) {
    (void)gen.expression(ast->expression, ExpressionFormat::kSideEffect);
    return {nullValue};
  }

  auto operand = gen.expression(ast->expression);
  if (!operand.value) return operand;

  auto adjustment = memberPointerBaseAdjustment(
      sourceType, type_cast<MemberObjectPointerType>(ast->type));
  if (!adjustment.has_value() || *adjustment == 0) return operand;

  auto adjustmentValue = gen.emitter_.constantInt(loc, resultType, *adjustment);

  auto adjusted = gen.emitter_.binaryOp(loc, ir::BinaryOp::AddInt,
                                        operand.value, adjustmentValue);

  auto isNull = gen.emitter_.compareInt(loc, ir::IntPredicate::Equal,
                                        operand.value, nullValue);

  return {gen.emitter_.select(loc, isNull, nullValue, adjusted)};
}

auto Codegen::ExpressionVisitor::emitUserDefinedConversion(
    ImplicitCastExpressionAST* ast) -> ExpressionResult {
  auto loc = ast->firstSourceLocation();

  auto function = ast->conversionFunction;
  if (!function) {
    return {gen.emitTodoExpr(ast->firstSourceLocation(),
                             "unresolved user-defined conversion")};
  }

  if (function->isConstructor()) {
    auto paren = ast_cast<ParenInitializerAST>(ast->expression);
    if (!paren) {
      return {gen.emitTodoExpr(ast->firstSourceLocation(),
                               "user-defined conversion: no argument list")};
    }
    return emitClassConstruction(ast, ast->firstSourceLocation(), ast->type,
                                 Initializer{paren}.expressionList(), function);
  }

  auto exprResult = gen.expression(ast->expression);
  auto objectValue = exprResult.value;
  if (!objectValue) {
    return {gen.emitTodoExpr(ast->firstSourceLocation(),
                             "invalid object of user-defined conversion")};
  }

  if (!(gen.emitter_.typeKind(gen.emitter_.typeOf(objectValue)) ==
        ir::TypeKind::Pointer)) {
    auto sourceType = ast->expression->type;
    auto temp = gen.newTemp(sourceType, ast->firstSourceLocation());
    gen.emitter_.store(loc, objectValue, temp, gen.getAlignment(sourceType));
    objectValue = temp;
  }

  return gen.emitCall(ast->firstSourceLocation(), function, {objectValue}, {},
                      ast->isVirtualDispatch, ast);
}

auto Codegen::ExpressionVisitor::operator()(ImplicitCastExpressionAST* ast)
    -> ExpressionResult {
  switch (ast->castKind) {
    case ImplicitCastKind::kIdentity:
      return gen.expression(ast->expression);

    case ImplicitCastKind::kAddressSpaceConversion: {
      auto operand = gen.expression(ast->expression);
      auto type = ast->type;
      if (is_glvalue(ast)) type = gen.traits.add_pointer(type);
      auto resultType = gen.convertType(type);
      return {gen.emitter_.convert(ast->firstSourceLocation(),
                                   ir::CastKind::AddressSpace, operand.value,
                                   resultType),
              ast->valueCategory};
    }

    case ImplicitCastKind::kLValueToRValueConversion:
      return emitLValueToRValueConversion(ast);

    case ImplicitCastKind::kIntegralPromotion:
    case ImplicitCastKind::kIntegralConversion:
    case ImplicitCastKind::kFloatingPointPromotion:
    case ImplicitCastKind::kFloatingPointConversion:
    case ImplicitCastKind::kFloatingIntegralConversion:
      return emitNumericConversion(ast);

    case ImplicitCastKind::kBooleanConversion:
      if (gen.traits.is_vector(ast->expression->type)) {
        auto operand = gen.expression(ast->expression);
        return {emitVectorLaneTruth(ast->firstSourceLocation(),
                                    TokenKind::T_EXCLAIM_EQUAL,
                                    ast->expression->type, operand.value)};
      }
      if (gen.traits.is_complex(ast->expression->type))
        return emitComplexToBoolean(ast);
      if (gen.traits.is_arithmetic_or_unscoped_enum(ast->expression->type))
        return emitNumericConversion(ast);
      [[fallthrough]];

    case ImplicitCastKind::kFunctionToPointerConversion:
    case ImplicitCastKind::kFunctionPointerConversion:
    case ImplicitCastKind::kArrayToPointerConversion:
    case ImplicitCastKind::kQualificationConversion:
    case ImplicitCastKind::kPointerConversion:
    case ImplicitCastKind::kBlockPointerConversion:
      return emitPointerConversion(ast);

    case ImplicitCastKind::kAtomicToNonAtomic:
    case ImplicitCastKind::kNonAtomicToAtomic:
      return gen.expression(ast->expression);

    case ImplicitCastKind::kRealToComplexConversion:
    case ImplicitCastKind::kComplexToRealConversion:
    case ImplicitCastKind::kComplexConversion:
      return emitComplexConversion(ast);

    case ImplicitCastKind::kVectorSplat:
      return emitVectorSplat(ast);

    case ImplicitCastKind::kVectorConversion:
      return emitVectorConversion(ast);

    case ImplicitCastKind::kPointerToMemberConversion:
      return emitPointerToMemberConversion(ast);

    case ImplicitCastKind::kDerivedToBaseConversion:
      return emitDerivedToBaseConversion(ast);

    case ImplicitCastKind::kBaseToDerivedConversion:
      return emitBaseToDerivedConversion(ast);

    case ImplicitCastKind::kUserDefinedConversion:
      return emitUserDefinedConversion(ast);

    case ImplicitCastKind::kTemporaryMaterializationConversion: {
      if (auto extension = gen.lifetimeExtension_;
          extension && extension->extendsStatically(ast->expression)) {
        auto loc = ast->firstSourceLocation();
        auto type = gen.traits.remove_cv(ast->type);
        auto temporary =
            extension->temporaryStorage(ast->expression, type, loc);
        (void)gen.emitPrvalueInto(temporary, type, ast->expression, loc);
        extension->extendObject(temporary, type, loc);
        return {temporary};
      }
      if (gen.traits.is_array(ast->type)) {
        auto loc = ast->firstSourceLocation();
        auto temporary = gen.newTemp(ast->type, loc);
        if (!gen.emitPrvalueInto(temporary, ast->type, ast->expression, loc))
          break;
        gen.addTemporaryCleanup(temporary, ast->type);
        return {temporary};
      }
      auto inner = gen.expression(ast->expression);
      if (!inner.value) break;
      if ((gen.emitter_.typeKind(gen.emitter_.typeOf(inner.value)) ==
           ir::TypeKind::Pointer) &&
          !gen.traits.is_scalar(ast->type)) {
        return inner;
      }
      auto loc = ast->firstSourceLocation();
      auto temp = gen.newTemp(ast->type, ast->firstSourceLocation());
      gen.emitter_.store(loc, inner.value, temp, gen.getAlignment(ast->type));
      return {temp};
    }

    default:
      break;
  }

  auto op =
      gen.emitTodoExpr(ast->firstSourceLocation(), to_string(ast->kind()));

  return {op};
}

void Codegen::emitConditionVariableInitialization(ExpressionAST* ast) {
  if (auto condition =
          ast_cast<ConditionExpressionAST>(stripImplicitCasts(ast)))
    emitConditionVariable(condition);
}

void Codegen::emitConditionVariable(ConditionExpressionAST* ast) {
  auto fullExpression = FullExpression{*this, lastTokenLocation(ast)};
  emitLocalVariableInit(ast->symbol, ast->initializer);
}

auto Codegen::ExpressionVisitor::operator()(ConstExpressionAST* ast)
    -> ExpressionResult {
  if (format == ExpressionFormat::kSideEffect) return {};
  if (!ast->constValue) return gen.expression(ast->expression, format);

  gen.emitConditionVariableInitialization(ast->expression);

  auto loc = ast->firstSourceLocation();
  if (is_glvalue(ast)) {
    auto pointerType = gen.traits.add_pointer(ast->type);
    auto address = gen.emitConstInitValue(loc, pointerType, *ast->constValue);
    return {address};
  }

  auto value = gen.emitConstInitValue(loc, ast->type, *ast->constValue);
  return {value};
}

auto Codegen::ExpressionVisitor::operator()(
    ThreeWayComparisonExpressionAST* ast) -> ExpressionResult {
  if (!ast->comparison)
    return {
        gen.emitTodoExpr(ast->firstSourceLocation(), to_string(ast->kind()))};

  if (ast->comparison->symbol) return gen.expression(ast->comparison, format);

  auto left = gen.expression(ast->comparison->leftExpression);
  auto right = gen.expression(ast->comparison->rightExpression);
  return emitThreeWayComparison(ast, left, right);
}

auto Codegen::ExpressionVisitor::operator()(BinaryExpressionAST* ast)
    -> ExpressionResult {
  if (ast->symbol) {
    auto leftExpressionResult = gen.expression(ast->leftExpression);
    auto rightExpressionResult = gen.expression(ast->rightExpression);
    if (ast->symbol->isImplicitObjectMemberFunction()) {
      return gen.emitCall(ast->opLoc, ast->symbol, leftExpressionResult,
                          {rightExpressionResult}, ast->isVirtualDispatch, ast);
    }
    return gen.emitCall(ast->opLoc, ast->symbol, {},
                        {leftExpressionResult, rightExpressionResult}, false,
                        ast);
  }

  if (ast->op == TokenKind::T_COMMA) {
    auto object = gen.takeResultObject(ast);
    (void)gen.expression(ast->leftExpression, ExpressionFormat::kSideEffect);
    if (object) {
      (void)gen.emitPrvalueInto(object, ast->type, ast->rightExpression,
                                ast->opLoc);
      return {object};
    }
    return gen.expression(ast->rightExpression, format);
  }

  if (ast->op == TokenKind::T_DOT_STAR ||
      ast->op == TokenKind::T_MINUS_GREATER_STAR) {
    return emitMemberPointerAccess(ast);
  }

  if ((ast->op == TokenKind::T_AMP_AMP || ast->op == TokenKind::T_BAR_BAR) &&
      gen.traits.is_vector(ast->type)) {
    return emitVectorLogicalOp(ast);
  }

  if (ast->op == TokenKind::T_BAR_BAR) {
    auto t = gen.newTemp(control()->getBoolType(), ast->opLoc);

    auto trueBlock = gen.newBlock();
    auto continueBlock = gen.newBlock();
    auto falseBlock = gen.newBlock();
    auto endBlock = gen.newBlock();

    gen.condition(ast->leftExpression, trueBlock, continueBlock);

    gen.emitter_.setInsertionBlock(continueBlock);
    {
      auto conditionalEvaluation = ConditionalEvaluation{gen};
      gen.condition(ast->rightExpression, trueBlock, falseBlock);
    }

    gen.emitter_.setInsertionBlock(trueBlock);

    auto i1type = gen.convertType(control()->getBoolType());

    auto trueValue = gen.emitter_.constantInt(ast->opLoc, i1type, 1);

    gen.emitter_.store(ast->opLoc, trueValue, t,
                       gen.getAlignment(control()->getBoolType()));

    auto endLoc = lastTokenLocation(ast);
    gen.branch(endLoc, endBlock);

    gen.emitter_.setInsertionBlock(falseBlock);
    auto falseValue = gen.emitter_.constantInt(ast->opLoc, i1type, 0);
    gen.emitter_.store(ast->opLoc, falseValue, t,
                       gen.getAlignment(control()->getBoolType()));
    gen.branch(lastTokenLocation(ast), endBlock);

    gen.emitter_.setInsertionBlock(endBlock);

    if (format == ExpressionFormat::kSideEffect) return {};

    auto resultType = gen.convertType(ast->type);
    auto loadOp = gen.emitter_.load(ast->opLoc, resultType, t,
                                    gen.getAlignment(control()->getBoolType()));
    return {loadOp};
  }

  if (ast->op == TokenKind::T_AMP_AMP) {
    auto t = gen.newTemp(control()->getBoolType(), ast->opLoc);

    auto trueBlock = gen.newBlock();
    auto continueBlock = gen.newBlock();
    auto falseBlock = gen.newBlock();
    auto endBlock = gen.newBlock();

    gen.condition(ast->leftExpression, continueBlock, falseBlock);

    gen.emitter_.setInsertionBlock(continueBlock);
    {
      auto conditionalEvaluation = ConditionalEvaluation{gen};
      gen.condition(ast->rightExpression, trueBlock, falseBlock);
    }

    gen.emitter_.setInsertionBlock(trueBlock);

    auto i1type = gen.convertType(control()->getBoolType());

    auto trueValue = gen.emitter_.constantInt(ast->opLoc, i1type, 1);

    gen.emitter_.store(ast->opLoc, trueValue, t,
                       gen.getAlignment(control()->getBoolType()));

    auto endLoc = lastTokenLocation(ast);
    gen.branch(endLoc, endBlock);

    gen.emitter_.setInsertionBlock(falseBlock);
    auto falseValue = gen.emitter_.constantInt(ast->opLoc, i1type, 0);
    gen.emitter_.store(ast->opLoc, falseValue, t,
                       gen.getAlignment(control()->getBoolType()));
    gen.branch(lastTokenLocation(ast), endBlock);

    gen.emitter_.setInsertionBlock(endBlock);

    if (format == ExpressionFormat::kSideEffect) return {};

    auto resultType = gen.convertType(ast->type);
    auto loadOp = gen.emitter_.load(ast->opLoc, resultType, t,
                                    gen.getAlignment(control()->getBoolType()));
    return {loadOp};
  }

  auto leftExpressionResult = gen.expression(ast->leftExpression);
  auto rightExpressionResult = gen.expression(ast->rightExpression);

  auto resultType = gen.convertType(ast->type);

  return binaryExpression(ast->opLoc, ast->op, resultType, ast->leftExpression,
                          ast->rightExpression, leftExpressionResult,
                          rightExpressionResult);
}

auto Codegen::ExpressionVisitor::complexOperand(SourceLocation loc,
                                                const Type* type,
                                                ir::ValueRef value)
    -> ComplexOperand {
  auto complexType = unqualified_cast<ComplexType>(type);
  if (!complexType) return {.real = value};
  return {.real = emitComplexPart(loc, value, complexType, 0),
          .imag = emitComplexPart(loc, value, complexType, 1)};
}

auto Codegen::ExpressionVisitor::emitComplexOperation(
    SourceLocation loc, TokenKind op, ExpressionAST* leftExpression,
    ExpressionAST* rightExpression, ir::ValueRef left, ir::ValueRef right)
    -> ExpressionResult {
  auto complexType = unqualified_cast<ComplexType>(leftExpression->type);
  if (!complexType)
    complexType = unqualified_cast<ComplexType>(rightExpression->type);
  auto lhs = complexOperand(loc, leftExpression->type, left);
  auto rhs = complexOperand(loc, rightExpression->type, right);
  if (op == TokenKind::T_EQUAL_EQUAL || op == TokenKind::T_EXCLAIM_EQUAL)
    return emitComplexEquality(loc, op, complexType, lhs, rhs);
  return emitComplexArithmeticOp(loc, op, complexType, lhs, rhs);
}

auto Codegen::ExpressionVisitor::emitComplexArithmeticOp(
    SourceLocation loc, TokenKind op, const ComplexType* complexType,
    const ComplexOperand& left, const ComplexOperand& right)
    -> ExpressionResult {
  auto elementType = complexType->elementType();
  auto irElementType = gen.convertType(elementType);
  const auto isFloating = gen.traits.is_floating_point(elementType);
  const auto [a, b] = left;
  const auto [c, d] = right;

  auto element = [&](TokenKind elementOp, ir::ValueRef x,
                     ir::ValueRef y) -> ir::ValueRef {
    return emitBinaryArithmeticOp(loc, elementOp, irElementType, elementType, x,
                                  y)
        .value;
  };
  auto result = [&](ir::ValueRef real, ir::ValueRef imag) -> ExpressionResult {
    return {makeComplexValue(loc, complexType, real, imag)};
  };

  switch (op) {
    case TokenKind::T_PLUS:
      if (!b) return result(element(op, a, c), d);
      if (!d) return result(element(op, a, c), b);
      return result(element(op, a, c), element(op, b, d));

    case TokenKind::T_MINUS: {
      if (!d) return result(element(op, a, c), b);
      if (b) return result(element(op, a, c), element(op, b, d));
      auto negated =
          isFloating
              ? gen.emitter_.negateFloat(loc, irElementType, d)
              : element(op, gen.emitter_.constantZero(loc, irElementType), d);
      return result(element(op, a, c), negated);
    }

    case TokenKind::T_STAR: {
      auto ac = element(op, a, c);
      if (!b) return result(ac, element(op, a, d));
      if (!d) return result(ac, element(op, b, c));
      auto bd = element(op, b, d);
      auto ad = element(op, a, d);
      auto bc = element(op, b, c);
      auto real = element(TokenKind::T_MINUS, ac, bd);
      auto imag = element(TokenKind::T_PLUS, ad, bc);
      if (!isFloating) return result(real, imag);
      return emitComplexProductRecovery(loc, complexType, left, right,
                                        {.real = real, .imag = imag});
    }

    case TokenKind::T_SLASH: {
      if (!d) return result(element(op, a, c), element(op, b, c));
      if (isFloating) {
        auto dividend = left;
        if (!b) dividend.imag = gen.emitter_.constantZero(loc, irElementType);
        return {complexRuntimeCall(loc, "__div", complexType, dividend, right)};
      }
      auto cc = element(TokenKind::T_STAR, c, c);
      auto dd = element(TokenKind::T_STAR, d, d);
      auto denominator = element(TokenKind::T_PLUS, cc, dd);
      auto real = element(TokenKind::T_STAR, a, c);
      auto ad = element(TokenKind::T_STAR, a, d);
      auto imag = gen.emitter_.constantZero(loc, irElementType);
      if (b) {
        real =
            element(TokenKind::T_PLUS, real, element(TokenKind::T_STAR, b, d));
        imag = element(TokenKind::T_STAR, b, c);
      }
      return result(
          element(op, real, denominator),
          element(op, element(TokenKind::T_MINUS, imag, ad), denominator));
    }

    default:
      break;
  }

  return {gen.emitTodoExpr(loc, "complex arithmetic operator")};
}

auto Codegen::ExpressionVisitor::emitComplexProductRecovery(
    SourceLocation loc, const ComplexType* complexType,
    const ComplexOperand& left, const ComplexOperand& right,
    const ComplexOperand& product) -> ExpressionResult {
  auto irType = gen.convertType(complexType);
  const auto alignment = gen.getAlignment(complexType);
  auto result = gen.newTemp(complexType, loc);
  gen.emitter_.store(
      loc, makeComplexValue(loc, complexType, product.real, product.imag),
      result, alignment);
  auto done = gen.newBlock();
  for (auto part : {product.real, product.imag}) {
    auto isNaN = gen.emitter_.compareFloat(
        loc, ir::FloatPredicate::UnorderedNotEqual, part, part);
    auto next = gen.newBlock();
    gen.emitter_.condBranch(loc, isNaN, next, done);
    gen.emitter_.setInsertionBlock(next);
  }
  gen.emitter_.store(loc,
                     complexRuntimeCall(loc, "__mul", complexType, left, right),
                     result, alignment);
  gen.branch(loc, done);
  gen.emitter_.setInsertionBlock(done);
  return {gen.emitter_.load(loc, irType, result, alignment)};
}

auto Codegen::ExpressionVisitor::complexRuntimeCall(
    SourceLocation loc, std::string_view operation,
    const ComplexType* complexType, const ComplexOperand& left,
    const ComplexOperand& right) -> ir::ValueRef {
  auto elementType = complexType->elementType();
  const auto digits = control()
                          ->memoryLayout()
                          ->floatingPointFormat(elementType)
                          .value_or(FloatingPointFormat{})
                          .significandDigits;
  auto suffix = "sc3";
  const Type* operandType = control()->getFloatType();
  if (digits > 24) {
    operandType = elementType;
    suffix = digits > 64 ? "tc3" : digits > 53 ? "xc3" : "dc3";
  }

  auto resultType = control()->getComplexType(operandType);
  auto functionType = control()->getFunctionType(
      resultType, {operandType, operandType, operandType, operandType});
  auto function = resolveBuiltinLibcallSymbol(
      gen.unit_, std::format("{}{}", operation, suffix).c_str(), functionType);
  std::vector<ExpressionResult> arguments;
  for (auto part : {left.real, left.imag, right.real, right.imag})
    arguments.push_back(
        {emitArithmeticConversion(loc, part, elementType, operandType)});
  auto result = gen.emitCall(loc, function, {}, std::move(arguments));
  return emitComplexOperand(loc, result.value, resultType, complexType);
}

auto Codegen::ExpressionVisitor::emitComplexEquality(
    SourceLocation loc, TokenKind op, const ComplexType* complexType,
    ComplexOperand left, ComplexOperand right) -> ExpressionResult {
  auto elementType = complexType->elementType();
  auto boolType = gen.convertType(control()->getBoolType());
  auto zero = gen.emitter_.constantZero(loc, gen.convertType(elementType));
  if (!left.imag) left.imag = zero;
  if (!right.imag) right.imag = zero;

  auto realEqual = emitBinaryComparisonOp(loc, op, boolType, elementType,
                                          left.real, right.real)
                       .value;
  auto imagEqual = emitBinaryComparisonOp(loc, op, boolType, elementType,
                                          left.imag, right.imag)
                       .value;
  if (!realEqual || !imagEqual)
    return {gen.emitTodoExpr(loc, "complex comparison operator")};
  const auto combine = op == TokenKind::T_EQUAL_EQUAL ? ir::BinaryOp::AndInt
                                                      : ir::BinaryOp::OrInt;
  return {gen.emitter_.binaryOp(loc, combine, realEqual, imagEqual)};
}

auto Codegen::ExpressionVisitor::emitBinaryArithmeticOpFloat(
    SourceLocation loc, TokenKind binop, ir::TypeRef resultType,
    ir::ValueRef left, ir::ValueRef right) -> ExpressionResult {
  switch (binop) {
    case TokenKind::T_PLUS:
      return {gen.emitter_.binaryOp(loc, ir::BinaryOp::AddFloat, left, right)};

    case TokenKind::T_MINUS:
      return {gen.emitter_.binaryOp(loc, ir::BinaryOp::SubFloat, left, right)};

    case TokenKind::T_STAR:
      return {gen.emitter_.binaryOp(loc, ir::BinaryOp::MulFloat, left, right)};

    case TokenKind::T_SLASH:
      return {gen.emitter_.binaryOp(loc, ir::BinaryOp::DivFloat, left, right)};

    default:
      break;
  }

  return {gen.emitTodoExpr(loc, "float arithmetic operator")};
}

auto Codegen::ExpressionVisitor::emitBinaryArithmeticOpIntegral(
    SourceLocation loc, TokenKind binop, ir::TypeRef resultType,
    const Type* leftType, ir::ValueRef left, ir::ValueRef right)
    -> ExpressionResult {
  const bool isSigned = gen.traits.is_signed(leftType);
  switch (binop) {
    case TokenKind::T_PLUS:
      return {gen.emitter_.binaryOp(
          loc, integerOp(leftType, ir::BinaryOp::AddInt), left, right)};

    case TokenKind::T_MINUS:
      return {gen.emitter_.binaryOp(
          loc, integerOp(leftType, ir::BinaryOp::SubInt), left, right)};

    case TokenKind::T_STAR:
      return {gen.emitter_.binaryOp(
          loc, integerOp(leftType, ir::BinaryOp::MulInt), left, right)};

    case TokenKind::T_SLASH:
      return {isSigned ? gen.emitter_.binaryOp(loc, ir::BinaryOp::SignedDiv,
                                               left, right)
                       : gen.emitter_.binaryOp(loc, ir::BinaryOp::UnsignedDiv,
                                               left, right)};

    case TokenKind::T_PERCENT:
      return {isSigned ? gen.emitter_.binaryOp(loc, ir::BinaryOp::SignedRem,
                                               left, right)
                       : gen.emitter_.binaryOp(loc, ir::BinaryOp::UnsignedRem,
                                               left, right)};

    default:
      break;
  }
  return {gen.emitTodoExpr(loc, "integral arithmetic operator")};
}

auto Codegen::ExpressionVisitor::emitBinaryArithmeticOpPointer(
    SourceLocation loc, TokenKind op, const Type* leftType,
    const Type* rightType, ir::TypeRef resultType, ir::ValueRef left,
    ir::ValueRef right) -> ExpressionResult {
  switch (op) {
    case TokenKind::T_PLUS: {
      if (!gen.traits.is_pointer(leftType)) {
        std::swap(left, right);
        std::swap(leftType, rightType);
      }
      auto index = gen.pointerIndex(loc, rightType, right);
      return {gen.emitter_.pointerAdd(loc, resultType, left, index)};
    }
    case TokenKind::T_MINUS: {
      if (gen.traits.is_pointer(rightType)) {
        return {gen.emitter_.pointerDiff(
            loc, gen.convertType(control()->getLongIntType()), left, right)};
      }
      auto offset = gen.pointerOffset(loc, rightType, right);
      auto zero = gen.emitter_.constantInt(loc, gen.emitter_.typeOf(offset), 0);
      auto negated =
          gen.emitter_.binaryOp(loc, ir::BinaryOp::SubInt, zero, offset);
      return {gen.emitter_.pointerAdd(loc, resultType, left, negated)};
    }
    default:
      break;
  }
  return {gen.emitTodoExpr(loc, "pointer arithmetic operator")};
}

auto Codegen::ExpressionVisitor::emitBinaryArithmeticOp(
    SourceLocation loc, TokenKind op, ir::TypeRef resultType,
    const Type* leftType, ir::ValueRef left, ir::ValueRef right)
    -> ExpressionResult {
  if (gen.traits.is_vector(leftType))
    leftType = gen.traits.get_element_type(leftType);

  if (gen.traits.is_floating_point(leftType)) {
    return emitBinaryArithmeticOpFloat(loc, op, resultType, left, right);
  }

  if (gen.traits.is_integral(leftType)) {
    return emitBinaryArithmeticOpIntegral(loc, op, resultType, leftType, left,
                                          right);
  }

  return {gen.emitTodoExpr(loc, "arithmetic operator")};
}

auto Codegen::ExpressionVisitor::emitBinaryShiftOp(
    SourceLocation opLoc, TokenKind binOp, ir::TypeRef resultType,
    const Type* leftType, ir::ValueRef left, ir::ValueRef right)
    -> ExpressionResult {
  if (gen.traits.is_vector(leftType))
    leftType = gen.traits.get_element_type(leftType);

  const auto rightType = gen.emitter_.typeOf(right);
  const auto laneType = [&](ir::TypeRef type) {
    if (gen.emitter_.typeKind(type) == ir::TypeKind::Vector)
      return gen.emitter_.elementType(type);
    return type;
  };
  const auto rightLane = laneType(rightType);
  const auto resultLane = laneType(resultType);

  if (rightType != resultType &&
      gen.emitter_.typeKind(rightLane) == ir::TypeKind::Integer &&
      gen.emitter_.typeKind(resultLane) == ir::TypeKind::Integer) {
    right = gen.emitter_.scalarWidth(rightLane) >
                    gen.emitter_.scalarWidth(resultLane)
                ? gen.emitter_.truncate(opLoc, right, resultType)
                : gen.emitter_.zeroExtend(opLoc, right, resultType);
  }

  if (binOp == TokenKind::T_LESS_LESS) {
    return {gen.emitter_.binaryOp(opLoc, ir::BinaryOp::ShiftLeft, left, right)};
  }

  if (gen.traits.is_signed(leftType)) {
    return {gen.emitter_.binaryOp(opLoc, ir::BinaryOp::ArithmeticShiftRight,
                                  left, right)};
  }

  return {gen.emitter_.binaryOp(opLoc, ir::BinaryOp::LogicalShiftRight, left,
                                right)};
}

auto Codegen::ExpressionVisitor::emitBinaryComparisonOpFloat(
    SourceLocation loc, TokenKind op, ir::TypeRef resultType, ir::ValueRef left,
    ir::ValueRef right) -> ExpressionResult {
  ir::FloatPredicate predicate;
  switch (op) {
    case TokenKind::T_EQUAL_EQUAL:
      predicate = ir::FloatPredicate::OrderedEqual;
      break;
    case TokenKind::T_EXCLAIM_EQUAL:
      predicate = ir::FloatPredicate::UnorderedNotEqual;
      break;
    case TokenKind::T_LESS:
      predicate = ir::FloatPredicate::OrderedLess;
      break;
    case TokenKind::T_LESS_EQUAL:
      predicate = ir::FloatPredicate::OrderedLessEqual;
      break;
    case TokenKind::T_GREATER:
      predicate = ir::FloatPredicate::OrderedGreater;
      break;
    case TokenKind::T_GREATER_EQUAL:
      predicate = ir::FloatPredicate::OrderedGreaterEqual;
      break;
    default:
      return {gen.emitTodoExpr(loc, "float comparison operator")};
  }
  return {gen.emitter_.compareFloat(loc, predicate, left, right)};
}

auto Codegen::ExpressionVisitor::emitBinaryComparisonOpIntegral(
    SourceLocation loc, TokenKind op, ir::TypeRef resultType,
    const Type* leftType, ir::ValueRef left, ir::ValueRef right)
    -> ExpressionResult {
  const bool isSigned = gen.traits.is_signed(leftType);
  ir::IntPredicate predicate;
  switch (op) {
    case TokenKind::T_EQUAL_EQUAL:
      predicate = ir::IntPredicate::Equal;
      break;
    case TokenKind::T_EXCLAIM_EQUAL:
      predicate = ir::IntPredicate::NotEqual;
      break;
    case TokenKind::T_LESS:
      predicate = isSigned ? ir::IntPredicate::SignedLess
                           : ir::IntPredicate::UnsignedLess;
      break;
    case TokenKind::T_LESS_EQUAL:
      predicate = isSigned ? ir::IntPredicate::SignedLessEqual
                           : ir::IntPredicate::UnsignedLessEqual;
      break;
    case TokenKind::T_GREATER:
      predicate = isSigned ? ir::IntPredicate::SignedGreater
                           : ir::IntPredicate::UnsignedGreater;
      break;
    case TokenKind::T_GREATER_EQUAL:
      predicate = isSigned ? ir::IntPredicate::SignedGreaterEqual
                           : ir::IntPredicate::UnsignedGreaterEqual;
      break;
    default:
      return {gen.emitTodoExpr(loc, "integral comparison operator")};
  }
  return {gen.emitter_.compareInt(loc, predicate, left, right)};
}

auto Codegen::ExpressionVisitor::emitBinaryComparisonOpPointer(
    SourceLocation loc, TokenKind op, ir::TypeRef resultType,
    const Type* leftType, ir::ValueRef left, ir::ValueRef right)
    -> ExpressionResult {
  auto intPtrType = gen.emitter_.integerType(64);
  auto leftInt = gen.emitter_.pointerToInt(loc, intPtrType, left);
  auto rightInt = gen.emitter_.pointerToInt(loc, intPtrType, right);
  ir::IntPredicate predicate;
  switch (op) {
    case TokenKind::T_EQUAL_EQUAL:
      predicate = ir::IntPredicate::Equal;
      break;
    case TokenKind::T_EXCLAIM_EQUAL:
      predicate = ir::IntPredicate::NotEqual;
      break;
    case TokenKind::T_LESS:
      predicate = ir::IntPredicate::UnsignedLess;
      break;
    case TokenKind::T_LESS_EQUAL:
      predicate = ir::IntPredicate::UnsignedLessEqual;
      break;
    case TokenKind::T_GREATER:
      predicate = ir::IntPredicate::UnsignedGreater;
      break;
    case TokenKind::T_GREATER_EQUAL:
      predicate = ir::IntPredicate::UnsignedGreaterEqual;
      break;
    default:
      return {gen.emitTodoExpr(loc, "pointer comparison operator")};
  }
  return {gen.emitter_.compareInt(loc, predicate, leftInt, rightInt)};
}

auto Codegen::ExpressionVisitor::emitMemberFunctionPointerEquality(
    SourceLocation loc, const MemberFunctionPointerType* pointerType,
    ir::ValueRef left, ir::ValueRef right) -> ir::ValueRef {
  auto wordType = gen.pointerSizedIntType();
  auto zero = gen.emitter_.constantInt(loc, wordType, 0);
  auto virtualFlag = gen.emitter_.constantInt(loc, wordType, 1);

  auto [leftPointer, leftAdjustment] =
      gen.memberFunctionPointerFields(loc, pointerType, left);
  auto [rightPointer, rightAdjustment] =
      gen.memberFunctionPointerFields(loc, pointerType, right);

  auto samePointer = gen.emitter_.compareInt(loc, ir::IntPredicate::Equal,
                                             leftPointer, rightPointer);
  auto sameAdjustment = gen.emitter_.compareInt(
      loc, ir::IntPredicate::Equal, leftAdjustment, rightAdjustment);

  auto nullPointerField =
      gen.emitter_.compareInt(loc, ir::IntPredicate::Equal, leftPointer, zero);
  auto adjustmentBits = gen.emitter_.binaryOp(loc, ir::BinaryOp::OrInt,
                                              leftAdjustment, rightAdjustment);
  auto virtualBits = gen.emitter_.binaryOp(loc, ir::BinaryOp::AndInt,
                                           adjustmentBits, virtualFlag);
  auto neitherVirtual =
      gen.emitter_.compareInt(loc, ir::IntPredicate::Equal, virtualBits, zero);
  auto bothNull = gen.emitter_.binaryOp(loc, ir::BinaryOp::AndInt,
                                        nullPointerField, neitherVirtual);

  auto sameMember =
      gen.emitter_.binaryOp(loc, ir::BinaryOp::OrInt, sameAdjustment, bothNull);
  return gen.emitter_.binaryOp(loc, ir::BinaryOp::AndInt, samePointer,
                               sameMember);
}

auto Codegen::ExpressionVisitor::emitBinaryComparisonOpMemberFunctionPointer(
    SourceLocation loc, TokenKind op,
    const MemberFunctionPointerType* pointerType, ir::ValueRef left,
    ir::ValueRef right) -> ExpressionResult {
  auto equal = emitMemberFunctionPointerEquality(loc, pointerType, left, right);
  if (op == TokenKind::T_EQUAL_EQUAL) return {equal};
  if (op != TokenKind::T_EXCLAIM_EQUAL)
    return {gen.emitTodoExpr(loc, "member function pointer comparison")};
  auto boolType = gen.emitter_.integerType(1);
  return {gen.emitter_.binaryOp(loc, ir::BinaryOp::XorInt, equal,
                                gen.emitter_.constantInt(loc, boolType, 1))};
}

auto Codegen::ExpressionVisitor::emitBinaryComparisonOp(
    SourceLocation loc, TokenKind op, ir::TypeRef resultType,
    const Type* leftType, ir::ValueRef left, ir::ValueRef right)
    -> ExpressionResult {
  if (gen.traits.is_vector(leftType)) {
    auto elementType = gen.traits.get_element_type(leftType);
    auto lanes =
        emitBinaryComparisonOp(loc, op, resultType, elementType, left, right);
    if (!lanes.value) return lanes;
    return {gen.emitter_.signExtend(loc, lanes.value, resultType)};
  }

  if (gen.traits.is_floating_point(leftType)) {
    return emitBinaryComparisonOpFloat(loc, op, resultType, left, right);
  }

  if (gen.traits.is_pointer(leftType) ||
      gen.traits.is_block_pointer(leftType)) {
    return emitBinaryComparisonOpPointer(loc, op, resultType, leftType, left,
                                         right);
  }

  if (auto pointerType =
          unqualified_cast<MemberFunctionPointerType>(leftType)) {
    return emitBinaryComparisonOpMemberFunctionPointer(loc, op, pointerType,
                                                       left, right);
  }

  auto comparisonType = gen.traits.underlying_type(leftType);

  if (gen.traits.is_null_pointer(comparisonType)) {
    if (op == TokenKind::T_EQUAL_EQUAL || op == TokenKind::T_EXCLAIM_EQUAL)
      return {gen.emitter_.constantInt(loc, resultType,
                                       op == TokenKind::T_EQUAL_EQUAL)};
    return {gen.emitTodoExpr(loc, "nullptr comparison operator")};
  }

  if (gen.traits.is_integral(comparisonType) ||
      gen.traits.is_member_object_pointer(comparisonType) ||
      unqualified_cast<BuiltinMetaInfoType>(comparisonType)) {
    return emitBinaryComparisonOpIntegral(loc, op, resultType, comparisonType,
                                          left, right);
  }

  return {gen.emitTodoExpr(loc, "comparison operator")};
}

auto Codegen::ExpressionVisitor::emitThreeWayComparison(
    ThreeWayComparisonExpressionAST* ast, ExpressionResult left,
    ExpressionResult right) -> ExpressionResult {
  auto comparison = ast->comparison;
  auto object = gen.takeResultObject(ast);
  const bool ownsTemporary = !object;
  if (ownsTemporary) object = gen.newTemp(ast->type, comparison->opLoc);

  auto lessBlock = gen.newBlock();
  auto equalBlock = gen.newBlock();
  auto greaterBlock = gen.newBlock();
  ir::BlockRef unorderedBlock;
  if (ast->unorderedResult) unorderedBlock = gen.newBlock();
  auto endBlock = gen.newBlock();

  auto boolType = gen.convertType(control()->getBoolType());
  auto compare = [&](TokenKind op) {
    return emitBinaryComparisonOp(comparison->opLoc, op, boolType,
                                  comparison->leftExpression->type, left.value,
                                  right.value)
        .value;
  };

  auto loc = comparison->opLoc;
  if (ast->unorderedResult) {
    auto less = compare(TokenKind::T_LESS);
    auto continueAfterLess = gen.newBlock();
    gen.emitter_.condBranch(loc, less, lessBlock, continueAfterLess);

    gen.emitter_.setInsertionBlock(continueAfterLess);
    auto greater = compare(TokenKind::T_GREATER);
    auto continueAfterGreater = gen.newBlock();
    gen.emitter_.condBranch(loc, greater, greaterBlock, continueAfterGreater);

    gen.emitter_.setInsertionBlock(continueAfterGreater);
    auto equal = compare(TokenKind::T_EQUAL_EQUAL);
    gen.emitter_.condBranch(loc, equal, equalBlock, unorderedBlock);
  } else {
    auto equal = compare(TokenKind::T_EQUAL_EQUAL);
    auto continueAfterEqual = gen.newBlock();
    gen.emitter_.condBranch(loc, equal, equalBlock, continueAfterEqual);

    gen.emitter_.setInsertionBlock(continueAfterEqual);
    auto less = compare(TokenKind::T_LESS);
    gen.emitter_.condBranch(loc, less, lessBlock, greaterBlock);
  }

  auto emitCategory = [&](ir::BlockRef block, Symbol* symbol) {
    gen.emitter_.setInsertionBlock(block);
    auto address = gen.staticStorageAddress(comparison->opLoc, symbol);
    auto categoryType = gen.convertType(ast->type);
    auto value = gen.emitter_.load(loc, categoryType, address,
                                   gen.getAlignment(ast->type));
    gen.emitter_.store(loc, value, object, gen.getAlignment(ast->type));
    gen.branch(loc, endBlock);
  };

  emitCategory(lessBlock, ast->lessResult);
  emitCategory(equalBlock, ast->equalResult);
  emitCategory(greaterBlock, ast->greaterResult);
  if (ast->unorderedResult) emitCategory(unorderedBlock, ast->unorderedResult);

  gen.emitter_.setInsertionBlock(endBlock);
  if (ownsTemporary) gen.addTemporaryCleanup(object, ast->type);
  return {object};
}

auto Codegen::ExpressionVisitor::emitBinaryBitwiseOp(
    SourceLocation loc, TokenKind op, ir::TypeRef resultType, ir::ValueRef left,
    ir::ValueRef right) -> ExpressionResult {
  switch (op) {
    case TokenKind::T_CARET:
      return {gen.emitter_.binaryOp(loc, ir::BinaryOp::XorInt, left, right)};
    case TokenKind::T_AMP:
      return {gen.emitter_.binaryOp(loc, ir::BinaryOp::AndInt, left, right)};
    case TokenKind::T_BAR:
      return {gen.emitter_.binaryOp(loc, ir::BinaryOp::OrInt, left, right)};
    default:
      break;
  }
  return {gen.emitTodoExpr(loc, "bitwise operator")};
}

auto Codegen::ExpressionVisitor::binaryExpression(
    SourceLocation opLoc, TokenKind op, ir::TypeRef resultType,
    ExpressionAST* leftExpression, ExpressionAST* rightExpression,
    ExpressionResult leftExpressionResult,
    ExpressionResult rightExpressionResult) -> ExpressionResult {
  if (gen.traits.is_complex(leftExpression->type) ||
      gen.traits.is_complex(rightExpression->type))
    return emitComplexOperation(opLoc, op, leftExpression, rightExpression,
                                leftExpressionResult.value,
                                rightExpressionResult.value);

  switch (op) {
    case TokenKind::T_PLUS:
      if (gen.traits.is_pointer(leftExpression->type) ||
          gen.traits.is_pointer(rightExpression->type)) {
        return emitBinaryArithmeticOpPointer(
            opLoc, op, leftExpression->type, rightExpression->type, resultType,
            leftExpressionResult.value, rightExpressionResult.value);
      }
      return emitBinaryArithmeticOp(opLoc, op, resultType, leftExpression->type,
                                    leftExpressionResult.value,
                                    rightExpressionResult.value);

    case TokenKind::T_MINUS:
      if (gen.traits.is_pointer(leftExpression->type)) {
        return emitBinaryArithmeticOpPointer(
            opLoc, op, leftExpression->type, rightExpression->type, resultType,
            leftExpressionResult.value, rightExpressionResult.value);
      }

      return emitBinaryArithmeticOp(opLoc, op, resultType, leftExpression->type,
                                    leftExpressionResult.value,
                                    rightExpressionResult.value);

    case TokenKind::T_STAR:
    case TokenKind::T_SLASH:
    case TokenKind::T_PERCENT:
      return emitBinaryArithmeticOp(opLoc, op, resultType, leftExpression->type,
                                    leftExpressionResult.value,
                                    rightExpressionResult.value);

    case TokenKind::T_LESS_LESS:
    case TokenKind::T_GREATER_GREATER:
      return emitBinaryShiftOp(opLoc, op, resultType, leftExpression->type,
                               leftExpressionResult.value,
                               rightExpressionResult.value);

    case TokenKind::T_EQUAL_EQUAL:
    case TokenKind::T_EXCLAIM_EQUAL:
    case TokenKind::T_LESS:
    case TokenKind::T_LESS_EQUAL:
    case TokenKind::T_GREATER:
    case TokenKind::T_GREATER_EQUAL:
      return emitBinaryComparisonOp(opLoc, op, resultType, leftExpression->type,
                                    leftExpressionResult.value,
                                    rightExpressionResult.value);

    case TokenKind::T_CARET:
    case TokenKind::T_AMP:
    case TokenKind::T_BAR:
      return emitBinaryBitwiseOp(opLoc, op, resultType,
                                 leftExpressionResult.value,
                                 rightExpressionResult.value);

    default:
      break;
  }

  return {gen.emitTodoExpr(opLoc, to_string(BinaryExpressionAST::Kind))};
}

auto Codegen::ExpressionVisitor::operator()(ConditionalExpressionAST* ast)
    -> ExpressionResult {
  if (gen.traits.is_vector(ast->condition->type))
    return emitVectorConditional(ast);

  auto trueBlock = gen.newBlock();
  auto falseBlock = gen.newBlock();
  auto endBlock = gen.newBlock();

  const bool isVoid = gen.traits.is_void(ast->type);

  const bool sharesResultObject =
      !isVoid && ast->valueCategory == ValueCategory::kPrValue &&
      gen.traits.is_class_or_union(ast->type);

  auto object = sharesResultObject ? gen.takeResultObject(ast) : ir::ValueRef{};

  ir::ValueRef t;
  const Type* type = nullptr;
  if (!isVoid) {
    type = ast->type;
    if (ast->valueCategory != ValueCategory::kPrValue) {
      type = control()->getPointerType(type);
    }
    t = object ? object : gen.newTemp(type, ast->questionLoc);
  }

  gen.condition(ast->condition, trueBlock, falseBlock);

  auto endLoc = lastTokenLocation(ast);

  auto emitArm = [&](ExpressionAST* arm, ir::BlockRef armBlock,
                     SourceLocation storeLoc) {
    gen.emitter_.setInsertionBlock(armBlock);
    auto conditionalEvaluation = ConditionalEvaluation{gen};

    if (isVoid) {
      (void)gen.expression(arm);
    } else if (sharesResultObject) {
      (void)gen.emitPrvalueInto(t, type, arm, storeLoc);
    } else {
      auto armResult = gen.expression(arm);
      gen.emitter_.store(storeLoc, armResult.value, t, gen.getAlignment(type));
    }

    gen.branch(endLoc, endBlock);
  };

  emitArm(ast->iftrueExpression, trueBlock, ast->questionLoc);
  emitArm(ast->iffalseExpression, falseBlock, ast->colonLoc);

  gen.emitter_.setInsertionBlock(endBlock);

  if (isVoid) return {};

  if (sharesResultObject && !object) gen.addTemporaryCleanup(t, type);

  if (format == ExpressionFormat::kSideEffect) return {};

  if (sharesResultObject) return {t};

  auto resultType = gen.convertType(type);
  auto loadOp =
      gen.emitter_.load(ast->colonLoc, resultType, t, gen.getAlignment(type));
  return {loadOp};
}

auto Codegen::ExpressionVisitor::operator()(YieldExpressionAST* ast)
    -> ExpressionResult {
  auto op =
      gen.emitTodoExpr(ast->firstSourceLocation(), to_string(ast->kind()));

  return {op};
}

auto Codegen::ExpressionVisitor::operator()(ThrowExpressionAST* ast)
    -> ExpressionResult {
  gen.emitThrow(ast);
  return {};
}

auto Codegen::ExpressionVisitor::operator()(AssignmentExpressionAST* ast)
    -> ExpressionResult {
  if (auto designated = emitNonAddressableAccess(ast))
    return {designated->value};

  auto rightExpressionResult = gen.expression(ast->rightExpression);
  if (ast->symbol) {
    auto leftExpressionResult = gen.expression(ast->leftExpression);
    if (ast->symbol->isImplicitObjectMemberFunction()) {
      return gen.emitCall(ast->opLoc, ast->symbol, leftExpressionResult,
                          {rightExpressionResult}, ast->isVirtualDispatch, ast);
    } else {
      return gen.emitCall(ast->opLoc, ast->symbol, {},
                          {leftExpressionResult, rightExpressionResult}, false,
                          ast);
    }
  }

  if (ast->op == TokenKind::T_EQUAL) {
    auto leftExpressionResult = gen.expression(ast->leftExpression);

    const auto loc = ast->opLoc;

    auto assignedType = gen.traits.remove_cv(ast->leftExpression->type);
    if (gen.traits.is_class_or_union(assignedType)) {
      rightExpressionResult.value =
          gen.classValueLoad(loc, assignedType, rightExpressionResult.value);
    }

    if (gen.traits.is_atomic(assignedType)) {
      emitAtomicStore(loc, leftExpressionResult.value,
                      rightExpressionResult.value,
                      gen.lvalueAccess(ast->leftExpression).isVolatile);
    } else {
      gen.emitter_.store(loc, rightExpressionResult.value,
                         leftExpressionResult.value,
                         gen.lvalueAccess(ast->leftExpression));
    }

    if (format == ExpressionFormat::kSideEffect) {
      return {};
    }

    if (gen.unit_->language() == LanguageKind::kC) {
      if (gen.traits.is_atomic(assignedType)) return rightExpressionResult;
      auto resultLoc = ast->firstSourceLocation();
      auto resultType = gen.convertType(ast->leftExpression->type);

      auto op =
          gen.emitter_.load(resultLoc, resultType, leftExpressionResult.value,
                            gen.lvalueAccess(ast->leftExpression));

      return {op};
    }

    return leftExpressionResult;
  }

  auto op =
      gen.emitTodoExpr(ast->firstSourceLocation(), to_string(ast->kind()));

  return {op};
}

auto Codegen::ExpressionVisitor::operator()(TargetExpressionAST* ast)
    -> ExpressionResult {
  auto op = gen.targetValue_;
  return {op};
}

auto Codegen::ExpressionVisitor::operator()(RightExpressionAST* ast)
    -> ExpressionResult {
  auto op = gen.targetValue_;
  return {op};
}

auto Codegen::ExpressionVisitor::emitAtomicCompoundAssignment(
    CompoundAssignmentExpressionAST* ast, ExpressionResult operand)
    -> ExpressionResult {
  const auto loc = ast->opLoc;
  const auto binaryOp = get_underlying_binary_op(ast->op);
  const auto isVolatile = gen.lvalueAccess(ast->targetExpression).isVolatile;
  auto address = gen.expression(ast->targetExpression);
  auto objectType = gen.traits.remove_cv(
      gen.traits.remove_atomic(ast->targetExpression->type));
  auto operandType = ast->rightExpression->type;
  const auto yieldsValue = gen.unit_->language() == LanguageKind::kC &&
                           format != ExpressionFormat::kSideEffect;
  const auto result = yieldsValue ? AtomicResult::kUpdated : AtomicResult::kOld;

  ir::ValueRef updated;
  if (gen.traits.is_pointer(objectType)) {
    updated =
        emitAtomicPointerStep(loc, binaryOp, objectType, operandType,
                              address.value, operand.value, isVolatile, result);
  } else if (auto operation = atomicOperation(binaryOp, objectType,
                                              ast->leftExpression->type)) {
    auto value =
        emitArithmeticConversion(loc, operand.value, operandType, objectType);
    updated = gen.emitAtomicUpdate(loc, *operation, objectType, address.value,
                                   value, {.isVolatile = isVolatile}, result);
  } else {
    auto values = gen.emitAtomicUpdateLoop(
        loc, objectType, address.value, isVolatile, [&](ir::ValueRef previous) {
          return compoundAssignedValue(ast, previous, operand);
        });
    if (yieldsValue)
      updated = gen.emitter_.load(loc, gen.convertType(objectType),
                                  values.updated, gen.getAlignment(objectType));
  }

  if (format == ExpressionFormat::kSideEffect) return {};
  if (yieldsValue) return {updated};
  return address;
}

auto Codegen::ExpressionVisitor::compoundAssignedValue(
    CompoundAssignmentExpressionAST* ast, ir::ValueRef targetValue,
    const ExpressionResult& rightExpressionResult) -> ir::ValueRef {
  auto targetExpression = ast->targetExpression;

  std::swap(gen.targetValue_, targetValue);
  std::swap(gen.targetExpression_, targetExpression);
  auto leftExpressionResult = gen.expression(ast->leftExpression);
  std::swap(gen.targetExpression_, targetExpression);
  std::swap(gen.targetValue_, targetValue);

  auto resultType = gen.emitter_.typeOf(leftExpressionResult.value);

  auto binaryOp = get_underlying_binary_op(ast->op);

  auto compoundAssignmentOp = binaryExpression(
      ast->opLoc, binaryOp, resultType, ast->leftExpression,
      ast->rightExpression, leftExpressionResult, rightExpressionResult);

  targetValue = compoundAssignmentOp.value;
  std::swap(gen.targetValue_, targetValue);
  auto sourceExpressionResult = gen.expression(ast->adjustExpression);
  std::swap(gen.targetValue_, targetValue);

  return sourceExpressionResult.value;
}

auto Codegen::ExpressionVisitor::operator()(
    CompoundAssignmentExpressionAST* ast) -> ExpressionResult {
  if (auto designated = emitNonAddressableAccess(ast))
    return {designated->value};

  auto rightExpressionResult = gen.expression(ast->rightExpression);
  if (ast->symbol) {
    auto targetExpressionResult = gen.expression(ast->targetExpression);
    if (ast->symbol->isImplicitObjectMemberFunction()) {
      return gen.emitCall(ast->opLoc, ast->symbol, targetExpressionResult,
                          {rightExpressionResult}, ast->isVirtualDispatch, ast);
    } else {
      return gen.emitCall(ast->opLoc, ast->symbol, {},
                          {targetExpressionResult, rightExpressionResult},
                          false, ast);
    }
  }

  if (gen.traits.is_atomic(ast->targetExpression->type)) {
    return emitAtomicCompoundAssignment(ast, rightExpressionResult);
  }

  auto targetExpressionResult = gen.expression(ast->targetExpression);

  auto loc = ast->opLoc;

  auto assignedValue = compoundAssignedValue(ast, targetExpressionResult.value,
                                             rightExpressionResult);

  gen.emitter_.store(loc, assignedValue, targetExpressionResult.value,
                     gen.lvalueAccess(ast->targetExpression));

  if (format == ExpressionFormat::kSideEffect) {
    return {};
  }

  if (gen.unit_->language() == LanguageKind::kC) {
    auto loadType = gen.emitter_.typeOf(assignedValue);
    auto op = gen.emitter_.load(loc, loadType, targetExpressionResult.value,
                                gen.lvalueAccess(ast->targetExpression));
    return {op};
  }

  return targetExpressionResult;
}

auto Codegen::ExpressionVisitor::operator()(PackExpansionExpressionAST* ast)
    -> ExpressionResult {
  auto op =
      gen.emitTodoExpr(ast->firstSourceLocation(), to_string(ast->kind()));

  return {op};
}

auto Codegen::ExpressionVisitor::operator()(DesignatedInitializerClauseAST* ast)
    -> ExpressionResult {
  auto op =
      gen.emitTodoExpr(ast->firstSourceLocation(), to_string(ast->kind()));
  return {op};
}

auto Codegen::ExpressionVisitor::operator()(TypeTraitExpressionAST* ast)
    -> ExpressionResult {
  if (ast->value.has_value()) {
    auto resultType = gen.convertType(ast->type);
    auto loc = ast->firstSourceLocation();
    auto op = gen.emitter_.constantInt(loc, resultType, ast->value.value());
    return {op};
  }

  auto op =
      gen.emitTodoExpr(ast->firstSourceLocation(), to_string(ast->kind()));

  return {op};
}

auto Codegen::ExpressionVisitor::operator()(ConditionExpressionAST* ast)
    -> ExpressionResult {
  auto var = ast->symbol;
  if (!var) return {};

  gen.emitConditionVariable(ast);

  auto local = gen.findOrCreateLocal(var);

  if (!local.has_value()) {
    gen.unit_->error(
        ast->firstSourceLocation(),
        std::format("cannot find local variable '{}'", to_string(var->name())));
    return {};
  }

  return {gen.loadReferenceBinding(ast->firstSourceLocation(), var->type(),
                                   local.value())};
}

auto Codegen::ExpressionVisitor::operator()(EqualInitializerAST* ast)
    -> ExpressionResult {
  return gen.expression(ast->expression, format);
}

auto Codegen::ExpressionVisitor::operator()(BracedInitListAST* ast)
    -> ExpressionResult {
  if (!ast->type) {
    return {gen.emitTodoExpr(ast->firstSourceLocation(),
                             "braced-init-list without type")};
  }

  auto loc = ast->firstSourceLocation();
  if (auto element = listInitializedElement(gen.traits, ast)) {
    if (is_glvalue(ast) || !gen.traits.is_class_or_union(ast->type))
      return gen.expression(element);
  }

  if (gen.traits.is_class_or_union(ast->type))
    return {gen.emitAggregateObject(ast, ast->type, ast, loc)};

  if (auto object = gen.takeResultObject(ast)) {
    gen.emitAggregateInit(object, ast->type, ast, {},
                          gen.resultObjectSubobject());
    return {object};
  }

  if (gen.traits.is_vector(ast->type))
    return {gen.emitVectorInitializer(ast->type, ast)};

  auto type = gen.convertType(ast->type);
  auto ptrType = gen.emitter_.pointerType(type);
  auto temp = gen.emitter_.allocate(loc, ptrType, gen.getAlignment(ast->type));

  gen.emitAggregateInit(temp, ast->type, ast);

  auto op = gen.emitter_.load(loc, type, temp, gen.getAlignment(ast->type));
  return {op};
}

auto Codegen::ExpressionVisitor::operator()(ParenInitializerAST* ast)
    -> ExpressionResult {
  if (auto value = Initializer{ast}.singleExpression())
    return gen.expression(value, format);

  auto op =
      gen.emitTodoExpr(ast->firstSourceLocation(), to_string(ast->kind()));

  return {op};
}

auto Codegen::NewInitializerVisitor::operator()(NewParenInitializerAST* ast)
    -> NewInitializerResult {
  for (auto node : ListView{ast->expressionList}) {
    auto value = gen.expression(node);
  }

  return {};
}

auto Codegen::NewInitializerVisitor::operator()(NewBracedInitializerAST* ast)
    -> NewInitializerResult {
  auto bracedInitListResult = gen.expression(ast->bracedInitList);

  return {};
}

auto Codegen::arrayElementAddress(SourceLocation loc, ir::ValueRef address,
                                  const Type* elementType, std::size_t index)
    -> ir::ValueRef {
  auto indexType = emitter_.integerType(32);
  auto indexOp =
      emitter_.constantInt(loc, indexType, static_cast<std::int64_t>(index));
  auto elementPtrType = emitter_.rebindPointerType(emitter_.typeOf(address),
                                                   convertType(elementType));
  auto element = emitter_.pointerAdd(loc, elementPtrType, address, indexOp);
  recordSubobjectAddress(
      element, elementType, address, elementType,
      index * control()->memoryLayout()->sizeOf(elementType).value_or(1));
  return element;
}

void Codegen::emitArrayCopy(SourceLocation loc, ir::ValueRef destination,
                            ir::ValueRef source, const Type* arrayType,
                            FunctionSymbol* elementConstructor) {
  if (!elementConstructor) {
    if (control()->memoryLayout()->sizeOf(arrayType))
      emitter_.copyObject(loc, destination, source, convertType(arrayType));
    return;
  }

  auto elementType = traits.remove_all_extents(arrayType);
  auto constructionScope = CleanupScopeGuard{*this, loc};
  auto initializedCount = beginArrayConstruction(loc, destination, arrayType);
  auto elementPtrType = emitter_.pointerType(convertType(elementType));
  auto count =
      arrayElementCount(loc, arrayType, convertType(control()->getSizeType()));

  emitIndexLoop(loc, count, /*reverse=*/false, [&](ir::ValueRef index) {
    auto fullExpression = FullExpression{*this, loc};
    auto target = emitter_.pointerAdd(loc, elementPtrType, destination, index);
    auto element = emitter_.pointerAdd(loc, elementPtrType, source, index);
    auto arguments = defaultArguments(elementConstructor, 1);
    arguments.insert(arguments.begin(), ExpressionResult{element});
    (void)emitCtorCall(loc, elementConstructor, target, arguments,
                       /*completeObject=*/true);
    advanceArrayConstruction(loc, initializedCount, elementType);
  });
}

auto Codegen::emitWholeArrayCopy(SourceLocation loc, ir::ValueRef address,
                                 const Type* type,
                                 FunctionSymbol* elementConstructor,
                                 ExpressionAST* initializer) -> bool {
  auto source = Initializer{initializer}.singleExpression();
  if (!isWholeArrayCopy(traits, source, type)) return false;

  if (auto sourceAddress = expression(source).value)
    emitArrayCopy(loc, address, sourceAddress, type, elementConstructor);
  return true;
}

void Codegen::emitArrayInitialization(SourceLocation loc, ir::ValueRef address,
                                      const Type* type,
                                      FunctionSymbol* constructor,
                                      ExpressionAST* initializer) {
  if (constructor) {
    emitConstructorInitialization(loc, address, type, constructor, initializer);
    return;
  }
  arrayInit(address, type, initializer);
}

void Codegen::arrayInit(ir::ValueRef address, const Type* type,
                        ExpressionAST* init, ir::ValueRef elementCount) {
  if (!init) return;

  if (auto initializer = ast_cast<DefaultInitializerExpressionAST>(init))
    return arrayInit(address, type, initializer->expression, elementCount);

  if (ast_cast<EqualInitializerAST>(init))
    return arrayInit(address, type, Initializer{init}.clause(), elementCount);

  if (auto stringInit = stringLiteralInitialization(
          traits, type, Initializer{init}.singleExpression())) {
    auto loc = init->firstSourceLocation();

    auto source = expression(stringInit->literal).value;
    if (!source) return;
    auto sourceSize = getSize(stringInit->literal->type);
    if (auto destinationSize = control()->memoryLayout()->sizeOf(type)) {
      if (*destinationSize) {
        emitter_.zeroInitialize(loc, address, convertType(type));
        emitter_.memcpy(loc, address, source,
                        std::min<std::uint64_t>(sourceSize, *destinationSize));
      }
    } else if (elementCount) {
      auto elementType = traits.remove_all_extents(type);
      emitArrayLoop(loc, address, elementType, elementCount, false,
                    [&](ir::ValueRef element) {
                      emitter_.zeroInitialize(loc, element,
                                              convertType(elementType));
                    });
      emitter_.memcpy(loc, address, source, sourceSize);
    }
    return;
  }

  if (emitWholeArrayCopy(init->firstSourceLocation(), address, type,
                         /*elementConstructor=*/nullptr, init))
    return;

  auto braced = ast_cast<BracedInitListAST>(init);
  if (!braced) return;

  emitAggregateInit(address, type, braced, elementCount);
}

auto Codegen::emitVectorInitializer(const Type* type, BracedInitListAST* ast)
    -> ir::ValueRef {
  auto loc = ast->firstSourceLocation();
  auto vector = unqualified_cast<VectorType>(type);
  auto elementType = convertType(vector->elementType());
  std::vector<ir::ValueRef> elements;
  for (auto element : ListView{Initializer{ast}.expressionList()})
    elements.push_back(expression(element).value);
  while (elements.size() < vector->elementCount())
    elements.push_back(emitter_.constantZero(loc, elementType));
  return emitter_.vectorFromElements(loc, convertType(type), elements);
}

auto Codegen::subobjectStorageSize(const Type* type, Symbol* subobject)
    -> std::uint64_t {
  if (!is_potentially_overlapping_subobject(subobject) ||
      !traits.is_class_or_union(type))
    return getSize(type);
  if (traits.is_empty(type)) return 0;
  if (symbol_cast<BaseClassSymbol>(subobject))
    return traits.non_virtual_size(type);
  return potentiallyOverlappingMemberSize(type);
}

void Codegen::emitAggregateInit(ir::ValueRef address, const Type* type,
                                BracedInitListAST* ast,
                                ir::ValueRef elementCount, Symbol* subobject) {
  auto loc = ast->firstSourceLocation();
  auto clause = singleInitializerClause(ast);
  if (auto stringInit = stringLiteralInitialization(traits, type, clause);
      stringInit && stringInit->compatible) {
    arrayInit(address, traits.remove_cv(type), clause, elementCount);
    return;
  }
  if (auto element = listInitializedElement(traits, ast)) {
    if (holdsClassValue(type))
      (void)emitPrvalueInto(address, type, element, loc, subobject);
    else
      emitter_.store(loc, expression(element).value, address,
                     addressAlignment(address, type));
    return;
  }
  if (traits.is_vector(type)) {
    emitter_.store(loc, emitVectorInitializer(type, ast), address,
                   addressAlignment(address, type));
    return;
  }
  auto constructionScope = CleanupScopeGuard{*this, loc};
  auto initializedCount = beginArrayConstruction(loc, address, type);
  emitAggregateElements(address, type, Initializer{ast}.expressionList(), loc,
                        initializedCount, elementCount, subobject);
  emitImplicitArrayElements(address, type, ast, initializedCount, elementCount);
}

void Codegen::emitConstructorInitialization(SourceLocation loc,
                                            ir::ValueRef address,
                                            const Type* type,
                                            FunctionSymbol* constructor,
                                            ExpressionAST* initializer) {
  if (!traits.is_array(type)) {
    (void)emitCtorCall(loc, constructor, address,
                       constructorArguments(initializer), true);
    return;
  }

  if (emitWholeArrayCopy(loc, address, type, constructor, initializer)) return;

  auto elementType = traits.remove_all_extents(type);
  auto constructionScope = CleanupScopeGuard{*this, loc};
  auto initializedCount = beginArrayConstruction(loc, address, type);
  auto count =
      arrayElementCount(loc, type, convertType(control()->getSizeType()));

  emitArrayLoop(loc, address, elementType, count, /*reverse=*/false,
                [&](ir::ValueRef element) {
                  auto fullExpression = FullExpression{*this, loc};
                  (void)emitCtorCall(loc, constructor, element,
                                     constructorArguments(initializer), true);
                  advanceArrayConstruction(loc, initializedCount, elementType);
                });
}

void Codegen::emitArrayElementInit(ir::ValueRef elementAddress,
                                   const Type* elementType,
                                   ExpressionAST* node) {
  auto loc = node->firstSourceLocation();

  if (auto nested = ast_cast<BracedInitListAST>(node)) {
    emitAggregateInit(elementAddress, elementType, nested);
    return;
  }

  if (traits.is_array(elementType)) {
    arrayInit(elementAddress, elementType, node);
    return;
  }

  if (holdsClassValue(elementType)) {
    (void)emitPrvalueInto(elementAddress, elementType, node, loc);
    return;
  }

  auto value = expression(node);
  emitter_.store(loc, value.value, elementAddress,
                 addressAlignment(elementAddress, elementType));
}

void Codegen::emitImplicitArrayElements(ir::ValueRef address, const Type* type,
                                        BracedInitListAST* ast,
                                        ir::ValueRef initializedCount,
                                        ir::ValueRef elementCount) {
  auto element = ast->implicitElement;
  if (!element) return;

  auto arrayType = type_cast<BoundedArrayType>(traits.remove_cv(type));
  if (!traits.is_array(type)) return;

  auto loc = ast->firstSourceLocation();
  auto elementType = traits.get_element_type(type);
  auto countType = convertType(control()->getSizeType());
  auto initializer = element->initializer();
  auto extent = arrayType ? std::optional{arrayType->size()} : std::nullopt;
  ir::ValueRef outerCount;
  if (!extent) {
    if (!elementCount) elementCount = arrayElementCount(loc, type, countType);
    auto innerCount = arrayElementCount(loc, elementType, countType);
    outerCount = emitter_.binaryOp(loc, ir::BinaryOp::UnsignedDiv, elementCount,
                                   innerCount);
  }

  for (auto range : implicitlyInitializedElements(unit_, ast, extent)) {
    auto first = arrayElementAddress(loc, address, elementType, range.begin);
    auto begin = emitter_.constantInt(loc, countType, range.begin);
    auto end = range.end ? emitter_.constantInt(loc, countType, *range.end)
                         : outerCount;
    auto count = emitter_.binaryOp(loc, ir::BinaryOp::SubInt, end, begin);

    emitArrayLoop(
        loc, first, elementType, count, /*reverse=*/false,
        [&](ir::ValueRef elementAddress) {
          auto fullExpression = FullExpression{*this, loc};
          recordSubobjectAddress(
              elementAddress, elementType, first, elementType,
              control()->memoryLayout()->sizeOf(elementType).value_or(1));
          emitArrayElementInit(elementAddress, elementType, initializer);
          advanceArrayConstruction(loc, initializedCount, elementType);
        });
  }
}

void Codegen::emitAggregateInit(ir::ValueRef address, const Type* type,
                                List<ExpressionAST*>* initializerList,
                                SourceLocation location, Symbol* subobject) {
  auto constructionScope = CleanupScopeGuard{*this, location};
  auto initializedCount = beginArrayConstruction(location, address, type);
  emitAggregateElements(address, type, initializerList, location,
                        initializedCount, {}, subobject);
}

void Codegen::emitAggregateElements(ir::ValueRef address, const Type* type,
                                    List<ExpressionAST*>* initializerList,
                                    SourceLocation location,
                                    ir::ValueRef initializedCount,
                                    ir::ValueRef elementCount,
                                    Symbol* subobject) {
  auto loc = location;

  std::optional<DefaultInitializerObjectGuard> defaultInitializerObject;
  if (traits.is_class_or_union(type)) {
    const auto hasDefaultInitializer =
        std::ranges::any_of(ListView{initializerList}, [](ExpressionAST* node) {
          return ast_cast<DefaultInitializerExpressionAST>(node) != nullptr;
        });

    if (hasDefaultInitializer) {
      auto objectPointerType = control()->getPointerType(type);
      auto slotType = emitter_.pointerType(convertType(objectPointerType));
      auto slot =
          emitter_.allocate(loc, slotType, getAlignment(objectPointerType));
      emitter_.store(loc, address, slot, getAlignment(objectPointerType));
      auto classSymbol = unqualified_cast<ClassType>(type)->symbol();
      defaultInitializerObject.emplace(
          *this, CurrentObject{slot, classSymbol->resolvedDefinition()});
    }
  }

  if (is_potentially_overlapping_subobject(subobject)) {
    if (auto storageSize = subobjectStorageSize(type, subobject))
      emitter_.memsetZero(loc, address, storageSize,
                          addressAlignment(address, type));
  } else if (auto size = control()->memoryLayout()->sizeOf(type);
             size && *size) {
    emitter_.zeroInitialize(loc, address, convertType(type));
  } else if (elementCount && traits.is_array(type)) {
    auto elementType = traits.remove_all_extents(type);
    emitArrayLoop(loc, address, elementType, elementCount, false,
                  [&](ir::ValueRef element) {
                    emitter_.zeroInitialize(loc, element,
                                            convertType(elementType));
                  });
  }

  if (traits.is_array(type) || traits.is_vector(type) ||
      traits.is_complex(type)) {
    auto elementType = traits.get_element_type(type);

    std::size_t index = 0;
    for (auto node : ListView{initializerList}) {
      if (auto desig = ast_cast<DesignatedInitializerClauseAST>(node)) {
        emitDesignatedInit(address, type, desig);
        auto subscript =
            ast_cast<SubscriptDesignatorAST>(desig->designatorList->value);
        if (auto range = designatedArrayRange(unit_, subscript))
          index = *range->end;
        continue;
      }

      auto elementAddress = arrayElementAddress(node->firstSourceLocation(),
                                                address, elementType, index++);
      emitArrayElementInit(elementAddress, elementType, node);
      advanceArrayConstruction(node->firstSourceLocation(), initializedCount,
                               elementType);
    }
  } else if (traits.is_class_or_union(type)) {
    auto classType = unqualified_cast<ClassType>(type);
    if (!classType || !classType->symbol()) return;
    auto classSymbol = classType->symbol();

    if (auto elemType = traits.initializer_list_element_type(type)) {
      std::uint64_t count = 0;
      for (auto it = initializerList; it; it = it->next) ++count;

      std::vector<FieldSymbol*> fields;
      for (auto field :
           views::members(classSymbol) | views::non_static_fields) {
        fields.push_back(field);
      }
      if (fields.size() != 2) return;

      auto elemIrType = convertType(elemType);
      auto elemPtrType = emitter_.pointerType(elemIrType);
      auto intType = emitter_.integerType(32);

      ir::ValueRef beginPtr;
      if (count > 0) {
        auto extension =
            lifetimeExtension_ &&
                    lifetimeExtension_->extendsBackingArray(initializerList)
                ? lifetimeExtension_
                : nullptr;
        auto arrayType = control()->getBoundedArrayType(elemType, count);
        auto array = extension ? extension->backingArrayStorage(arrayType, loc)
                               : newTemp(arrayType, loc);
        emitAggregateInit(array, arrayType, initializerList, loc);
        if (extension) {
          extension->extendObject(array, arrayType, loc);
        } else {
          addTemporaryCleanup(array, arrayType);
        }
        auto zeroIdx = emitter_.constantInt(loc, intType, 0);
        beginPtr = emitter_.pointerAdd(loc, elemPtrType, array, zeroIdx);
      } else {
        beginPtr = emitter_.nullPointer(loc, elemPtrType);
      }

      auto layout = classSymbol->layout();
      auto storeField = [&](size_t idx, ir::ValueRef value) {
        auto field = fields[idx];
        std::uint32_t memberIndex = static_cast<std::uint32_t>(idx);
        if (layout) {
          if (auto fi = layout->getFieldInfo(field)) memberIndex = fi->index;
        }
        auto memberAddr =
            memberAddress(loc, address, field->type(), memberIndex);
        emitter_.store(loc, value, memberAddr, getAlignment(field->type()));
      };

      storeField(0, beginPtr);

      auto sizeIrType = convertType(fields[1]->type());
      auto sizeConst = emitter_.constantInt(loc, sizeIrType, count);
      storeField(1, sizeConst);
      return;
    }

    if (classType->isUnion()) {
      auto it = initializerList;
      if (!it) return;

      auto& expr = it->value;

      FieldSymbol* targetField = nullptr;

      if (auto desig = ast_cast<DesignatedInitializerClauseAST>(expr)) {
        emitDesignatedInit(address, type, desig);
        return;
      }

      for (auto field :
           views::members(classSymbol) | views::non_static_fields) {
        targetField = field;
        break;
      }

      if (!targetField) return;

      auto layout = classSymbol->layout();
      std::uint32_t memberIndex = 0;
      if (layout) {
        if (auto fi = layout->getFieldInfo(targetField)) {
          memberIndex = fi->index;
        }
      }

      auto elemLoc = expr->firstSourceLocation();

      auto memberAddr =
          memberAddress(elemLoc, address, targetField->type(), memberIndex);
      recordSubobjectAddress(memberAddr, targetField->type(), address, type,
                             /*offset=*/0);

      if (auto nested = ast_cast<BracedInitListAST>(expr)) {
        emitAggregateInit(memberAddr, targetField->type(), nested);
      } else if (traits.is_array(targetField->type())) {
        arrayInit(memberAddr, targetField->type(), expr);
      } else if (traits.is_class_or_union(
                     traits.remove_cv(targetField->type()))) {
        (void)emitPrvalueInto(memberAddr, targetField->type(), expr,
                              expr->firstSourceLocation());
      } else {
        auto val = expression(expr);
        emitter_.store(elemLoc, val.value, memberAddr,
                       addressAlignment(memberAddr, targetField->type()));
      }
      addSubobjectCleanup(elemLoc, memberAddr, targetField->type(), true);
    } else {
      auto aggregateElements = traits.aggregate_elements(classSymbol);
      auto layout = classSymbol->layout();
      size_t elementIndex = 0;

      for (auto node : ListView{initializerList}) {
        if (auto desig = ast_cast<DesignatedInitializerClauseAST>(node)) {
          emitDesignatedInit(address, type, desig);

          if (desig->designatorList) {
            if (auto dot =
                    ast_cast<DotDesignatorAST>(desig->designatorList->value);
                dot && dot->symbol) {
              for (size_t i = 0; i < aggregateElements.size(); ++i) {
                if (aggregateElements[i] == dot->symbol) {
                  elementIndex = i + 1;
                  break;
                }
              }
            }
          }
          continue;
        }

        if (elementIndex >= aggregateElements.size()) break;

        auto element = aggregateElements[elementIndex++];
        auto elementType = subobjectType(element);
        if (!elementType) continue;

        auto elemLoc = node->firstSourceLocation();

        auto elementAddress =
            subobjectAddress(elemLoc, address, classSymbol, element);
        if (!elementAddress) continue;

        std::optional<ClassLayout::MemberInfo> fi;
        if (auto field = symbol_cast<FieldSymbol>(element); field && layout)
          fi = layout->getFieldInfo(field);

        if (fi && fi->bitWidth > 0) {
          emitBitFieldInit(elemLoc, elementAddress,
                           symbol_cast<FieldSymbol>(element), node);
        } else if (auto nested = ast_cast<BracedInitListAST>(node)) {
          emitAggregateInit(elementAddress, elementType, nested, {}, element);
        } else if (traits.is_array(elementType)) {
          arrayInit(elementAddress, elementType, node);
        } else if (holdsClassValue(elementType)) {
          (void)emitPrvalueInto(elementAddress, elementType, node,
                                node->firstSourceLocation(), element);
        } else {
          auto val = expression(node);
          emitter_.store(elemLoc, val.value, elementAddress,
                         addressAlignment(elementAddress, elementType));
        }
        addSubobjectCleanup(elemLoc, elementAddress, elementType,
                            symbol_cast<FieldSymbol>(element) != nullptr);
      }
    }
  } else {
    auto it = initializerList;
    if (!it) return;

    auto val = expression(it->value);
    emitter_.store(loc, val.value, address, addressAlignment(address, type));
  }
}

void Codegen::emitDesignatedInit(ir::ValueRef address, const Type* type,
                                 DesignatedInitializerClauseAST* ast) {
  ir::ValueRef currentAddr = address;
  std::vector<ir::ValueRef> addresses{address};
  const Type* currentType = type;
  FieldSymbol* currentBitField = nullptr;

  for (auto desigIt = ast->designatorList; desigIt; desigIt = desigIt->next) {
    auto designator = desigIt->value;

    if (auto dot = ast_cast<DotDesignatorAST>(designator)) {
      auto field = dot->symbol;
      if (!field) return;

      auto classType = unqualified_cast<ClassType>(currentType);
      if (!classType || !classType->symbol()) return;

      auto classSymbol = classType->symbol();
      auto fieldClass = symbol_cast<ClassSymbol>(field->parent());

      if (fieldClass && classSymbol != fieldClass) {
        for (auto& target : addresses)
          target = navigateToClass(ast->firstSourceLocation(), target,
                                   classSymbol, fieldClass);
        currentAddr = addresses.front();
        classSymbol = fieldClass;
      }

      auto layout = classSymbol->layout();

      ClassLayout::MemberInfo fieldInfo;
      currentBitField = nullptr;
      if (layout) {
        if (auto fi = layout->getFieldInfo(field)) {
          fieldInfo = *fi;
          if (fi->bitWidth > 0)
            currentBitField = symbol_cast<FieldSymbol>(field);
        }
      }

      auto elemLoc = dot->firstSourceLocation();

      for (auto& target : addresses)
        target = fieldAddress(elemLoc, target, field, fieldInfo);
      currentAddr = addresses.front();
      currentType = traits.remove_cv(field->type());

    } else if (auto subscript = ast_cast<SubscriptDesignatorAST>(designator)) {
      currentBitField = nullptr;
      auto elementType = traits.get_element_type(currentType);
      auto elemLoc = subscript->firstSourceLocation();
      auto range = designatedArrayRange(unit_, subscript);
      if (!range) return;
      std::vector<ir::ValueRef> elements;
      for (auto target : addresses) {
        for (auto index = range->begin; index < *range->end; ++index)
          elements.push_back(
              arrayElementAddress(elemLoc, target, elementType, index));
      }
      addresses = std::move(elements);
      if (addresses.empty()) return;
      currentAddr = addresses.front();
      currentType = traits.remove_cv(elementType);
    }
  }

  auto initExpr = Initializer{ast->initializer}.clause();

  if (!initExpr) return;

  auto elemLoc = initExpr->firstSourceLocation();

  if (ast->constructorSymbol) {
    List<ExpressionAST*>* argumentList = nullptr;
    if (auto braced = ast_cast<BracedInitListAST>(initExpr)) {
      argumentList = constructorArgumentList(braced);
    } else if (auto paren = ast_cast<ParenInitializerAST>(initExpr)) {
      argumentList = Initializer{paren}.expressionList();
    } else {
      argumentList = make_list_node<ExpressionAST>(unit_->arena(), initExpr);
    }

    std::vector<ExpressionResult> arguments;
    for (auto it = argumentList; it; it = it->next)
      arguments.push_back(expression(it->value));

    (void)emitCtorCall(initExpr->firstSourceLocation(), ast->constructorSymbol,
                       currentAddr, arguments, /*completeObject=*/true);
  } else if (currentBitField) {
    emitBitFieldInit(elemLoc, currentAddr, currentBitField, initExpr);
  } else if (auto nested = ast_cast<BracedInitListAST>(initExpr)) {
    emitAggregateInit(currentAddr, currentType, nested);
  } else if (traits.is_class_or_union(traits.remove_cv(currentType))) {
    (void)emitPrvalueInto(currentAddr, currentType, initExpr,
                          initExpr->firstSourceLocation());
  } else {
    auto val = expression(initExpr);
    emitter_.store(
        elemLoc, val.value, currentAddr,
        objectAccess(currentType, addressAlignment(currentAddr, currentType)));
  }
  for (std::size_t index = 1; index < addresses.size(); ++index) {
    if (currentBitField) {
      auto owner = symbol_cast<ClassSymbol>(currentBitField->parent());
      auto info = owner->layout()->getFieldInfo(currentBitField);
      if (!info) return;
      auto field = bitfieldInfo(owner, *info);
      auto isVolatile = traits.is_volatile(currentType);
      auto value = emitter_.loadBitfield(
          elemLoc, convertType(currentType), currentAddr, field,
          traits.is_signed(currentType), isVolatile);
      emitter_.storeBitfield(elemLoc, value, addresses[index], field,
                             isVolatile);
    } else {
      emitter_.copyObject(elemLoc, addresses[index], currentAddr,
                          convertType(currentType));
    }
  }
  addSubobjectCleanup(elemLoc, currentAddr, currentType, true);
}

auto Codegen::bitfieldInfo(const ClassSymbol* owner,
                           const ClassLayout::MemberInfo& info)
    -> ir::BitfieldInfo {
  auto alignment = static_cast<std::uint64_t>(owner->alignment());
  if (info.offset != 0)
    alignment = std::min(alignment, info.offset & (~info.offset + 1));
  return {.bitOffset = info.bitOffset,
          .bitWidth = info.bitWidth,
          .storageSize = info.allocUnitSizeBytes,
          .alignment = alignment};
}

void Codegen::emitBitFieldInit(SourceLocation loc, ir::ValueRef address,
                               FieldSymbol* field, ExpressionAST* init) {
  auto owner = symbol_cast<ClassSymbol>(field->parent());
  auto info = owner->layout()->getFieldInfo(field);
  if (!info) return;

  if (auto equalInit = ast_cast<EqualInitializerAST>(init))
    init = equalInit->expression;

  if (auto braced = ast_cast<BracedInitListAST>(init))
    init = Initializer{braced}.expressionList()
               ? Initializer{braced}.expressionList()->value
               : nullptr;

  auto value = init ? expression(init).value
                    : emitter_.constantInt(loc, convertType(field->type()), 0);

  emitter_.storeBitfield(loc, value, address, bitfieldInfo(owner, *info),
                         traits.is_volatile(field->type()));
}

auto Codegen::ExpressionVisitor::emitClassConstruction(
    ExpressionAST* ast, SourceLocation loc, const Type* classType,
    List<ExpressionAST*>* argList, FunctionSymbol* constructorSymbol)
    -> ExpressionResult {
  classType = gen.traits.remove_cv(gen.traits.remove_atomic(classType));

  auto classT = type_cast<ClassType>(classType);
  if (!classT || !classT->symbol())
    return {gen.emitTodoExpr(loc, "class construction: no class symbol")};

  auto object = gen.takeResultObject(ast);
  auto subobject = object ? gen.resultObjectSubobject() : nullptr;
  const bool ownsTemporary = !object;
  if (ownsTemporary) object = gen.newTemp(classType, loc);

  std::vector<ExpressionResult> args;
  for (auto it = argList; it; it = it->next)
    args.push_back(gen.expression(it->value));

  int argCount = static_cast<int>(args.size());

  if (!constructorSymbol && argCount != 0)
    return {gen.emitTodoExpr(loc, "class construction: no recorded ctor")};

  if (!argList && gen.requiresZeroInitialization(classType, constructorSymbol))
    gen.emitZeroInitialization(loc, object, classType, subobject);

  if (constructorSymbol) {
    (void)gen.emitCtorCall(loc, constructorSymbol, object, args,
                           /*completeObject=*/true, {},
                           is_potentially_overlapping_subobject(subobject));
  }

  if (ownsTemporary) gen.addTemporaryCleanup(object, classType);

  return {object};
}

auto Codegen::baseStructorVTTArgument(SourceLocation loc,
                                      ClassSymbol* targetClass,
                                      bool virtualBase) -> ir::ValueRef {
  if (!currentFunctionSymbol_ || !targetClass) return {};
  targetClass = targetClass->resolvedDefinition();
  auto currentClass =
      symbol_cast<ClassSymbol>(currentFunctionSymbol_->parent());
  if (!currentClass) return {};
  currentClass = currentClass->resolvedDefinition();

  if (targetClass == currentClass && entryBlock_ &&
      emitter_.blockParameterCount(entryBlock_) == 1)
    return vttAddress(loc, currentClass, 0);

  auto vtableLayout = currentClass->vtableLayout();
  if (!vtableLayout) return {};

  if (auto principal = currentFunctionSymbol_->structorPrincipal(); principal) {
    std::size_t index = 0;
    if (targetClass != currentClass) {
      const auto& subVTTs = virtualBase ? vtableLayout->virtualBaseSubVTTs
                                        : vtableLayout->baseSubVTTs;
      auto found =
          std::ranges::find(subVTTs, targetClass, &VTableLayout::SubVTT::base);
      if (found == subVTTs.end()) return {};
      index = found->index;
    }
    return vttAddress(loc, currentClass, index);
  }

  auto currentVTT = vttParameter(currentFunctionSymbol_);
  if (!currentVTT) return {};

  if (targetClass == currentClass) return currentVTT;

  auto found = std::ranges::find(vtableLayout->baseSubVTTs, targetClass,
                                 &VTableLayout::SubVTT::base);
  if (found == vtableLayout->baseSubVTTs.end()) return {};
  auto indexType = convertType(control()->getIntType());
  auto offset = emitter_.constantInt(loc, indexType, found->index);
  return emitter_.pointerAdd(loc, emitter_.typeOf(currentVTT), currentVTT,
                             offset);
}

auto Codegen::emitCall(SourceLocation loc, FunctionSymbol* symbol,
                       ExpressionResult thisValue,
                       std::vector<ExpressionResult> arguments,
                       bool isVirtualDispatch, ExpressionAST* resultOwner,
                       bool baseObjectStructor, ir::ValueRef structorVTT,
                       bool potentiallyOverlapping) -> ExpressionResult {
  auto functionType = loweredFunctionType(symbol);

  return emitCall(loc, functionType, symbol, isVirtualDispatch, thisValue,
                  std::move(arguments),
                  takeIndirectResultObject(resultOwner, functionType), {},
                  baseObjectStructor, structorVTT, potentiallyOverlapping);
}

auto Codegen::referenceArgument(SourceLocation loc, const Type* paramType,
                                ir::ValueRef value) -> ir::ValueRef {
  if (emitter_.typeKind(emitter_.typeOf(value)) == ir::TypeKind::Pointer)
    return value;
  auto elementType = traits.remove_reference(paramType);
  auto temporary = newTemp(elementType, loc);
  emitter_.store(loc, value, temporary, getAlignment(elementType));
  return temporary;
}

void Codegen::appendCallArgument(SourceLocation loc, const Type* paramType,
                                 const ClassValueAbi& abi, ir::ValueRef value,
                                 std::vector<ir::ValueRef>& args) {
  if (traits.is_reference(paramType)) {
    args.push_back(referenceArgument(loc, paramType, value));
    return;
  }

  if (!usesClassValueAbi(paramType) &&
      abi.kind == ClassValueAbi::Kind::Direct) {
    args.push_back(value);
    return;
  }

  if (isClassValueDestroyedInCallee(paramType)) cancelCleanup(value);
  abiLowerClassArgument(loc, paramType, abi, value, args);
}

auto Codegen::lowerCallArguments(SourceLocation loc,
                                 const FunctionType* functionType,
                                 const FunctionAbi& functionAbi,
                                 std::span<const ExpressionResult> arguments,
                                 std::vector<ir::ValueRef> implicitArguments)
    -> CallArguments {
  CallArguments lowered;
  lowered.values = std::move(implicitArguments);
  auto& args = lowered.values;
  auto& parameterAbis = lowered.parameters;
  auto& ellipsisArgumentCount = lowered.ellipsisCount;
  const auto& paramTypes = functionType->parameterTypes();
  std::vector<const Type*> variadicTypes;
  for (std::size_t i = paramTypes.size(); i < arguments.size(); ++i)
    variadicTypes.push_back(arguments[i].type);
  auto implicitCount = args.size();
  auto returnAbi = classifyClassValueAbi(functionType->returnType(),
                                         ClassValueAbiContext::Return);
  if (returnAbi.kind == ClassValueAbi::Kind::Indirect) ++implicitCount;
  auto argumentAbis = classifyFunctionParametersAbi(
      unit_, functionType, implicitCount, variadicTypes);
  parameterAbis = functionAbi.parameters;

  for (size_t i = 0; i < arguments.size(); ++i) {
    auto val = arguments[i].value;
    if (!val) continue;

    if (i >= paramTypes.size()) {
      auto before = args.size();
      auto type = arguments[i].type;
      auto abi = argumentAbis[i];
      if (usesClassValueAbi(type) || abi.kind != ClassValueAbi::Kind::Direct) {
        abiLowerClassArgument(loc, type, abi, val, args);
      } else {
        args.push_back(val);
      }
      ellipsisArgumentCount += args.size() - before;
      auto prefix = before;
      if (returnAbi.kind == ClassValueAbi::Kind::Indirect) ++prefix;
      parameterAbis.resize(prefix);
      for (auto index = before; index < args.size(); ++index) {
        ir::ParameterAbi parameter;
        if (abi.passedInMemory) {
          parameter = {.kind = ir::ParameterAbiKind::ByValue,
                       .indirectType = convertType(type),
                       .alignment = abi.indirectAlignment};
        }
        parameterAbis.push_back(parameter);
      }
      continue;
    }

    appendCallArgument(loc, paramTypes[i], argumentAbis[i], val, args);
  }

  return lowered;
}

auto Codegen::emitCall(SourceLocation loc, const FunctionType* functionType,
                       FunctionSymbol* symbol, bool isVirtualDispatch,
                       ExpressionResult thisValue,
                       std::vector<ExpressionResult> arguments,
                       ir::ValueRef resultObject, ir::ValueRef calleeValue,
                       bool baseObjectStructor, ir::ValueRef structorVTT,
                       bool potentiallyOverlapping) -> ExpressionResult {
  if (!functionType) return {};

  loc = implicitLocation(loc);

  if (symbol && thisValue.value &&
      expandsTrivialSpecialMember(symbol, potentiallyOverlapping))
    return emitTrivialSpecialMemberCall(loc, symbol, functionType, thisValue,
                                        arguments);

  const auto calleeOf = [&](FunctionSymbol* callee) {
    return baseObjectStructor ? findOrCreateBaseObjectStructor(callee)
                              : findOrCreateFunction(callee);
  };

  if (!structorVTT && !isVirtualDispatch && thisValue.value &&
      takesVTTParameter(symbol)) {
    auto targetClass = symbol_cast<ClassSymbol>(symbol->parent());
    structorVTT = baseStructorVTTArgument(loc, targetClass);
  }

  const auto functionAbi = calleeAbi(functionType, symbol, thisValue);

  std::vector<ir::ValueRef> args;
  if (thisValue.value) {
    args.push_back(thisValue.value);
  }
  if (structorVTT) args.push_back(structorVTT);

  auto loweredArguments = lowerCallArguments(loc, functionType, functionAbi,
                                             arguments, std::move(args));
  args = std::move(loweredArguments.values);
  auto& parameterAbis = loweredArguments.parameters;
  auto ellipsisArgumentCount = loweredArguments.ellipsisCount;

  const auto returnsThis = structorReturnsThis(symbol);

  std::vector<ir::TypeRef> resultTypes;
  ir::ValueRef sretTemp;
  if (returnsThis) {
    if (symbol && !isVirtualDispatch) {
      auto funcOp = calleeOf(symbol);
      auto results = emitter_.functionResultTypes(funcOp);
      resultTypes.insert(resultTypes.end(), results.begin(), results.end());
    } else if (!args.empty()) {
      resultTypes.push_back(emitter_.typeOf(args[0]));
    }
  } else {
    sretTemp = abiPrepareResult(loc, functionType->returnType(), resultTypes,
                                resultObject);
  }

  if (sretTemp) {
    args.insert(args.begin(), sretTemp);
  }

  ir::CallInfo callInfo;

  if (isVirtualDispatch) {
    int slotIndex = vtableSlotIndex(symbol);

    auto objectPtr = thisValue.value;

    auto objectPtrType = emitter_.typeOf(objectPtr);
    if (auto ptrPtrType =
            emitter_.asType(ir::TypeKind::Pointer, objectPtrType)) {
      if (auto ptrType = emitter_.asType(ir::TypeKind::Pointer,
                                         emitter_.elementType(ptrPtrType))) {
        objectPtr =
            emitter_.load(loc, emitter_.elementType(ptrPtrType), objectPtr, 4);
      }
    }

    auto i8Type = emitter_.integerType(8);
    auto i8PtrType = emitter_.pointerType(i8Type);
    auto i8PtrPtrType = emitter_.pointerType(i8PtrType);

    auto vtablePtr =
        emitter_.load(loc, i8PtrPtrType, vptrAddress(loc, objectPtr),
                      getAlignment(symbol->parent()->type()));

    auto offsetType = convertType(control()->getIntType());
    auto offsetOp = emitter_.constantInt(loc, offsetType, slotIndex);

    auto funcPtrAddr =
        emitter_.pointerAdd(loc, i8PtrPtrType, vtablePtr, offsetOp);

    auto funcPtr = emitter_.load(loc, i8PtrType, funcPtrAddr, pointerSize());

    callInfo.indirectCallee = funcPtr;
  } else if (!symbol) {
    callInfo.indirectCallee = calleeValue;
  } else {
    callInfo.callee = this->functionName(calleeOf(symbol));
  }

  std::vector<ir::ValueRef> argumentRefs;
  for (auto argument : args) argumentRefs.push_back(argument);

  std::vector<ir::TypeRef> resultTypeRefs;
  for (auto resultType : resultTypes) resultTypeRefs.push_back(resultType);

  if (functionType->isVariadic()) {
    callInfo.variadicCalleeType =
        variadicCalleeType(argumentRefs, ellipsisArgumentCount, resultTypeRefs);
  }

  callInfo.arguments = argumentRefs;
  callInfo.results = resultTypeRefs;
  callInfo.parameters = parameterAbis;
  callInfo.resultAbi = functionAbi.resultAbi;

  auto callResults = emitCallWithUnwind(
      loc, callInfo, isNonThrowingCall(symbol, functionType));

  if (returnsThis) return {};

  auto result =
      abiFinishResult(loc, functionType->returnType(), callResults, sretTemp);

  if (sretTemp && !resultObject)
    addTemporaryCleanup(sretTemp, functionType->returnType());

  return result;
}

auto Codegen::expandsTrivialSpecialMember(FunctionSymbol* function,
                                          bool potentiallyOverlapping) -> bool {
  if (!traits.is_trivial_special_member(function)) return false;
  auto functionType = type_cast<FunctionType>(function->type());
  if (!functionType || functionType->parameterTypes().empty()) return true;
  auto classSymbol = symbol_cast<ClassSymbol>(function->parent());
  if (!classSymbol) return false;
  auto objectType = classSymbol->resolvedDefinition()->type();
  if (traits.is_empty(objectType)) return true;
  if (function->isConstructor() && !potentiallyOverlapping) return true;
  return traits.data_size(objectType) == getSize(objectType);
}

auto Codegen::emitTrivialSpecialMemberCall(
    SourceLocation loc, FunctionSymbol* function,
    const FunctionType* functionType, ExpressionResult thisValue,
    std::span<const ExpressionResult> arguments) -> ExpressionResult {
  const auto& parameterTypes = functionType->parameterTypes();
  if (parameterTypes.empty() || arguments.empty()) return {};

  auto parameterType = parameterTypes.front();
  auto objectType = traits.remove_cvref(parameterType);
  auto result = function->isConstructor() ? ExpressionResult{}
                                          : ExpressionResult{thisValue.value};
  if (traits.is_empty(objectType)) return result;

  auto source = referenceArgument(loc, parameterType, arguments.front().value);
  emitter_.copyObject(loc, thisValue.value, source, convertType(objectType));
  return result;
}

void Codegen::emitCaptureInit(ClassSymbol* classSymbol, ir::ValueRef closure,
                              LambdaCaptureAST* capture,
                              ExpressionAST* initializer) {
  auto field = capture_field(capture);
  if (!field) return;

  auto layout = classSymbol->layout();
  if (!layout) return;

  auto fieldInfo = layout->getFieldInfo(field);
  if (!fieldInfo) return;

  auto loc = capture->firstSourceLocation();
  auto fieldPtr = memberAddress(loc, closure, field->type(), fieldInfo->index);

  emitFieldInitializer(loc, field, fieldPtr, initializer);
  addSubobjectCleanup(loc, fieldPtr, field->type(), true);
}

auto Codegen::emitCtorCall(SourceLocation loc, FunctionSymbol* ctor,
                           ir::ValueRef thisPtr,
                           std::vector<ExpressionResult> args,
                           bool completeObject, ir::ValueRef vtt,
                           bool potentiallyOverlapping) -> ExpressionResult {
  auto target = ctor;
  if (completeObject) {
    if (auto variant = ctor->completeObjectVariant()) target = variant;
  } else if (auto principal = ctor->structorPrincipal()) {
    target = principal;
  }

  auto targetClass = symbol_cast<ClassSymbol>(target->parent());
  if (targetClass) targetClass = targetClass->resolvedDefinition();
  if (!vtt && !completeObject && takesVTTParameter(target))
    vtt = baseStructorVTTArgument(loc, targetClass);

  if (ctor->inheritedConstructorOrigin() &&
      loweredFunctionType(target)->isVariadic()) {
    auto definition = emittedFunctionSymbol(target)->resolvedDefinition();
    emitInlinedConstructor(loc, definition, thisPtr,
                           {.body = definition->declaration()->functionBody,
                            .arguments = std::move(args),
                            .vtt = vtt});
    return {};
  }

  return emitCall(loc, target, {thisPtr}, std::move(args),
                  /*isVirtualDispatch=*/false, /*resultOwner=*/nullptr,
                  /*baseObjectStructor=*/!completeObject, vtt,
                  potentiallyOverlapping || !completeObject);
}

void Codegen::emitInlinedConstructor(SourceLocation loc,
                                     FunctionSymbol* constructor,
                                     ir::ValueRef thisPtr,
                                     InlinedConstructor inlined) {
  auto classSymbol = constructor->enclosingClass();
  auto thisType = traits.add_pointer(classSymbol->type());
  auto thisValue = newTemp(thisType, loc);
  emitter_.store(loc, thisPtr, thisValue, getAlignment(thisType));

  auto currentObject = CurrentObjectGuard{*this, {thisValue, classSymbol}};
  auto defaultInitializerObject = DefaultInitializerObjectGuard{*this, {}};
  auto enclosingFunction = std::exchange(currentFunctionSymbol_, constructor);
  auto enclosingConstructor = std::exchange(inlinedConstructor_, &inlined);

  (void)functionBody(inlined.body);

  currentFunctionSymbol_ = enclosingFunction;
  inlinedConstructor_ = enclosingConstructor;
}

auto Codegen::ExpressionVisitor::emitArithmeticConversion(
    SourceLocation loc, ir::ValueRef value, const Type* sourceType,
    const Type* targetType) -> ir::ValueRef {
  if (auto type = gen.traits.underlying_type(sourceType)) sourceType = type;
  if (auto type = gen.traits.underlying_type(targetType)) targetType = type;
  if (gen.traits.is_same(sourceType, targetType)) return value;

  return emitElementConversion(loc, value, sourceType, targetType,
                               gen.emitter_.typeOf(value),
                               gen.convertType(targetType));
}

auto Codegen::ExpressionVisitor::emitElementConversion(
    SourceLocation loc, ir::ValueRef value, const Type* sourceType,
    const Type* targetType, ir::TypeRef sourceScalar, ir::TypeRef resultType)
    -> ir::ValueRef {
  const auto sourceIsFloating = gen.traits.is_floating_point(sourceType);
  const auto targetIsFloating = gen.traits.is_floating_point(targetType);
  const auto sourceWidth = gen.emitter_.scalarWidth(sourceScalar);

  if (sourceIsFloating && targetIsFloating) {
    auto targetWidth = gen.emitter_.scalarWidth(gen.convertType(targetType));
    if (sourceWidth == targetWidth) return value;
    if (sourceWidth < targetWidth)
      return gen.emitter_.floatExtend(loc, value, resultType);
    return gen.emitter_.floatTruncate(loc, value, resultType);
  }

  if (!sourceIsFloating && targetIsFloating) {
    if (gen.traits.is_signed(sourceType))
      return gen.emitter_.signedIntToFloat(loc, value, resultType);
    return gen.emitter_.unsignedIntToFloat(loc, value, resultType);
  }

  if (sourceIsFloating && !targetIsFloating) {
    if (gen.traits.is_signed(targetType))
      return gen.emitter_.floatToSignedInt(loc, value, resultType);
    return gen.emitter_.floatToUnsignedInt(loc, value, resultType);
  }

  auto targetWidth = gen.emitter_.scalarWidth(gen.convertType(targetType));

  if (sourceWidth == targetWidth) return value;
  if (targetWidth < sourceWidth)
    return gen.emitter_.truncate(loc, value, resultType);
  if (gen.traits.is_signed(sourceType))
    return gen.emitter_.signExtend(loc, value, resultType);
  return gen.emitter_.zeroExtend(loc, value, resultType);
}

auto Codegen::ExpressionVisitor::emitVectorBooleanConversion(
    SourceLocation loc, ir::ValueRef value, const Type* sourceType)
    -> ir::ValueRef {
  auto zero = gen.emitter_.zero(loc, gen.emitter_.typeOf(value));
  if (gen.traits.is_floating_point(sourceType)) {
    return gen.emitter_.compareFloat(loc, ir::FloatPredicate::UnorderedNotEqual,
                                     value, zero);
  }
  return gen.emitter_.compareInt(loc, ir::IntPredicate::NotEqual, value, zero);
}

auto Codegen::ExpressionVisitor::emitComplexPart(SourceLocation loc,
                                                 ir::ValueRef value,
                                                 const ComplexType* complexType,
                                                 std::int64_t position)
    -> ir::ValueRef {
  auto elementType = gen.convertType(complexType->elementType());
  return gen.emitter_.extractValue(loc, elementType, value, position);
}

auto Codegen::ExpressionVisitor::makeComplexValue(
    SourceLocation loc, const ComplexType* complexType, ir::ValueRef real,
    ir::ValueRef imag) -> ir::ValueRef {
  auto resultType = gen.convertType(complexType);
  auto value = gen.emitter_.undef(loc, resultType);
  value = gen.emitter_.insertValue(loc, resultType, value, real, 0);
  return gen.emitter_.insertValue(loc, resultType, value, imag, 1);
}

auto Codegen::ExpressionVisitor::emitComplexOperand(
    SourceLocation loc, ir::ValueRef value, const Type* sourceType,
    const ComplexType* targetType) -> ir::ValueRef {
  auto elementType = targetType->elementType();

  if (auto sourceComplex = unqualified_cast<ComplexType>(sourceType)) {
    auto real = emitArithmeticConversion(
        loc, emitComplexPart(loc, value, sourceComplex, 0),
        sourceComplex->elementType(), elementType);
    auto imag = emitArithmeticConversion(
        loc, emitComplexPart(loc, value, sourceComplex, 1),
        sourceComplex->elementType(), elementType);
    return makeComplexValue(loc, targetType, real, imag);
  }

  auto real = emitArithmeticConversion(loc, value, sourceType, elementType);
  auto imag = gen.emitter_.constantZero(loc, gen.convertType(elementType));
  return makeComplexValue(loc, targetType, real, imag);
}

auto Codegen::ExpressionVisitor::emitComplexConversion(
    ImplicitCastExpressionAST* ast) -> ExpressionResult {
  auto loc = ast->firstSourceLocation();
  auto operand = gen.expression(ast->expression);
  if (!operand.value) return {};

  auto sourceType = ast->expression->type;

  if (auto targetComplex = unqualified_cast<ComplexType>(ast->type)) {
    return {emitComplexOperand(loc, operand.value, sourceType, targetComplex)};
  }

  auto sourceComplex = unqualified_cast<ComplexType>(sourceType);
  if (!sourceComplex) return {};

  auto real = emitComplexPart(loc, operand.value, sourceComplex, 0);
  return {emitArithmeticConversion(loc, real, sourceComplex->elementType(),
                                   ast->type)};
}

auto Codegen::ExpressionVisitor::emitAtomicLoad(SourceLocation loc,
                                                const Type* valueType,
                                                ir::ValueRef address,
                                                bool isVolatile)
    -> ir::ValueRef {
  return gen.emitter_.atomicLoad(loc, gen.convertType(valueType), address,
                                 {.isVolatile = isVolatile});
}

void Codegen::ExpressionVisitor::emitAtomicStore(SourceLocation loc,
                                                 ir::ValueRef address,
                                                 ir::ValueRef value,
                                                 bool isVolatile) {
  gen.emitter_.atomicStore(loc, value, address, {.isVolatile = isVolatile});
}

auto Codegen::ExpressionVisitor::atomicOperation(TokenKind binaryOp,
                                                 const Type* objectType,
                                                 const Type* operationType)
    -> std::optional<ir::AtomicOperation> {
  const auto isSum =
      binaryOp == TokenKind::T_PLUS || binaryOp == TokenKind::T_MINUS;
  if (gen.traits.is_floating_point(objectType)) {
    if (!isSum || !gen.traits.is_same(objectType, operationType))
      return std::nullopt;
    if (control()->memoryLayout()->sizeOf(objectType).value_or(0) > 8)
      return std::nullopt;
  } else {
    if (!gen.traits.is_integral_or_enum(objectType)) return std::nullopt;
    if (!gen.traits.is_integral_or_enum(operationType)) return std::nullopt;
    if (gen.traits.is_bool(objectType)) return std::nullopt;
    if (type_cast<BitIntType>(objectType)) return std::nullopt;
    if (type_cast<UnsignedBitIntType>(objectType)) return std::nullopt;
  }

  switch (binaryOp) {
    case TokenKind::T_PLUS:
      return ir::AtomicOperation::Add;
    case TokenKind::T_MINUS:
      return ir::AtomicOperation::Sub;
    case TokenKind::T_AMP:
      return ir::AtomicOperation::And;
    case TokenKind::T_BAR:
      return ir::AtomicOperation::Or;
    case TokenKind::T_CARET:
      return ir::AtomicOperation::Xor;
    default:
      return std::nullopt;
  }
}

auto Codegen::ExpressionVisitor::emitAtomicPointerStep(
    SourceLocation loc, TokenKind binaryOp, const Type* pointerType,
    const Type* stepType, ir::ValueRef address, ir::ValueRef step,
    bool isVolatile, AtomicResult result) -> ir::ValueRef {
  const auto operation = binaryOp == TokenKind::T_PLUS
                             ? ir::AtomicOperation::Add
                             : ir::AtomicOperation::Sub;
  auto old = gen.emitAtomicUpdate(
      loc, operation, pointerType, address,
      gen.scaledAtomicOperand(loc, pointerType, stepType, step),
      {.isVolatile = isVolatile}, AtomicResult::kOld);
  if (result == AtomicResult::kOld) return old;
  return emitBinaryArithmeticOpPointer(loc, binaryOp, pointerType, stepType,
                                       gen.convertType(pointerType), old, step)
      .value;
}

auto Codegen::ExpressionVisitor::emitAtomicIncrDecr(
    SourceLocation loc, TokenKind op, const Type* atomicType,
    ir::ValueRef address, bool postfix, bool isVolatile) -> ExpressionResult {
  auto objectType = gen.traits.remove_cv(gen.traits.remove_atomic(atomicType));
  const auto binaryOp =
      op == TokenKind::T_PLUS_PLUS ? TokenKind::T_PLUS : TokenKind::T_MINUS;
  const auto yieldsLvalue =
      !postfix && gen.unit_->language() != LanguageKind::kC;
  const auto result =
      postfix || yieldsLvalue ? AtomicResult::kOld : AtomicResult::kUpdated;

  ir::ValueRef value;
  if (gen.traits.is_pointer(objectType)) {
    auto stepType = gen.traits.make_signed(control()->getSizeType());
    value =
        emitAtomicPointerStep(loc, binaryOp, objectType, stepType, address,
                              stepValue(loc, stepType, 1), isVolatile, result);
  } else if (auto operation =
                 atomicOperation(binaryOp, objectType, objectType)) {
    value = gen.emitAtomicUpdate(loc, *operation, objectType, address,
                                 stepValue(loc, objectType, 1),
                                 {.isVolatile = isVolatile}, result);
  } else {
    auto load = [&](ir::ValueRef storage) {
      return gen.emitter_.load(loc, gen.convertType(objectType), storage,
                               gen.getAlignment(objectType));
    };
    auto values = gen.emitAtomicUpdateLoop(
        loc, objectType, address, isVolatile, [&](ir::ValueRef previous) {
          return incrementedValue(loc, objectType, op, load(previous));
        });
    value = load(postfix ? values.previous : values.updated);
  }

  if (yieldsLvalue) return {address};
  return {value};
}

auto Codegen::ExpressionVisitor::emitComplexToBoolean(
    ImplicitCastExpressionAST* ast) -> ExpressionResult {
  auto loc = ast->firstSourceLocation();
  auto operand = gen.expression(ast->expression);
  if (!operand.value) return {};

  auto complexType = unqualified_cast<ComplexType>(ast->expression->type);
  if (!complexType) return {};

  auto elementType = complexType->elementType();
  auto boolType = gen.convertType(ast->type);
  auto zero = gen.emitter_.constantZero(loc, gen.convertType(elementType));

  auto realNotZero =
      emitBinaryComparisonOp(
          loc, TokenKind::T_EXCLAIM_EQUAL, boolType, elementType,
          emitComplexPart(loc, operand.value, complexType, 0), zero)
          .value;

  auto imagNotZero =
      emitBinaryComparisonOp(
          loc, TokenKind::T_EXCLAIM_EQUAL, boolType, elementType,
          emitComplexPart(loc, operand.value, complexType, 1), zero)
          .value;

  if (!realNotZero || !imagNotZero) return {};

  return {gen.emitter_.binaryOp(loc, ir::BinaryOp::OrInt, realNotZero,
                                imagNotZero)};
}

auto Codegen::ExpressionVisitor::codegenBuiltinComplex(CallExpressionAST* ast)
    -> ExpressionResult {
  auto loc = ast->firstSourceLocation();
  auto resultType = gen.convertType(ast->type);

  auto value = gen.emitter_.undef(loc, resultType);
  std::int64_t position = 0;

  for (auto argument : ListView{ast->expressionList}) {
    if (position >= 2) break;
    auto part = gen.expression(argument);
    if (!part.value) return {};
    value =
        gen.emitter_.insertValue(loc, resultType, value, part.value, position);
    ++position;
  }

  return {value};
}

auto Codegen::ExpressionVisitor::codegenBuiltinHugeVal(CallExpressionAST* ast)
    -> ExpressionResult {
  auto loc = ast->firstSourceLocation();
  auto type = gen.convertType(control()->getDoubleType());
  auto op = gen.emitter_.constantLiteral(
      loc, type,
      ir::Initializer::floatingValue(
          gen.emitter_.floatingType(ir::FloatKind::Double),
          std::numeric_limits<double>::infinity()));
  return {op};
}

auto Codegen::ExpressionVisitor::codegenBuiltinHugeValf(CallExpressionAST* ast)
    -> ExpressionResult {
  auto loc = ast->firstSourceLocation();
  auto type = gen.convertType(control()->getFloatType());
  auto op = gen.emitter_.constantLiteral(
      loc, type,
      ir::Initializer::floatingValue(
          gen.emitter_.floatingType(ir::FloatKind::Single),
          std::numeric_limits<float>::infinity()));
  return {op};
}

auto Codegen::ExpressionVisitor::codegenBuiltinHugeVall(CallExpressionAST* ast)
    -> ExpressionResult {
  auto loc = ast->firstSourceLocation();
  auto type = gen.convertType(control()->getLongDoubleType());
  auto op = gen.emitter_.constantLiteral(
      loc, type,
      ir::Initializer::floatingValue(type,
                                     std::numeric_limits<double>::infinity()));
  return {op};
}

auto Codegen::ExpressionVisitor::codegenBuiltinCFStringMakeConstantString(
    CallExpressionAST* ast) -> ExpressionResult {
  auto loc = ast->firstSourceLocation();
  auto argument = ast->expressionList ? ast->expressionList->value : nullptr;
  auto literal = ast_cast<StringLiteralExpressionAST>(
      stripParentheses(stripImplicitCasts(argument)));
  if (!literal) return {};
  auto record = gen.constantStringRecord(loc, literal->literal);
  return {
      gen.emitter_.addressOfSymbol(loc, gen.convertType(ast->type), record)};
}

auto Codegen::ExpressionVisitor::codegenBuiltinNans(CallExpressionAST* ast)
    -> ExpressionResult {
  auto loc = ast->firstSourceLocation();
  auto type = gen.convertType(control()->getDoubleType());
  auto op = gen.emitter_.signalingNaN(loc, type);
  return {op};
}

auto Codegen::ExpressionVisitor::codegenBuiltinNansf(CallExpressionAST* ast)
    -> ExpressionResult {
  auto loc = ast->firstSourceLocation();
  auto type = gen.convertType(control()->getFloatType());
  auto op = gen.emitter_.signalingNaN(loc, type);
  return {op};
}

auto Codegen::ExpressionVisitor::codegenBuiltinNansl(CallExpressionAST* ast)
    -> ExpressionResult {
  auto loc = ast->firstSourceLocation();
  auto type = gen.convertType(control()->getLongDoubleType());
  auto op = gen.emitter_.signalingNaN(loc, type);
  return {op};
}

auto Codegen::ExpressionVisitor::codegenBuiltinAlloca(CallExpressionAST* ast)
    -> ExpressionResult {
  auto loc = ast->firstSourceLocation();
  auto args = ListView{ast->expressionList};
  auto it = args.begin();
  if (it == args.end()) return {};
  auto sizeVal = gen.expression(*it);
  if (!sizeVal.value) return {};
  auto i8Type = gen.emitter_.integerType(8);
  auto ptrType = gen.emitter_.pointerType(i8Type);
  auto alignment = control()->memoryLayout()->alignedAttributeAlignment();
  ++it;
  if (it != args.end()) {
    auto constant = ast_cast<ConstExpressionAST>(*it);
    if (!constant || !constant->constValue) return {};
    auto integer = std::get_if<ConstInt>(constant->constValue);
    if (!integer) return {};
    alignment = integer->toUIntMax() / 8;
  }
  return {gen.emitter_.dynamicAllocate(loc, ptrType, sizeVal.value, alignment)};
}

auto Codegen::ExpressionVisitor::floatClassificationOperand(
    CallExpressionAST* ast)
    -> std::optional<std::pair<SourceLocation, ir::ValueRef>> {
  auto args = ListView{ast->expressionList};
  auto it = args.begin();
  if (it == args.end()) return std::nullopt;

  auto operand = gen.expression(*it);
  if (!operand.value) return std::nullopt;
  if (!(gen.emitter_.typeKind(gen.emitter_.typeOf(operand.value)) ==
        ir::TypeKind::Floating))
    return std::nullopt;

  return std::pair{ast->firstSourceLocation(), operand.value};
}

auto Codegen::ExpressionVisitor::codegenBuiltinIsNan(CallExpressionAST* ast)
    -> ExpressionResult {
  auto operand = floatClassificationOperand(ast);
  if (!operand) return {};
  auto [loc, value] = *operand;

  return {gen.emitter_.compareFloat(loc, ir::FloatPredicate::Unordered, value,
                                    value)};
}

auto Codegen::ExpressionVisitor::codegenBuiltinIsInf(CallExpressionAST* ast)
    -> ExpressionResult {
  auto operand = floatClassificationOperand(ast);
  if (!operand) return {};
  auto [loc, value] = *operand;

  auto floatType = gen.emitter_.typeOf(value);
  auto infinity = std::numeric_limits<double>::infinity();

  auto positiveInfinity = gen.emitter_.constantLiteral(
      loc, floatType, ir::Initializer::floatingValue(floatType, infinity));

  auto negativeInfinity = gen.emitter_.constantLiteral(
      loc, floatType, ir::Initializer::floatingValue(floatType, -infinity));

  auto isPositiveInfinity = gen.emitter_.compareFloat(
      loc, ir::FloatPredicate::OrderedEqual, value, positiveInfinity);

  auto isNegativeInfinity = gen.emitter_.compareFloat(
      loc, ir::FloatPredicate::OrderedEqual, value, negativeInfinity);

  return {gen.emitter_.binaryOp(loc, ir::BinaryOp::OrInt, isPositiveInfinity,
                                isNegativeInfinity)};
}

auto Codegen::ExpressionVisitor::codegenBuiltinIsFinite(CallExpressionAST* ast)
    -> ExpressionResult {
  auto operand = floatClassificationOperand(ast);
  if (!operand) return {};
  auto [loc, value] = *operand;

  auto floatType = gen.emitter_.typeOf(value);
  auto infinity = std::numeric_limits<double>::infinity();

  auto positiveInfinity = gen.emitter_.constantLiteral(
      loc, floatType, ir::Initializer::floatingValue(floatType, infinity));

  auto negativeInfinity = gen.emitter_.constantLiteral(
      loc, floatType, ir::Initializer::floatingValue(floatType, -infinity));

  auto belowInfinity = gen.emitter_.compareFloat(
      loc, ir::FloatPredicate::OrderedLess, value, positiveInfinity);

  auto aboveNegativeInfinity = gen.emitter_.compareFloat(
      loc, ir::FloatPredicate::OrderedGreater, value, negativeInfinity);

  return {gen.emitter_.binaryOp(loc, ir::BinaryOp::AndInt, belowInfinity,
                                aboveNegativeInfinity)};
}

auto Codegen::ExpressionVisitor::codegenBuiltinSignbit(CallExpressionAST* ast)
    -> ExpressionResult {
  auto operand = floatClassificationOperand(ast);
  if (!operand) return {};
  auto [loc, value] = *operand;

  auto floatType = gen.emitter_.typeOf(value);
  auto bitsType = gen.emitter_.integerType(gen.emitter_.scalarWidth(floatType));

  auto bits = gen.emitter_.reinterpretBits(loc, value, bitsType);

  auto zero = gen.emitter_.constantInt(loc, bitsType, 0);

  return {
      gen.emitter_.compareInt(loc, ir::IntPredicate::SignedLess, bits, zero)};
}

auto Codegen::ExpressionVisitor::codegenBuiltinAtomic(CallExpressionAST* ast)
    -> ExpressionResult {
  return gen.emitAtomicBuiltin(ast);
}

auto Codegen::ExpressionVisitor::codegenBuiltinBzero(CallExpressionAST* ast)
    -> ExpressionResult {
  auto loc = ast->firstSourceLocation();
  auto args = ListView{ast->expressionList};
  auto it = args.begin();
  if (it == args.end()) return {};
  auto destVal = gen.expression(*it);
  if (!destVal.value) return {};
  ++it;
  if (it == args.end()) return {};
  auto sizeVal = gen.expression(*it);
  if (!sizeVal.value) return {};
  auto memoryLayout = gen.control()->memoryLayout();
  auto sizeType = gen.emitter_.integerType(memoryLayout->sizeOfSizeType() * 8);
  auto zero =
      gen.emitter_.constantLiteral(loc, gen.emitter_.integerType(8),
                                   ir::Initializer::integerValue(sizeType, 0));
  std::vector<ir::ValueRef> inputs{destVal.value, zero, sizeVal.value};
  auto op =
      gen.emitter_.builtinCall(loc, std::vector<ir::TypeRef>{},
                               std::string_view("__builtin_memset"), inputs);
  return {op};
}

auto Codegen::ExpressionVisitor::emitMemberPointerAccess(
    BinaryExpressionAST* ast) -> ExpressionResult {
  auto loc = ast->firstSourceLocation();

  auto object = gen.expression(ast->leftExpression);
  auto memberPointer = gen.expression(ast->rightExpression);
  if (!object.value || !memberPointer.value) return {};

  auto charPointerType =
      gen.emitter_.rebindPointerType(gen.emitter_.typeOf(object.value),
                                     gen.convertType(control()->getCharType()));

  auto base = gen.emitter_.bitcast(loc, charPointerType, object.value);

  auto address =
      gen.emitter_.pointerAdd(loc, charPointerType, base, memberPointer.value);

  auto resultType = gen.convertType(control()->getPointerType(ast->type));

  return {gen.pointerCast(loc, resultType, address)};
}

auto Codegen::ExpressionVisitor::emitMemberFunctionPointerCall(
    CallExpressionAST* ast, BinaryExpressionAST* access) -> ExpressionResult {
  auto pointerType = type_cast<MemberFunctionPointerType>(
      gen.traits.remove_cvref(access->rightExpression->type));
  if (!pointerType) return {};

  auto functionType = type_cast<FunctionType>(pointerType->functionType());
  if (!functionType) return {};

  auto loc = ast->firstSourceLocation();

  auto object = gen.expression(access->leftExpression);
  auto memberPointer = gen.expression(access->rightExpression);
  if (!object.value || !memberPointer.value) return {};

  auto wordType = gen.pointerSizedIntType();
  const auto wordSize =
      static_cast<std::int64_t>(control()->memoryLayout()->sizeOfPointer());
  auto i8PtrType = gen.emitter_.pointerType(gen.emitter_.integerType(8));
  auto i8PtrPtrType = gen.emitter_.pointerType(i8PtrType);

  auto constantWord = [&](std::int64_t value) -> ir::ValueRef {
    return gen.emitter_.constantInt(loc, wordType, value);
  };

  auto [pointerField, adjustmentField] =
      gen.memberFunctionPointerFields(loc, pointerType, memberPointer.value);

  auto objectAddress = gen.pointerCast(loc, i8PtrType, object.value);

  auto thisAdjustment =
      gen.emitter_.binaryOp(loc, ir::BinaryOp::ArithmeticShiftRight,
                            adjustmentField, constantWord(1));

  auto thisValue =
      gen.emitter_.pointerAdd(loc, i8PtrType, objectAddress, thisAdjustment);

  auto virtualBit = gen.emitter_.binaryOp(loc, ir::BinaryOp::AndInt,
                                          adjustmentField, constantWord(1));
  auto isVirtual = gen.emitter_.compareInt(loc, ir::IntPredicate::NotEqual,
                                           virtualBit, constantWord(0));

  auto virtualBlock = gen.newBlock();
  auto directBlock = gen.newBlock();
  auto callBlock = gen.newBlock();
  auto calleeArgument =
      gen.emitter_.addBlockParameter(callBlock, i8PtrType, loc);

  gen.emitter_.condBranch(loc, isVirtual, virtualBlock, directBlock);

  gen.emitter_.setInsertionBlock(virtualBlock);
  {
    auto vtable = gen.emitter_.load(
        loc, i8PtrPtrType, gen.emitter_.bitcast(loc, i8PtrPtrType, thisValue),
        static_cast<int>(wordSize));
    auto slotAddress = gen.emitter_.pointerAdd(
        loc, i8PtrType, gen.emitter_.bitcast(loc, i8PtrType, vtable),
        pointerField);
    auto callee = gen.emitter_.load(
        loc, i8PtrType, gen.emitter_.bitcast(loc, i8PtrPtrType, slotAddress),
        static_cast<int>(wordSize));
    gen.branch(loc, callBlock, std::vector<ir::ValueRef>{callee});
  }

  gen.emitter_.setInsertionBlock(directBlock);
  {
    auto callee = gen.emitter_.intToPointer(loc, i8PtrType, pointerField);
    gen.branch(loc, callBlock, std::vector<ir::ValueRef>{callee});
  }

  gen.emitter_.setInsertionBlock(callBlock);

  std::vector<ExpressionResult> callArguments;
  for (auto node : ListView{ast->expressionList}) {
    callArguments.push_back(gen.expression(node));
  }

  auto objectArgument = ExpressionResult{.value = thisValue,
                                         .category = ValueCategory::kLValue,
                                         .type = pointerType->classType()};

  return gen.emitCall(ast->lparenLoc, functionType, nullptr, false,
                      objectArgument, std::move(callArguments),
                      gen.takeIndirectResultObject(ast, functionType),
                      calleeArgument);
}

auto Codegen::ExpressionVisitor::emitBlockCall(
    CallExpressionAST* ast, const BlockPointerType* blockType)
    -> ExpressionResult {
  auto functionType = type_cast<FunctionType>(
      gen.traits.remove_noexcept(blockType->functionType()));
  auto loc = ast->firstSourceLocation();

  auto literal = gen.expression(ast->baseExpression);
  if (!literal.value) return {};

  std::vector<ExpressionResult> callArguments;
  for (auto node : ListView{ast->expressionList}) {
    callArguments.push_back(gen.expression(node));
  }

  auto i8PtrType = gen.emitter_.pointerType(gen.emitter_.integerType(8));
  auto invokeAddress =
      gen.memberAddress(loc, literal.value, i8PtrType,
                        std::to_underlying(BlockLiteralField::kInvoke));
  auto invoke = gen.emitter_.load(loc, i8PtrType, invokeAddress,
                                  static_cast<int>(gen.pointerSize()));

  return gen.emitCall(ast->lparenLoc, functionType, nullptr, false,
                      ExpressionResult{.value = literal.value},
                      std::move(callArguments),
                      gen.takeIndirectResultObject(ast, functionType), invoke);
}

auto Codegen::ExpressionVisitor::emitMemberFunctionPointerFormation(
    UnaryExpressionAST* ast, const MemberFunctionPointerType* pointerType)
    -> std::optional<ExpressionResult> {
  auto id = memberPointerDesignator(ast);
  if (!id) return std::nullopt;

  auto function = symbol_cast<FunctionSymbol>(id->symbol);
  if (!function) return std::nullopt;

  auto pointerClass = type_cast<ClassType>(pointerType->classType());
  auto declaringClass = symbol_cast<ClassSymbol>(function->parent());
  if (!pointerClass || !declaringClass) return std::nullopt;

  auto adjustment = classSubobjectOffset(pointerClass, declaringClass->type());
  if (!adjustment) return std::nullopt;

  return ExpressionResult{gen.emitMemberFunctionPointerValue(
      ast->firstSourceLocation(), pointerType, function, *adjustment)};
}

auto Codegen::ExpressionVisitor::memberPointerDesignator(
    UnaryExpressionAST* ast) -> IdExpressionAST* {
  return ast_cast<IdExpressionAST>(loweredSplice(ast->expression));
}

auto Codegen::ExpressionVisitor::emitMemberPointerFormation(
    UnaryExpressionAST* ast) -> std::optional<ExpressionResult> {
  if (auto functionPointerType =
          type_cast<MemberFunctionPointerType>(ast->type))
    return emitMemberFunctionPointerFormation(ast, functionPointerType);

  auto dataPointerType = type_cast<MemberObjectPointerType>(ast->type);
  if (!dataPointerType) return std::nullopt;

  auto id = memberPointerDesignator(ast);
  if (!id) return std::nullopt;

  auto field = symbol_cast<FieldSymbol>(id->symbol);
  if (!field) return std::nullopt;

  auto offset = field->offsetInClass();
  if (!offset) return std::nullopt;

  auto loc = ast->firstSourceLocation();
  auto resultType = gen.convertType(ast->type);

  return ExpressionResult{gen.emitter_.constantInt(
      loc, resultType, static_cast<std::int64_t>(*offset))};
}

auto Codegen::ExpressionVisitor::codegenBuiltinFloatComparison(
    CallExpressionAST* ast) -> ExpressionResult {
  std::vector<ExpressionAST*> arguments;
  for (auto argument : ListView{ast->expressionList})
    arguments.push_back(argument);
  if (arguments.size() != 2) return {};

  auto left = gen.expression(arguments[0]);
  auto right = gen.expression(arguments[1]);
  if (!left.value || !right.value) return {};

  auto predicate = ir::FloatPredicate::Unordered;
  switch (resolveBuiltinFunctionKind(
      ast_cast<IdExpressionAST>(ast->baseExpression))) {
    case BuiltinFunctionKind::T___BUILTIN_ISGREATER:
      predicate = ir::FloatPredicate::OrderedGreater;
      break;
    case BuiltinFunctionKind::T___BUILTIN_ISGREATEREQUAL:
      predicate = ir::FloatPredicate::OrderedGreaterEqual;
      break;
    case BuiltinFunctionKind::T___BUILTIN_ISLESS:
      predicate = ir::FloatPredicate::OrderedLess;
      break;
    case BuiltinFunctionKind::T___BUILTIN_ISLESSEQUAL:
      predicate = ir::FloatPredicate::OrderedLessEqual;
      break;
    case BuiltinFunctionKind::T___BUILTIN_ISLESSGREATER:
      predicate = ir::FloatPredicate::OrderedNotEqual;
      break;
    case BuiltinFunctionKind::T___BUILTIN_ISUNORDERED:
      predicate = ir::FloatPredicate::Unordered;
      break;
    default:
      return {};
  }

  auto loc = ast->firstSourceLocation();
  auto compare =
      gen.emitter_.compareFloat(loc, predicate, left.value, right.value);
  return {gen.emitter_.zeroExtend(loc, compare, gen.convertType(ast->type))};
}

auto Codegen::ExpressionVisitor::emitOverflowingOperation(
    SourceLocation loc, ArithmeticOverflowOperation operation,
    ir::ValueRef left, const Type* leftType, ir::ValueRef right,
    const Type* rightType, const Type* outputType)
    -> std::optional<OverflowingResult> {
  auto resultType =
      gen.emitter_.asType(ir::TypeKind::Integer, gen.convertType(outputType));
  auto leftIntegerType =
      gen.emitter_.asType(ir::TypeKind::Integer, gen.emitter_.typeOf(left));
  auto rightIntegerType =
      gen.emitter_.asType(ir::TypeKind::Integer, gen.emitter_.typeOf(right));
  if (!resultType || !leftIntegerType || !rightIntegerType) return std::nullopt;

  auto width = std::max(gen.emitter_.scalarWidth(leftIntegerType) +
                            gen.emitter_.scalarWidth(rightIntegerType),
                        gen.emitter_.scalarWidth(resultType)) +
               1;
  auto wideType = gen.emitter_.integerType(width);
  auto extend = [&](ir::ValueRef value, const Type* type) -> ir::ValueRef {
    if (gen.unit_->typeTraits().is_signed(type))
      return gen.emitter_.signExtend(loc, value, wideType);
    return gen.emitter_.zeroExtend(loc, value, wideType);
  };
  auto lhs = extend(left, leftType);
  auto rhs = extend(right, rightType);

  ir::ValueRef product;
  switch (operation) {
    case ArithmeticOverflowOperation::kAdd:
      product = gen.emitter_.binaryOp(loc, ir::BinaryOp::AddInt, lhs, rhs);
      break;
    case ArithmeticOverflowOperation::kSub:
      product = gen.emitter_.binaryOp(loc, ir::BinaryOp::SubInt, lhs, rhs);
      break;
    case ArithmeticOverflowOperation::kMul:
      product = gen.emitter_.binaryOp(loc, ir::BinaryOp::MulInt, lhs, rhs);
      break;
  }

  auto result = gen.emitter_.truncate(loc, product, resultType);
  auto restored = extend(result, outputType);
  auto overflow = gen.emitter_.compareInt(loc, ir::IntPredicate::NotEqual,
                                          product, restored);
  return OverflowingResult{result, overflow};
}

auto Codegen::ExpressionVisitor::codegenBuiltinArithmeticOverflow(
    CallExpressionAST* ast) -> ExpressionResult {
  auto operation = arithmeticOverflowOperation(resolveBuiltinFunctionKind(
      ast_cast<IdExpressionAST>(ast->baseExpression)));
  if (!operation) return {};

  std::vector<ExpressionAST*> arguments;
  for (auto argument : ListView{ast->expressionList})
    arguments.push_back(argument);
  if (arguments.size() != 3) return {};
  auto left = gen.expression(arguments[0]);
  auto right = gen.expression(arguments[1]);
  auto output = gen.expression(arguments[2]);
  if (!left.value || !right.value || !output.value) return {};
  auto pointer = type_cast<PointerType>(arguments[2]->type);
  if (!pointer) return {};
  auto outputType = pointer->elementType();

  auto computed = emitOverflowingOperation(
      ast->firstSourceLocation(), *operation, left.value, arguments[0]->type,
      right.value, arguments[1]->type, outputType);
  if (!computed) return {};

  gen.emitter_.store(ast->firstSourceLocation(), computed->result, output.value,
                     gen.getAlignment(outputType));
  return {computed->overflow};
}

auto Codegen::ExpressionVisitor::codegenBuiltinCarryArithmetic(
    CallExpressionAST* ast) -> ExpressionResult {
  auto operation = carryArithmeticOperation(resolveBuiltinFunctionKind(
      ast_cast<IdExpressionAST>(ast->baseExpression)));
  if (!operation) return {};

  std::vector<ExpressionAST*> arguments;
  for (auto argument : ListView{ast->expressionList})
    arguments.push_back(argument);
  if (arguments.size() != 4) return {};
  auto left = gen.expression(arguments[0]);
  auto right = gen.expression(arguments[1]);
  auto carryIn = gen.expression(arguments[2]);
  auto carryOut = gen.expression(arguments[3]);
  if (!left.value || !right.value || !carryIn.value || !carryOut.value)
    return {};
  auto pointer = type_cast<PointerType>(arguments[3]->type);
  if (!pointer) return {};
  auto type = pointer->elementType();
  auto loc = ast->firstSourceLocation();

  auto first =
      emitOverflowingOperation(loc, *operation, left.value, arguments[0]->type,
                               right.value, arguments[1]->type, type);
  if (!first) return {};
  auto second =
      emitOverflowingOperation(loc, *operation, first->result, type,
                               carryIn.value, arguments[2]->type, type);
  if (!second) return {};

  auto carry = gen.emitter_.binaryOp(loc, ir::BinaryOp::OrInt, first->overflow,
                                     second->overflow);
  auto widened = gen.emitter_.zeroExtend(loc, carry, gen.convertType(type));
  gen.emitter_.store(loc, widened, carryOut.value, gen.getAlignment(type));
  return {second->result};
}

auto Codegen::ExpressionVisitor::codegenBuiltinAddressof(CallExpressionAST* ast)
    -> ExpressionResult {
  auto args = ListView{ast->expressionList};
  auto it = args.begin();
  if (it == args.end()) return {};

  return gen.expression(*it);
}

auto Codegen::ExpressionVisitor::codegenBuiltinAssumeDereferenceable(
    CallExpressionAST* ast) -> ExpressionResult {
  for (auto argument : ListView{ast->expressionList})
    (void)gen.expression(argument, ExpressionFormat::kSideEffect);
  return {};
}

auto Codegen::ExpressionVisitor::codegenBuiltinSaturatingArithmetic(
    CallExpressionAST* ast) -> ExpressionResult {
  auto operation = saturatingArithmeticOperation(resolveBuiltinFunctionKind(
      ast_cast<IdExpressionAST>(ast->baseExpression)));
  auto arguments = ast->expressionList;
  if (!operation || !arguments || !arguments->next) return {};
  auto loc = ast->firstSourceLocation();
  auto left = gen.expression(arguments->value);
  auto right = gen.expression(arguments->next->value);
  if (!left.value || !right.value) return {};
  auto computed =
      emitOverflowingOperation(loc, *operation, left.value, ast->type,
                               right.value, ast->type, ast->type);
  if (!computed) return {};

  auto type = gen.convertType(ast->type);
  auto allOnes = gen.emitter_.constantInt(loc, type, -1);
  auto zero = gen.emitter_.constantInt(loc, type, 0);
  ir::ValueRef bound;
  if (gen.traits.is_signed(ast->type)) {
    auto maximum =
        gen.emitter_.binaryOp(loc, ir::BinaryOp::LogicalShiftRight, allOnes,
                              gen.emitter_.constantInt(loc, type, 1));
    auto minimum =
        gen.emitter_.binaryOp(loc, ir::BinaryOp::XorInt, maximum, allOnes);
    auto negative = gen.emitter_.compareInt(loc, ir::IntPredicate::SignedLess,
                                            left.value, zero);
    bound = gen.emitter_.select(loc, negative, minimum, maximum);
  } else {
    bound = *operation == ArithmeticOverflowOperation::kAdd ? allOnes : zero;
  }
  return {
      gen.emitter_.select(loc, computed->overflow, bound, computed->result)};
}

auto Codegen::ExpressionVisitor::codegenBuiltinAssume(CallExpressionAST* ast)
    -> ExpressionResult {
  auto args = ListView{ast->expressionList};
  auto it = args.begin();
  if (it == args.end()) return {};
  if (expression_has_side_effects(*it)) return {};

  auto condition = gen.expression(*it);
  if (!condition.value) return {};

  gen.emitter_.builtinCall(ast->firstSourceLocation(),
                           std::span<const ir::TypeRef>{}, "__builtin_assume",
                           std::vector<ir::ValueRef>{condition.value});
  return {};
}

auto Codegen::ExpressionVisitor::codegenBuiltinAssumeAligned(
    CallExpressionAST* ast) -> ExpressionResult {
  auto loc = ast->firstSourceLocation();
  auto args = ListView{ast->expressionList};
  auto it = args.begin();
  if (it == args.end()) return {};

  auto pointer = gen.expression(*it);
  if (!pointer.value) return {};

  ++it;
  if (it == args.end()) return pointer;

  auto alignment = gen.expression(*it);
  if (!alignment.value) return pointer;

  std::vector<ir::ValueRef> inputs{pointer.value, alignment.value};

  ++it;
  if (it != args.end()) {
    auto misalignment = gen.expression(*it);
    if (!misalignment.value) return pointer;
    inputs.push_back(misalignment.value);
  }

  auto assumeOp = gen.emitter_.builtinCall(
      loc, std::vector<ir::TypeRef>{gen.convertType(ast->type)},
      "__builtin_assume_aligned", inputs);

  return {assumeOp};
}

auto Codegen::ExpressionVisitor::codegenBuiltinBitCount(CallExpressionAST* ast)
    -> ExpressionResult {
  auto idExpr = ast_cast<IdExpressionAST>(ast->baseExpression);
  auto operation = bitCountOperation(resolveBuiltinFunctionKind(idExpr));
  if (!operation) return {};

  auto loc = ast->firstSourceLocation();
  auto args = ListView{ast->expressionList};
  auto it = args.begin();
  if (it == args.end()) return {};
  auto operand = gen.expression(*it);
  if (!operand.value) return {};

  auto operandType = gen.emitter_.typeOf(operand.value);
  auto i1Type = gen.emitter_.integerType(1);
  auto i32Type = gen.emitter_.integerType(32);

  const auto constant = [&](ir::TypeRef type,
                            std::int64_t value) -> ir::ValueRef {
    return gen.emitter_.constantInt(loc, type, value);
  };

  const auto intrinsic = [&](std::string_view name,
                             std::vector<ir::ValueRef> inputs) -> ir::ValueRef {
    return gen.emitter_.builtinCall(loc, std::vector<ir::TypeRef>{operandType},
                                    name, inputs);
  };

  const auto toResultWidth = [&](ir::ValueRef value) -> ir::ValueRef {
    auto width = gen.emitter_.scalarWidth(gen.emitter_.typeOf(value));
    if (width > 32) return gen.emitter_.truncate(loc, value, i32Type);
    if (width < 32) return gen.emitter_.zeroExtend(loc, value, i32Type);
    return value;
  };

  const auto countLeadingZeros = [&](ir::ValueRef value) {
    return toResultWidth(
        intrinsic("__builtin_clz",
                  std::vector<ir::ValueRef>{value, constant(i1Type, 0)}));
  };

  const auto countTrailingZeros = [&](ir::ValueRef value) {
    return toResultWidth(
        intrinsic("__builtin_ctz",
                  std::vector<ir::ValueRef>{value, constant(i1Type, 0)}));
  };

  const auto populationCount = [&](ir::ValueRef value) {
    return toResultWidth(
        intrinsic("__builtin_popcount", std::vector<ir::ValueRef>{value}));
  };

  ir::ValueRef fallback{};
  if (++it != args.end()) fallback = gen.expression(*it).value;

  const auto withFallback = [&](ir::ValueRef value) -> ir::ValueRef {
    if (!fallback) return value;
    auto isZero = gen.emitter_.compareInt(
        loc, ir::IntPredicate::Equal, operand.value, constant(operandType, 0));
    return gen.emitter_.select(loc, isZero, fallback, value);
  };

  switch (*operation) {
    case BitCountOperation::kCountLeadingZeros:
      return {withFallback(countLeadingZeros(operand.value))};

    case BitCountOperation::kCountTrailingZeros:
      return {withFallback(countTrailingZeros(operand.value))};

    case BitCountOperation::kPopulationCount:
      return {populationCount(operand.value)};

    case BitCountOperation::kParity:
      return {gen.emitter_.binaryOp(loc, ir::BinaryOp::AndInt,
                                    populationCount(operand.value),
                                    constant(i32Type, 1))};

    case BitCountOperation::kFindFirstSet: {
      auto index = gen.emitter_.binaryOp(loc, ir::BinaryOp::AddInt,
                                         countTrailingZeros(operand.value),
                                         constant(i32Type, 1));
      auto isZero =
          gen.emitter_.compareInt(loc, ir::IntPredicate::Equal, operand.value,
                                  constant(operandType, 0));
      return {gen.emitter_.select(loc, isZero, constant(i32Type, 0), index)};
    }

    case BitCountOperation::kCountLeadingRedundantSignBits: {
      auto complement = gen.emitter_.binaryOp(
          loc, ir::BinaryOp::XorInt, operand.value, constant(operandType, -1));
      auto isNegative =
          gen.emitter_.compareInt(loc, ir::IntPredicate::SignedLess,
                                  operand.value, constant(operandType, 0));
      auto magnitude =
          gen.emitter_.select(loc, isNegative, complement, operand.value);
      return {gen.emitter_.binaryOp(loc, ir::BinaryOp::SubInt,
                                    countLeadingZeros(magnitude),
                                    constant(i32Type, 1))};
    }
  }

  return {};
}
}  // namespace cxx

#include "builtins_codegen-priv.h"
