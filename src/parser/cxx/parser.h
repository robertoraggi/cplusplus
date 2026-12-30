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

#include <cxx/access_control.h>
#include <cxx/binder.h>
#include <cxx/control.h>
#include <cxx/parser_fwd.h>
#include <cxx/scope.h>
#include <cxx/source_location.h>
#include <cxx/symbols_fwd.h>
#include <cxx/translation_unit.h>
#include <cxx/type_traits.h>

#include <algorithm>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <unordered_map>

namespace cxx {
class Decl;
class DeclSpecs;
struct PlaceholderReplacement;

class Parser final {
 public:
  Parser(const Parser&) = delete;
  auto operator=(const Parser&) -> Parser& = delete;

  explicit Parser(TranslationUnit* unit);
  ~Parser();

  [[nodiscard]] auto translationUnit() const -> TranslationUnit* {
    return unit_;
  }

  [[nodiscard]] auto control() const -> Control* { return control_; }

  void beginParsing(UnitAST*& ast);

  void resumeParsing(UnitAST*& ast);

  [[nodiscard]] auto continueParsing() -> ParsingState;

  void endParsing();

  [[nodiscard]] auto config() const -> const ParserConfiguration&;

 private:
  struct TemplateHeadContext;
  struct ClassSpecifierContext;
  struct CompleteClassContext;
  struct ExprContext;
  struct BacktrackPoint;
  struct LookaheadParser;
  struct DeclarationRollback;
  struct LoopParser;
  struct SizeAndSignSpecifiers;
  struct TopLevelDeclarationSequence;
  struct UncheckedInitializerContext;
  struct CombinedScopeGuard;
  struct RestoredScopeChain;
  struct DefaultArgumentPoint;
  struct ExplicitTemplateHeadGuard;
  struct EnclosingTemplateHeadGuard;
  struct UnevaluatedOperandGuard;
  struct ParameterClauseGuard;
  struct EnclosingStatementGuard;
  struct CheckContext;

  enum class TypeNameContext { kGeneral, kTypeOnly };

  struct MemberAccess {
    bool isMember;
    bool isDependent;
    ScopeSymbol* lookupScope;

    constexpr MemberAccess(bool isMember = false, bool isDependent = false,
                           ScopeSymbol* lookupScope = nullptr)
        : isMember(isMember),
          isDependent(isDependent),
          lookupScope(lookupScope) {}
  };

  struct ScopeRAII {
    ScopeRAII(const ScopeRAII&) = delete;
    auto operator=(const ScopeRAII&) -> ScopeRAII& = delete;

    Parser* p;
    Scope* savedScope;

    explicit ScopeRAII(Parser* p) : p(p), savedScope(p->lexicalScope_) {}

    ScopeRAII(Parser* p, ScopeSymbol* symbol)
        : p(p), savedScope(p->lexicalScope_) {
      p->pushScope(symbol);
    }

    ~ScopeRAII() { p->lexicalScope_ = savedScope; }
  };

  enum class BindingContext {
    kNamespace,
    kLinkage,
    kClass,
    kTemplate,
    kBlock,
    kInitStatement,
    kCondition,
  };

  [[nodiscard]] static auto allowsAttributeDeclaration(BindingContext ctx)
      -> bool;

  enum class NestedNameSpecifierContext {
    kNonDeclarative,
    kDeclarative,
  };

  enum class Prec {
    kLogicalOr,
    kLogicalAnd,
    kInclusiveOr,
    kExclusiveOr,
    kAnd,
    kEquality,
    kRelational,
    kCompare,
    kShift,
    kAdditive,
    kMultiplicative,
    kPm,
  };

  static auto prec(TokenKind tk) -> Prec;

  [[nodiscard]] auto shouldStopParsing() const -> bool {
    if (didAcceptCompletionToken_) return true;
    if (config().stopParsingPredicate) return config().stopParsingPredicate();
    return false;
  }

  [[nodiscard]] auto context_allows_function_definition(
      BindingContext ctx) const -> bool {
    if (ctx == BindingContext::kBlock) return false;
    if (ctx == BindingContext::kInitStatement) return false;
    return true;
  }

  [[nodiscard]] auto context_allows_structured_bindings(
      BindingContext ctx) const -> bool {
    if (ctx == BindingContext::kNamespace) return true;
    if (ctx == BindingContext::kBlock) return true;
    if (ctx == BindingContext::kInitStatement) return true;
    if (ctx == BindingContext::kCondition) return true;
    return false;
  }

  struct FailedParse {
    std::vector<Diagnostic> messages;
    std::uint32_t start = 0;
    std::uint32_t reach = 0;
    const Identifier* unresolvedTypeName = nullptr;
    SourceLocation unresolvedTypeNameLoc;
    Scope* unresolvedTypeNameScope = nullptr;
  };

  void parse_warn(std::string message);
  void parse_warn(SourceLocation loc, std::string message);
  void check_coroutine_suitability(SourceLocation location);
  void checkConstantSpecifierConflict(const DeclSpecs& specs,
                                      SourceLocation location);
  void parse_error(std::string message);
  void parse_error(SourceLocation loc, std::string message);
  [[nodiscard]] auto is_ambiguous_with_expression_statement() const -> bool;
  void record_failed_parse(SourceLocation start,
                           std::vector<Diagnostic> messages);
  void report_failed_parse(std::string message);
  void report_unresolved_type_name(const FailedParse& failedParse);
  void replayDiagnostics(const std::vector<Diagnostic>& diagnostics);
  void type_error(SourceLocation loc, std::string message);

  void warning(std::string message);
  void warning(SourceLocation loc, std::string message);
  void error(std::string message);
  void error(SourceLocation loc, std::string message);

  [[nodiscard]] auto parse_completion(SourceLocation& loc) -> bool;

  struct CompletionTokenPosition {
    int argumentIndex = 0;
    bool isDesignator = false;
  };

  [[nodiscard]] auto isCompletionRequested() const -> bool;

  [[nodiscard]] auto findCompletionToken(int startOffset,
                                         TokenKind closingDelimiter)
      -> std::optional<CompletionTokenPosition>;

  void checkSignatureHelp(ExpressionAST* callee);
  void checkSignatureHelp(std::vector<FunctionSymbol*> candidates,
                          int activeParameter);
  void checkTemplateSignatureHelp(Symbol* templateSymbol);
  void checkAttributeSignatureHelp(AttributeSyntax syntax,
                                   AttributeTokenAST* attributeToken,
                                   const Identifier* usingNamespace);
  [[nodiscard]] auto checkAttributeCompletion(
      AttributeCompletionContext context) -> bool;
  void checkInitializerCompletion(const Type* targetType);
  void checkParenInitializerCompletion(const Type* targetType);
  void checkBracedInitializerCompletion(const Type* targetType);
  [[nodiscard]] auto constructorCandidatesOf(const Type* type)
      -> std::vector<FunctionSymbol*>;
  void checkScopeCompletion(NestedNameSpecifierAST* nestedNameSpecifier);
  [[nodiscard]] auto checkUnqualifiedCompletion(CompletionPosition position)
      -> bool;
  void checkMemInitializerCompletion(
      NestedNameSpecifierAST* nestedNameSpecifier,
      UnqualifiedIdAST* unqualifiedId);
  [[nodiscard]] auto completionTargetType(SpecifierAST* typeSpecifier)
      -> const Type*;
  [[nodiscard]] auto memInitializerTargetType(
      NestedNameSpecifierAST* nestedNameSpecifier,
      UnqualifiedIdAST* unqualifiedId) -> const Type*;

  [[nodiscard]] auto parse_id(const Identifier* id, SourceLocation& loc)
      -> bool;
  [[nodiscard]] auto parse_nospace() -> bool;
  [[nodiscard]] auto parse_greater_greater() -> bool;
  [[nodiscard]] auto parse_header_name(SourceLocation& loc) -> bool;
  [[nodiscard]] auto parse_export_keyword(SourceLocation& loc) -> bool;
  [[nodiscard]] auto parse_import_keyword(SourceLocation& loc) -> bool;
  [[nodiscard]] auto parse_module_keyword(SourceLocation& loc) -> bool;
  [[nodiscard]] auto parse_final(SourceLocation& loc) -> bool;
  [[nodiscard]] auto parse_override(SourceLocation& loc) -> bool;
  [[nodiscard]] auto parse_name_id(NameIdAST*& yyast) -> bool;
  [[nodiscard]] auto parse_literal(ExpressionAST*& yyast) -> bool;
  [[nodiscard]] auto parse_module_head() -> bool;
  [[nodiscard]] auto parse_module_unit(UnitAST*& yyast) -> bool;
  void parse_declaration_seq(List<DeclarationAST*>*& yyast);
  void parse_skip_declaration(bool& skipping);
  void parse_skip_member_declaration(bool& skipping);
  [[nodiscard]] auto parse_primary_expression(ExpressionAST*& yyast,
                                              const ExprContext& ctx) -> bool;

  [[nodiscard]] auto parse_splicer(SplicerAST*& yyast) -> bool;

  [[nodiscard]] auto parse_splicer_expression(ExpressionAST*& yyast,
                                              const ExprContext& ctx) -> bool;

  [[nodiscard]] auto parse_reflect_expression(ExpressionAST*& yyast,
                                              const ExprContext& ctx) -> bool;
  [[nodiscard]] auto parse_reflect_operand(ExpressionAST*& yyast,
                                           SourceLocation caretCaretLoc)
      -> bool;

  enum class IdExpressionContext {
    kExpression,
    kTemplateParameter,
    kRequiresClause,
  };

  [[nodiscard]] auto parse_id_expression(IdExpressionAST*& yyast,
                                         IdExpressionContext ctx) -> bool;
  [[nodiscard]] auto memberAccess(ExpressionAST* objectExpression,
                                  TokenKind accessOp) -> MemberAccess;
  [[nodiscard]] auto parse_unqualified_id(
      UnqualifiedIdAST*& yyast, NestedNameSpecifierAST* nestedNameSpecifier,
      bool isTemplateIntroduced, bool inRequiresClause,
      MemberAccess memberAccess = {}) -> bool;
  [[nodiscard]] auto lookat_nested_name_specifier_start() -> bool;
  [[nodiscard]] auto lookat_placeholder_type_specifier_start() -> bool;
  void parse_optional_nested_name_specifier(NestedNameSpecifierAST*& yyast,
                                            NestedNameSpecifierContext ctx,
                                            MemberAccess memberAccess = {});
  [[nodiscard]] auto parse_nested_name_specifier(NestedNameSpecifierAST*& yyast,
                                                 NestedNameSpecifierContext ctx,
                                                 MemberAccess memberAccess = {})
      -> bool;
  [[nodiscard]] auto parse_decltype_nested_name_specifier(
      NestedNameSpecifierAST*& yyast, NestedNameSpecifierContext ctx) -> bool;
  [[nodiscard]] auto parse_type_nested_name_specifier(
      NestedNameSpecifierAST*& yyast, NestedNameSpecifierContext ctx,
      MemberAccess memberAccess) -> bool;
  [[nodiscard]] auto parse_template_nested_name_specifier(
      NestedNameSpecifierAST*& yyast, NestedNameSpecifierContext ctx, int depth,
      MemberAccess memberAccess) -> bool;
  [[nodiscard]] auto parse_lambda_expression(ExpressionAST*& yyast) -> bool;
  [[nodiscard]] auto parse_block_literal_expression(ExpressionAST*& yyast)
      -> bool;
  void parse_block_declarator(BlockLiteralExpressionAST* ast, DeclSpecs& specs);
  void parse_lambda_body(LambdaExpressionAST* ast,
                         CompoundStatementAST*& yyast);
  [[nodiscard]] auto parse_lambda_specifier_seq(
      List<LambdaSpecifierAST*>*& yyast) -> bool;
  [[nodiscard]] auto parse_lambda_capture(SourceLocation& captureDefaultLoc,
                                          List<LambdaCaptureAST*>*& yyast)
      -> bool;
  [[nodiscard]] auto parse_capture_default(SourceLocation& opLoc) -> bool;
  [[nodiscard]] auto parse_capture_list(List<LambdaCaptureAST*>*& yyast)
      -> bool;
  [[nodiscard]] auto parse_capture(LambdaCaptureAST*& yyast) -> bool;
  [[nodiscard]] auto parse_simple_capture(LambdaCaptureAST*& yyast) -> bool;
  [[nodiscard]] auto parse_init_capture(LambdaCaptureAST*& yyast) -> bool;
  [[nodiscard]] auto parse_this_expression(ExpressionAST*& yyast) -> bool;
  [[nodiscard]] auto lookat_pack_index_type() -> bool;
  [[nodiscard]] auto lookat_postfix_operator() -> bool;
  [[nodiscard]] auto lookup_type_parameter_pack() -> Symbol*;
  [[nodiscard]] auto parse_pack_index_type_specifier(SpecifierAST*& yyast,
                                                     DeclSpecs& specs) -> bool;
  [[nodiscard]] auto parse_pack_index_nested_name_specifier(
      NestedNameSpecifierAST*& yyast) -> bool;
  [[nodiscard]] auto parse_pack_index_expression(ExpressionAST*& yyast,
                                                 const ExprContext& ctx)
      -> bool;
  [[nodiscard]] auto parse_generic_selection_expression(ExpressionAST*& yyast,
                                                        const ExprContext& ctx)
      -> bool;
  void parse_generic_association(GenericAssociationAST*& yyast);
  [[nodiscard]] auto parse_nested_expession(ExpressionAST*& yyast,
                                            const ExprContext& ctx) -> bool;
  [[nodiscard]] auto parse_fold_expression(ExpressionAST*& yyast,
                                           const ExprContext& ctx) -> bool;
  [[nodiscard]] auto parse_left_fold_expression(ExpressionAST*& yyast,
                                                const ExprContext& ctx) -> bool;
  [[nodiscard]] auto parse_fold_operator(SourceLocation& loc, TokenKind& op)
      -> bool;
  [[nodiscard]] auto parse_fold_operator_and_ellipsis(
      SourceLocation& opLoc, TokenKind& op, SourceLocation& ellipsisLoc)
      -> bool;
  [[nodiscard]] auto parse_requires_expression(ExpressionAST*& yyast) -> bool;
  [[nodiscard]] auto parse_requirement_parameter_list(
      SourceLocation& lparenLoc,
      ParameterDeclarationClauseAST*& parameterDeclarationClause,
      SourceLocation& rparenLoc) -> bool;
  void parse_requirement_seq(List<RequirementAST*>*& yyast);
  void parse_requirement(RequirementAST*& yyast);
  void parse_simple_requirement(RequirementAST*& yyast);
  [[nodiscard]] auto parse_type_requirement(RequirementAST*& yyast) -> bool;
  [[nodiscard]] auto parse_compound_requirement(RequirementAST*& yyast) -> bool;
  [[nodiscard]] auto parse_return_type_requirement(
      SourceLocation& minusGreaterLoc, TypeConstraintAST*& typeConstraint)
      -> bool;
  [[nodiscard]] auto parse_nested_requirement(RequirementAST*& yyast) -> bool;
  [[nodiscard]] auto parse_postfix_expression(ExpressionAST*& yyast,
                                              const ExprContext& ctx) -> bool;
  [[nodiscard]] auto parse_start_of_postfix_expression(ExpressionAST*& yyast,
                                                       const ExprContext& ctx)
      -> bool;

  void parse_rest_of_postfix_expression(ExpressionAST*& yyast,
                                        const ExprContext& ctx);

  [[nodiscard]] auto parse_member_expression(ExpressionAST*& yyast) -> bool;

  [[nodiscard]] auto parse_subscript_expression(ExpressionAST*& yyast,
                                                const ExprContext& ctx) -> bool;
  [[nodiscard]] auto parse_call_expression(ExpressionAST*& yyast,
                                           const ExprContext& ctx) -> bool;
  [[nodiscard]] auto parse_postincr_expression(ExpressionAST*& yyast,
                                               const ExprContext& ctx) -> bool;
  [[nodiscard]] auto parse_cpp_cast_head(SourceLocation& loc) -> bool;
  [[nodiscard]] auto parse_cpp_cast_expression(ExpressionAST*& yyast,
                                               const ExprContext& ctx) -> bool;
  [[nodiscard]] auto parse_builtin_bit_cast_expression(ExpressionAST*& yyast,
                                                       const ExprContext& ctx)
      -> bool;
  [[nodiscard]] auto parse_builtin_convertvector_expression(
      ExpressionAST*& yyast, const ExprContext& ctx) -> bool;
  [[nodiscard]] auto parse_builtin_offsetof_expression(ExpressionAST*& yyast,
                                                       const ExprContext& ctx)
      -> bool;
  [[nodiscard]] auto parse_cpp_type_cast_expression(ExpressionAST*& yyast,
                                                    const ExprContext& ctx)
      -> bool;
  [[nodiscard]] auto parse_typeid_expression(ExpressionAST*& yyast,
                                             const ExprContext& ctx) -> bool;
  [[nodiscard]] auto parse_typename_expression(ExpressionAST*& yyast,
                                               const ExprContext& ctx) -> bool;

  [[nodiscard]] auto parse_unary_builtin_type_op(
      SourceLocation& loc, UnaryBuiltinTypeKind& builtinKind) -> bool;

  [[nodiscard]] auto parse_type_traits_op(SourceLocation& loc,
                                          BuiltinTypeTraitKind& builtinKind)
      -> bool;
  [[nodiscard]] auto parse_va_arg_expression(ExpressionAST*& yyast,
                                             const ExprContext& ctx) -> bool;

  [[nodiscard]] auto parse_builtin_call_expression(ExpressionAST*& yyast,
                                                   const ExprContext& ctx)
      -> bool;
  [[nodiscard]] auto parse_expression_list(List<ExpressionAST*>*& yyast,
                                           const ExprContext& ctx) -> bool;
  [[nodiscard]] auto parse_unary_expression(ExpressionAST*& yyast,
                                            const ExprContext& ctx) -> bool;
  [[nodiscard]] auto parse_unop_expression(ExpressionAST*& yyast,
                                           const ExprContext& ctx) -> bool;
  [[nodiscard]] auto parse_label_address(ExpressionAST*& yyast,
                                         const ExprContext& ctx) -> bool;
  [[nodiscard]] auto parse_complex_expression(ExpressionAST*& yyast,
                                              const ExprContext& ctx) -> bool;
  [[nodiscard]] auto parse_sizeof_expression(ExpressionAST*& yyast,
                                             const ExprContext& ctx) -> bool;
  [[nodiscard]] auto parse_alignof_expression(ExpressionAST*& yyast,
                                              const ExprContext& ctx) -> bool;
  [[nodiscard]] auto parse_unary_operator(SourceLocation& opLoc) -> bool;
  [[nodiscard]] auto parse_await_expression(ExpressionAST*& yyast,
                                            const ExprContext& ctx) -> bool;
  [[nodiscard]] auto parse_noexcept_expression(ExpressionAST*& yyast,
                                               const ExprContext& ctx) -> bool;
  [[nodiscard]] auto parse_new_expression(ExpressionAST*& yyast,
                                          const ExprContext& ctx) -> bool;
  void parse_optional_new_placement(NewPlacementAST*& yyast,
                                    const ExprContext& ctx);
  void parse_optional_new_initializer(NewInitializerAST*& yyast, Decl& decl,
                                      const ExprContext& ctx,
                                      DeclaratorAST* declarator);
  [[nodiscard]] auto parse_delete_expression(ExpressionAST*& yyast,
                                             const ExprContext& ctx) -> bool;
  [[nodiscard]] auto parse_cast_expression(ExpressionAST*& yyast,
                                           const ExprContext& ctx) -> bool;
  [[nodiscard]] auto parse_cast_expression_helper(ExpressionAST*& yyast,
                                                  const ExprContext& ctx)
      -> bool;
  [[nodiscard]] auto parse_binary_operator(SourceLocation& loc, TokenKind& tk,
                                           const ExprContext& exprContext)
      -> bool;
  [[nodiscard]] auto parse_binary_expression(ExpressionAST*& yyast,
                                             const ExprContext& exprContext)
      -> bool;
  [[nodiscard]] auto parse_lookahead_binary_operator(
      SourceLocation& loc, TokenKind& tk, const ExprContext& exprContext)
      -> bool;
  [[nodiscard]] auto parse_binary_expression_helper(
      ExpressionAST*& yyast, Prec minPrec, const ExprContext& exprContext)
      -> bool;
  [[nodiscard]] auto parse_logical_or_expression(ExpressionAST*& yyast,
                                                 const ExprContext& exprContext)
      -> bool;
  [[nodiscard]] auto parse_conditional_expression(
      ExpressionAST*& yyast, const ExprContext& exprContext) -> bool;
  [[nodiscard]] auto parse_yield_expression(ExpressionAST*& yyast,
                                            const ExprContext& ctx) -> bool;
  [[nodiscard]] auto parse_throw_expression(ExpressionAST*& yyast,
                                            const ExprContext& ctx) -> bool;
  void parse_assignment_expression(ExpressionAST*& yyast,
                                   const ExprContext& exprContext);
  [[nodiscard]] auto parse_maybe_assignment_expression(
      ExpressionAST*& yyast, const ExprContext& exprContext) -> bool;
  void check_pack_index(ExpressionAST* index);
  [[nodiscard]] auto parse_assignment_operator(SourceLocation& loc,
                                               TokenKind& op) -> bool;
  void parse_expression(ExpressionAST*& yyast, const ExprContext& ctx);
  [[nodiscard]] auto parse_maybe_expression(ExpressionAST*& yyast,
                                            const ExprContext& ctx) -> bool;
  void parse_rest_of_expression(ExpressionAST*& yyast, const ExprContext& ctx);
  void parse_rest_of_binary_expression(ExpressionAST*& yyast,
                                       const ExprContext& exprContext);
  void parse_rest_of_conditional_expression(ExpressionAST*& yyast,
                                            const ExprContext& exprContext);
  void parse_rest_of_assignment_expression(ExpressionAST*& yyast,
                                           const ExprContext& exprContext);
  void parse_rest_of_comma_expression(ExpressionAST*& yyast,
                                      const ExprContext& ctx);
  [[nodiscard]] auto parse_constant_expression(ExpressionAST*& yyast,
                                               std::optional<ConstValue>& value)
      -> bool;
  [[nodiscard]] auto parse_constant_expression(ExpressionAST*& yyast) -> bool;
  [[nodiscard]] auto parse_constant_bool_condition(
      ExpressionAST*& yyast, std::optional<ConstValue>& value) -> bool;
  [[nodiscard]] auto parse_template_argument_constant_expression(
      ExpressionAST*& yyast) -> bool;

  void parse_statement(StatementAST*& yyast, bool isSubstatement = false);
  [[nodiscard]] auto parse_maybe_statement(StatementAST*& yyast,
                                           bool isSubstatement = false) -> bool;

  void parse_init_statement(StatementAST*& yyast);
  void parse_condition(ExpressionAST*& yyast, const ExprContext& ctx);

  [[nodiscard]] auto parse_labeled_statement(StatementAST*& yyast) -> bool;
  [[nodiscard]] auto parse_case_statement(StatementAST*& yyast,
                                          bool isSubstatement) -> bool;
  [[nodiscard]] auto parse_default_statement(StatementAST*& yyast,
                                             bool isSubstatement) -> bool;

  [[nodiscard]] auto parse_expression_statement(
      StatementAST*& yyast, List<AttributeSpecifierAST*>* attributes) -> bool;

  [[nodiscard]] auto parse_maybe_compound_statement(
      StatementAST*& yyast, List<AttributeSpecifierAST*>* attributes,
      bool isOutermostBlockScope = false) -> bool;

  [[nodiscard]] auto parse_compound_statement(
      CompoundStatementAST*& yyast, List<AttributeSpecifierAST*>* attributes,
      bool skip, bool reuseEnclosingBlock = false,
      bool isOutermostBlockScope = false,
      TryBlockScope tryBlockScope = TryBlockScope::kNone) -> bool;

  void finish_compound_statement(CompoundStatementAST* yyast);
  void parse_skip_statement(bool& skipping);

  [[nodiscard]] auto parse_if_statement(
      StatementAST*& yyast, List<AttributeSpecifierAST*>* attributes) -> bool;

  [[nodiscard]] auto parse_switch_statement(
      StatementAST*& yyast, List<AttributeSpecifierAST*>* attributes) -> bool;

  [[nodiscard]] auto parse_while_statement(
      StatementAST*& yyast, List<AttributeSpecifierAST*>* attributes) -> bool;

  [[nodiscard]] auto parse_do_statement(
      StatementAST*& yyast, List<AttributeSpecifierAST*>* attributes) -> bool;

  [[nodiscard]] auto parse_for_statement(
      StatementAST*& yyast, List<AttributeSpecifierAST*>* attributes) -> bool;

  [[nodiscard]] auto parse_for_range_declaration(DeclarationAST*& yyast,
                                                 DeclSpecs& specs) -> bool;

  void parse_for_range_initializer(ExpressionAST*& yyast);
  void declare_for_range_variable(DeclarationAST* rangeDeclaration,
                                  const DeclSpecs& specs);

  [[nodiscard]] auto parse_break_statement(
      StatementAST*& yyast, List<AttributeSpecifierAST*>* attributes) -> bool;

  [[nodiscard]] auto parse_continue_statement(
      StatementAST*& yyast, List<AttributeSpecifierAST*>* attributes) -> bool;

  [[nodiscard]] auto parse_return_statement(
      StatementAST*& yyast, List<AttributeSpecifierAST*>* attributes) -> bool;

  [[nodiscard]] auto parse_goto_statement(
      StatementAST*& yyast, List<AttributeSpecifierAST*>* attributes) -> bool;

  [[nodiscard]] auto parse_coroutine_return_statement(
      StatementAST*& yyast, List<AttributeSpecifierAST*>* attributes) -> bool;

  [[nodiscard]] auto parse_declaration_statement(StatementAST*& yyast) -> bool;

  [[nodiscard]] auto parse_maybe_module() -> bool;
  [[nodiscard]] auto parse_template_declaration_body(
      DeclarationAST*& yyast, TemplateDeclarationAST* templateHead) -> bool;
  [[nodiscard]] auto parse_declaration(DeclarationAST*& yyast,
                                       BindingContext ctx) -> bool;
  [[nodiscard]] auto parse_block_declaration(DeclarationAST*& yyast,
                                             BindingContext ctx) -> bool;
  [[nodiscard]] auto parse_alias_declaration(
      DeclarationAST*& yyast, TemplateDeclarationAST* templateHead = nullptr)
      -> bool;
  [[nodiscard]] auto parse_simple_declaration(
      DeclarationAST*& yyast, BindingContext ctx,
      TemplateDeclarationAST* templateHead = nullptr) -> bool;

  [[nodiscard]] auto parse_empty_or_attribute_declaration(
      DeclarationAST*& yyast, List<AttributeSpecifierAST*>* attributes,
      BindingContext ctx) -> auto;

  [[nodiscard]] auto parse_notypespec_function_definition(
      DeclarationAST*& yyast, List<AttributeSpecifierAST*>* atributes,
      BindingContext ctx, TemplateDeclarationAST* templateHead = nullptr)
      -> bool;

  [[nodiscard]] auto parse_notypespec_function_definition(
      DeclarationAST*& yyast, List<SpecifierAST*>* declSpecifierList,
      const DeclSpecs& specs, List<AttributeSpecifierAST*>* attributes) -> bool;

  [[nodiscard]] auto parse_type_or_forward_declaration(
      DeclarationAST*& yyast, List<AttributeSpecifierAST*>* attributes,
      List<SpecifierAST*>* declSpecifierList, const DeclSpecs& specs,
      BindingContext ctx, TemplateDeclarationAST* templateHead = nullptr)
      -> bool;

  [[nodiscard]] auto parse_structured_binding(
      DeclarationAST*& yyast, List<AttributeSpecifierAST*>* attributes,
      List<SpecifierAST*>* declSpecifierList, const DeclSpecs& specs,
      BindingContext ctx) -> bool;

  [[nodiscard]] auto parse_simple_declaration(
      DeclarationAST*& yyast, List<AttributeSpecifierAST*>* attributes,
      List<SpecifierAST*>* declSpecifierList, const DeclSpecs& specs,
      BindingContext ctx, TemplateDeclarationAST* templateHead = nullptr)
      -> bool;

  [[nodiscard]] auto parse_consteval_block_declaration(DeclarationAST*& yyast)
      -> bool;
  [[nodiscard]] auto parse_static_assert_declaration(DeclarationAST*& yyast)
      -> bool;
  auto match_string_literal(SourceLocation& loc) -> bool;
  [[nodiscard]] auto parse_empty_declaration(DeclarationAST*& yyast) -> bool;
  [[nodiscard]] auto parse_attribute_declaration(DeclarationAST*& yyast)
      -> bool;
  [[nodiscard]] auto parse_decl_specifier(
      SpecifierAST*& yyast, DeclSpecs& specs,
      TypeNameContext context = TypeNameContext::kGeneral) -> bool;
  [[nodiscard]] auto parse_decl_specifier_seq(
      List<SpecifierAST*>*& yyast, DeclSpecs& specs,
      TypeNameContext context = TypeNameContext::kGeneral) -> bool;
  [[nodiscard]] auto parse_decl_specifier_seq_no_typespecs(
      List<SpecifierAST*>*& yyast, DeclSpecs& specs) -> bool;
  [[nodiscard]] auto parse_decl_specifier_seq_no_typespecs(
      List<SpecifierAST*>*& yyast) -> bool;
  [[nodiscard]] auto parse_decl_specifiers(List<SpecifierAST*>*& yyast,
                                           DeclSpecs& specs,
                                           TypeNameContext context) -> bool;
  [[nodiscard]] auto parse_storage_class_specifier(SpecifierAST*& yyast,
                                                   DeclSpecs& specs) -> bool;
  [[nodiscard]] auto parse_function_specifier(SpecifierAST*& yyast,
                                              DeclSpecs& specs) -> bool;
  [[nodiscard]] auto parse_explicit_specifier(SpecifierAST*& yyast,
                                              DeclSpecs& specs) -> bool;
  [[nodiscard]] auto parse_type_specifier(
      SpecifierAST*& yyast, DeclSpecs& specs,
      TypeNameContext context = TypeNameContext::kGeneral) -> bool;
  [[nodiscard]] auto parse_type_specifier_seq(
      List<SpecifierAST*>*& yyast, DeclSpecs& specs,
      TypeNameContext context = TypeNameContext::kGeneral) -> bool;
  void parse_optional_type_qualifier_seq(List<SpecifierAST*>*& yyast,
                                         DeclSpecs& specs);
  [[nodiscard]] auto parse_array_type_qualifier(SpecifierAST*& yyast,
                                                DeclSpecs& specs) -> bool;
  [[nodiscard]] auto parse_defining_type_specifier(
      SpecifierAST*& yyast, DeclSpecs& specs,
      TypeNameContext context = TypeNameContext::kGeneral) -> bool;
  [[nodiscard]] auto parse_defining_type_specifier_seq(
      List<SpecifierAST*>*& yyast, DeclSpecs& specs) -> bool;
  [[nodiscard]] auto parse_simple_type_specifier(
      SpecifierAST*& yyast, DeclSpecs& specs,
      TypeNameContext context = TypeNameContext::kGeneral) -> bool;
  [[nodiscard]] auto rejects_plain_type_name(TypeNameContext context,
                                             Symbol** resolvedType = nullptr)
      -> bool;
  [[nodiscard]] auto parse_named_type_specifier(
      SpecifierAST*& yyast, DeclSpecs& specs,
      TypeNameContext context = TypeNameContext::kGeneral) -> bool;
  [[nodiscard]] auto parse_decltype_specifier_type_specifier(
      SpecifierAST*& yyast, DeclSpecs& specs) -> bool;
  [[nodiscard]] auto parse_underlying_type_specifier(SpecifierAST*& yyast,
                                                     DeclSpecs& specs) -> bool;

  [[nodiscard]] auto parse_unary_builtin_type_specifier(SpecifierAST*& yyast,
                                                        DeclSpecs& specs)
      -> bool;

  [[nodiscard]] auto parse_atomic_type_specifier(SpecifierAST*& yyast,
                                                 DeclSpecs& specs) -> bool;
  [[nodiscard]] auto parse_bitint_type_specifier(SpecifierAST*& yyast,
                                                 DeclSpecs& specs) -> bool;
  [[nodiscard]] auto parse_primitive_type_specifier(SpecifierAST*& yyast,
                                                    DeclSpecs& specs) -> bool;
  void check_target_type_availability(SourceLocation loc, TokenKind kind);
  [[nodiscard]] auto parse_size_type_specifier(SpecifierAST*& yyast,
                                               DeclSpecs& specs) -> bool;
  [[nodiscard]] auto parse_sign_type_specifier(SpecifierAST*& yyast,
                                               DeclSpecs& specs) -> bool;
  [[nodiscard]] auto parse_complex_type_specifier(SpecifierAST*& yyast,
                                                  DeclSpecs& specs) -> bool;

  [[nodiscard]] auto parse_type_name(
      UnqualifiedIdAST*& yyast, NestedNameSpecifierAST* nestedNameSpecifier,
      bool isTemplateIntroduced, TypeNameContext context,
      MemberAccess memberAccess = {}) -> bool;
  [[nodiscard]] auto parse_elaborated_type_specifier(SpecifierAST*& yyast,
                                                     DeclSpecs& specs) -> bool;
  [[nodiscard]] auto parse_elaborated_enum_specifier(SpecifierAST*& yyast,
                                                     DeclSpecs& specs) -> bool;
  [[nodiscard]] auto parse_decltype_specifier(DecltypeSpecifierAST*& yyast)
      -> bool;
  [[nodiscard]] auto parse_placeholder_type_specifier(SpecifierAST*& yyast,
                                                      DeclSpecs& specs) -> bool;
  [[nodiscard]] auto parse_init_declarator(
      InitDeclaratorAST*& yyast, const DeclSpecs& specs, BindingContext ctx,
      PlaceholderReplacement& listReplacement,
      TemplateDeclarationAST* templateHead = nullptr) -> bool;
  [[nodiscard]] auto parse_init_declarator(
      InitDeclaratorAST*& yyast, DeclaratorAST* declarator, Decl& decl,
      BindingContext ctx, PlaceholderReplacement& listReplacement,
      TemplateDeclarationAST* templateHead = nullptr) -> bool;
  [[nodiscard]] auto parse_declarator_initializer(
      RequiresClauseAST*& requiresClause, ExpressionAST*& yyast,
      const Type* declaredType = nullptr) -> bool;
  void parse_optional_declarator_or_abstract_declarator(DeclaratorAST*& yyast,
                                                        Decl& decl);

  enum class DeclaratorKind {
    kDeclarator,
    kAbstractDeclarator,
    kNewDeclarator,
    kDeclaratorOrAbstractDeclarator,
  };

  [[nodiscard]] auto parse_declarator(
      DeclaratorAST*& yyastl, Decl& decl,
      DeclaratorKind declaratorKind = DeclaratorKind::kDeclarator) -> bool;

  [[nodiscard]] auto parse_ptr_declarator(DeclaratorAST*& yyast, Decl& decl,
                                          DeclaratorKind declaratorKind)
      -> bool;

  [[nodiscard]] auto parse_declarator_id(CoreDeclaratorAST*& yyast, Decl& decl,
                                         DeclaratorKind declaratorKind) -> bool;

  [[nodiscard]] auto parse_nested_declarator(CoreDeclaratorAST*& yyast,
                                             Decl& decl,
                                             DeclaratorKind declaratorKind)
      -> bool;
  void parse_optional_abstract_declarator(DeclaratorAST*& yyastl, Decl& decl);

  [[nodiscard]] auto parse_ptr_operator_seq(List<PtrOperatorAST*>*& yyast)
      -> bool;
  [[nodiscard]] auto parse_core_declarator(CoreDeclaratorAST*& yyast,
                                           Decl& decl,
                                           DeclaratorKind declaratorKind)
      -> bool;
  [[nodiscard]] auto parse_array_declarator(ArrayDeclaratorChunkAST*& yyast)
      -> bool;
  [[nodiscard]] static auto declaresFunctionChunk(
      DeclaratorKind declaratorKind, CoreDeclaratorAST* coreDeclarator,
      List<DeclaratorChunkAST*>* precedingChunks) -> bool;
  [[nodiscard]] static auto declaresImplicitObjectMemberFunction(
      const Decl& decl, bool declaresFunction,
      ParameterDeclarationClauseAST* clause) -> bool;
  [[nodiscard]] auto parse_function_declarator(
      FunctionDeclaratorChunkAST*& yyast, const Decl& decl,
      DeclaratorKind declaratorKind, bool declaresFunction) -> bool;
  void diagnosePlaceholderParameters(ParameterDeclarationClauseAST* clause);
  void parse_ptr_operator_qualifiers(
      List<AttributeSpecifierAST*>*& attributeList,
      List<SpecifierAST*>*& cvQualifierList);
  [[nodiscard]] auto parse_cv_qualifier_seq(List<SpecifierAST*>*& yyast,
                                            DeclSpecs& declSpecs) -> bool;
  [[nodiscard]] auto parse_trailing_return_type(TrailingReturnTypeAST*& yyast)
      -> bool;
  [[nodiscard]] auto parse_ptr_operator(PtrOperatorAST*& yyast) -> bool;
  [[nodiscard]] auto parse_cv_qualifier(SpecifierAST*& yyast,
                                        DeclSpecs& declSpecs) -> bool;
  [[nodiscard]] auto parse_nullability_qualifier(SpecifierAST*& yyast,
                                                 DeclSpecs& specs) -> bool;
  [[nodiscard]] auto parse_ref_qualifier(SourceLocation& refLoc) -> bool;
  [[nodiscard]] auto parse_type_id(
      TypeIdAST*& yyast, TypeNameContext context = TypeNameContext::kGeneral)
      -> bool;
  [[nodiscard]] auto parse_defining_type_id(TypeIdAST*& yyast) -> bool;
  [[nodiscard]] auto parse_parameter_declaration_clause(
      ParameterDeclarationClauseAST*& yyast,
      TypeNameContext context = TypeNameContext::kGeneral) -> bool;
  [[nodiscard]] auto parse_parameter_declaration_list(
      ParameterDeclarationClauseAST* ast, TypeNameContext context) -> bool;
  [[nodiscard]] auto declaresFunctionParameterPack(
      ParameterDeclarationAST* ast) const -> bool;
  void releaseClauseEllipsis(ParameterDeclarationAST* ast, Decl& decl);
  [[nodiscard]] auto parse_parameter_declaration(
      ParameterDeclarationAST*& yyast, bool templParam,
      TypeNameContext context = TypeNameContext::kGeneral) -> bool;
  [[nodiscard]] auto parse_initializer(ExpressionAST*& yyast,
                                       const ExprContext& ctx) -> bool;
  [[nodiscard]] auto parse_brace_or_equal_initializer(ExpressionAST*& yyast)
      -> bool;
  [[nodiscard]] auto parse_initializer_clause(ExpressionAST*& yyast,
                                              const ExprContext& ctx) -> bool;
  [[nodiscard]] auto parse_braced_init_list(BracedInitListAST*& yyast,
                                            const ExprContext& ctx) -> bool;
  [[nodiscard]] auto parse_initializer_list(List<ExpressionAST*>*& yyast,
                                            const ExprContext& ctx) -> bool;
  [[nodiscard]] auto parse_designated_initializer_clause(
      DesignatedInitializerClauseAST*& yyast) -> bool;
  void parse_pack_expansion(ExpressionAST*& yyast);
  [[nodiscard]] auto lookat_designator() -> bool;
  [[nodiscard]] auto lookat_array_designator() const -> bool;
  [[nodiscard]] auto lookat_first_capture() const -> bool;
  void parse_designator(DesignatorAST*& yyast);
  void parse_dot_designator(DesignatorAST*& yyast);
  void parse_subscript_designator(DesignatorAST*& yyast);
  void parse_expr_or_braced_init_list(ExpressionAST*& yyast,
                                      const ExprContext& ctx);
  void parse_virt_specifier_seq(FunctionDeclaratorChunkAST* functionDeclarator);
  auto lookat_function_body() -> bool;
  [[nodiscard]] auto parse_function_body(FunctionBodyAST*& yyast) -> bool;
  [[nodiscard]] auto parse_enum_specifier(SpecifierAST*& yyast,
                                          DeclSpecs& specs) -> bool;
  [[nodiscard]] auto parse_enum_head_name(
      NestedNameSpecifierAST*& nestedNameSpecifier, NameIdAST*& name) -> bool;
  [[nodiscard]] auto parse_opaque_enum_declaration(
      DeclarationAST*& yyast, TemplateDeclarationAST* templateHead = nullptr)
      -> bool;
  [[nodiscard]] auto parse_opaque_enum_specifier(SpecifierAST*& yyast) -> bool;
  [[nodiscard]] auto parse_opaque_enum_head(OpaqueEnumDeclarationAST* ast,
                                            DeclSpecs& underlyingTypeSpecs)
      -> bool;
  void declareOpaqueEnumeration(OpaqueEnumDeclarationAST* ast,
                                const DeclSpecs& underlyingTypeSpecs);
  [[nodiscard]] auto parse_enum_key(SourceLocation& enumLoc,
                                    SourceLocation& classLoc) -> bool;
  [[nodiscard]] auto parse_enum_base(SourceLocation& colonLoc,
                                     List<SpecifierAST*>*& typeSpecifierList,
                                     DeclSpecs& specs) -> bool;
  [[nodiscard]] auto elaboratedTypeAttributesMessage() const
      -> std::string_view;
  void parse_enumerator_list(List<EnumeratorAST*>*& yyast);
  void parse_enumerator(EnumeratorAST*& yyast, EnumeratorSymbol* previous);
  [[nodiscard]] auto parse_using_enum_declaration(DeclarationAST*& yyast)
      -> bool;
  [[nodiscard]] auto parse_namespace_definition(DeclarationAST*& yyast) -> bool;
  void parse_namespace_body(NamespaceDefinitionAST* yyast);
  [[nodiscard]] auto parse_namespace_alias_definition(DeclarationAST*& yyast)
      -> bool;
  [[nodiscard]] auto parse_qualified_namespace_specifier(
      NestedNameSpecifierAST*& nestedNameSpecifier, NameIdAST*& name) -> bool;
  [[nodiscard]] auto parse_using_directive(DeclarationAST*& yyast) -> bool;
  [[nodiscard]] auto parse_using_declaration(DeclarationAST*& yyast) -> bool;
  [[nodiscard]] auto parse_using_declarator_list(
      List<UsingDeclaratorAST*>*& yyast, bool usingIfExists = false) -> bool;
  [[nodiscard]] auto parse_using_declarator(UsingDeclaratorAST*& yyast,
                                            bool usingIfExists = false) -> bool;
  [[nodiscard]] auto parse_asm_operand(AsmOperandAST*& yyast) -> bool;
  [[nodiscard]] auto parse_asm_declaration(DeclarationAST*& yyast) -> bool;
  [[nodiscard]] auto match_asm_colon(SourceLocation& location,
                                     bool& pendingColon) -> bool;
  [[nodiscard]] auto parse_linkage_specification(DeclarationAST*& yyast)
      -> bool;

  enum class AllowedAttributes {
    kCxxAttribute = 1 << 0,
    kGnuAttribute = 1 << 1,
    kAsmSpecifier = 1 << 2,
    kAlignasSpecifier = 1 << 3,
    kIgnoreAsm = kCxxAttribute | kGnuAttribute | kAlignasSpecifier,
    kAll = kCxxAttribute | kGnuAttribute | kAsmSpecifier | kAlignasSpecifier,
  };

  void rewrite_keyword_as_identifier();

  void parse_optional_attribute_specifier_seq(
      List<AttributeSpecifierAST*>*& yyast,
      AllowedAttributes allowedAttributes = AllowedAttributes::kIgnoreAsm);
  void parse_optional_declaration_attributes(DeclSpecs& specs);

  [[nodiscard]] auto parse_attribute_specifier_seq(
      List<AttributeSpecifierAST*>*& yyast,
      AllowedAttributes allowedAttributes = AllowedAttributes::kIgnoreAsm)
      -> bool;

  [[nodiscard]] auto parse_attribute_specifier(
      AttributeSpecifierAST*& yyast, AllowedAttributes allowedAttributes)
      -> bool;

  auto lookat_cxx_attribute_specifier() -> bool;
  [[nodiscard]] auto attributeSpecifierSeqEnd(int offset = 0) const -> int;
  void rejectStandardAttributes(List<AttributeSpecifierAST*>* attributes,
                                std::string_view message);
  [[nodiscard]] auto balancedTokensEnd(int offset) const -> int;
  [[nodiscard]] auto lookat_deduction_guide_head() const -> bool;
  [[nodiscard]] auto parse_cxx_attribute_specifier(
      AttributeSpecifierAST*& yyast) -> bool;
  [[nodiscard]] auto parse_asm_specifier(AttributeSpecifierAST*& yyast) -> bool;
  [[nodiscard]] auto parse_gcc_attribute(AttributeSpecifierAST*& yyast) -> bool;
  [[nodiscard]] auto parse_skip_balanced() -> bool;
  [[nodiscard]] auto parse_alignment_specifier(AttributeSpecifierAST*& yyast)
      -> bool;
  [[nodiscard]] auto isAlignmentAttributeKeyword(const Token& token) const
      -> bool;
  [[nodiscard]] auto lookat_declaration_alignment_specifier() const -> bool;
  [[nodiscard]] auto parse_declaration_alignment_specifier(DeclSpecs& specs)
      -> bool;
  [[nodiscard]] auto parse_alignment_specifier_clause(
      AttributeSpecifierAST*& yyast) -> bool;
  [[nodiscard]] auto parse_attribute_using_prefix(
      AttributeUsingPrefixAST*& yyast) -> bool;
  [[nodiscard]] auto parse_attribute_list(List<AttributeAST*>*& yyast,
                                          AttributeSyntax syntax,
                                          const Identifier* usingNamespace)
      -> bool;
  [[nodiscard]] auto parse_attribute(AttributeAST*& yyast,
                                     AttributeSyntax syntax,
                                     const Identifier* usingNamespace) -> bool;
  [[nodiscard]] auto parse_attribute_token(AttributeTokenAST*& yyast,
                                           AttributeSyntax syntax,
                                           const Identifier* usingNamespace)
      -> bool;
  [[nodiscard]] auto parse_attribute_scoped_token(AttributeTokenAST*& yyast,
                                                  AttributeSyntax syntax)
      -> bool;
  [[nodiscard]] auto parse_attribute_namespace(
      SourceLocation& attributeNamespaceLoc) -> bool;
  [[nodiscard]] auto parse_attribute_argument_clause(
      AttributeArgumentClauseAST*& yyast) -> bool;
  [[nodiscard]] auto parse_module_declaration(ModuleDeclarationAST*& yyast)
      -> bool;
  void parse_module_name(ModuleNameAST*& yyast);
  [[nodiscard]] auto parse_module_partition(ModulePartitionAST*& yyast) -> bool;
  [[nodiscard]] auto parse_export_declaration(DeclarationAST*& yyast) -> bool;
  [[nodiscard]] auto parse_maybe_import() -> bool;
  [[nodiscard]] auto parse_module_import_declaration(DeclarationAST*& yyast)
      -> bool;
  [[nodiscard]] auto parse_import_name(ImportNameAST*& yyast) -> bool;
  void parse_global_module_fragment(GlobalModuleFragmentAST*& yyast);
  void parse_private_module_fragment(PrivateModuleFragmentAST*& yyast);
  [[nodiscard]] auto parse_class_specifier(ClassSpecifierAST*& yyast,
                                           DeclSpecs& specs) -> bool;
  void parse_class_body(List<DeclarationAST*>*& yyast);
  [[nodiscard]] auto parse_class_virt_specifier(SourceLocation& loc) -> bool;
  [[nodiscard]] auto parse_class_key(SourceLocation& classLoc) -> bool;
  [[nodiscard]] auto parse_member_specification(DeclarationAST*& yyast) -> bool;
  [[nodiscard]] auto parse_member_declaration(DeclarationAST*& yyast) -> bool;
  [[nodiscard]] auto parse_bitfield_declarator(InitDeclaratorAST*& yyast,
                                               const DeclSpecs& declSpecs)
      -> bool;
  [[nodiscard]] auto parse_maybe_template_member() -> bool;
  [[nodiscard]] auto hasNoUniqueAddressAttribute(
      List<AttributeSpecifierAST*>* attributes) const -> bool;
  [[nodiscard]] auto parse_member_declaration_helper(DeclarationAST*& yyast)
      -> bool;
  [[nodiscard]] auto parse_member_declarator(
      InitDeclaratorAST*& yyast, const DeclSpecs& specs,
      PlaceholderReplacement& listReplacement) -> bool;
  [[nodiscard]] auto parse_member_declarator(
      InitDeclaratorAST*& yyast, DeclaratorAST* declarator, Decl decl,
      PlaceholderReplacement& listReplacement) -> bool;
  [[nodiscard]] auto parse_virt_specifier(
      FunctionDeclaratorChunkAST* functionDeclarator) -> bool;
  [[nodiscard]] auto parse_pure_specifier(SourceLocation& equalLoc,
                                          SourceLocation& zeroLoc) -> bool;
  [[nodiscard]] auto parse_conversion_function_id(
      ConversionFunctionIdAST*& yyast,
      NestedNameSpecifierAST* nestedNameSpecifier) -> bool;
  [[nodiscard]] auto parse_base_clause(ClassSpecifierAST* ast) -> bool;
  [[nodiscard]] auto parse_base_specifier_list(ClassSpecifierAST* ast) -> bool;
  void parse_base_specifier(BaseSpecifierAST*& yyast);
  [[nodiscard]] auto parse_base_class_name(BaseSpecifierAST* ast,
                                           Symbol*& resolvedType) -> bool;
  [[nodiscard]] auto parse_class_or_decltype(
      NestedNameSpecifierAST*& nestedNameSpecifier, SourceLocation& templateLoc,
      UnqualifiedIdAST*& unqualifiedId) -> bool;
  [[nodiscard]] auto parse_access_specifier(SourceLocation& loc) -> bool;
  [[nodiscard]] auto parse_ctor_initializer(
      SourceLocation& colonLoc, List<MemInitializerAST*>*& memInitializerList)
      -> bool;
  void parse_mem_initializer_list(List<MemInitializerAST*>*& yyast);
  void parse_mem_initializer(MemInitializerAST*& yyast);
  void skip_unparsed_initializer(SourceLocation start);
  [[nodiscard]] auto skip_mem_initializer_id() -> NameIdAST*;
  void parse_mem_initializer_id(NestedNameSpecifierAST*& nestedNameSpecifier,
                                UnqualifiedIdAST*& yyast);
  [[nodiscard]] auto parse_operator_function_id(OperatorFunctionIdAST*& yyast)
      -> bool;
  [[nodiscard]] auto parse_operator(TokenKind& op, SourceLocation& opLoc,
                                    SourceLocation& openLoc,
                                    SourceLocation& closeLoc) -> bool;
  [[nodiscard]] auto parse_literal_operator_id(LiteralOperatorIdAST*& yyast)
      -> bool;
  [[nodiscard]] auto parse_template_declaration(TemplateDeclarationAST*& yyast)
      -> bool;
  [[nodiscard]] auto parse_template_declaration(
      TemplateDeclarationAST*& yyast,
      std::vector<TemplateDeclarationAST*>& chain) -> bool;
  void parse_template_parameter_list(List<TemplateParameterAST*>*& yyast);
  [[nodiscard]] auto parse_requires_clause(RequiresClauseAST*& yyast) -> bool;

  [[nodiscard]] auto parse_trailing_requires_clause(
      FunctionDeclaratorChunkAST* functionDeclarator, RequiresClauseAST*& yyast)
      -> bool;
  [[nodiscard]] auto parse_constraint_logical_or_expression(
      ExpressionAST*& yyast, const ExprContext& ctx) -> bool;
  [[nodiscard]] auto parse_constraint_logical_and_expression(
      ExpressionAST*& yyast, const ExprContext& ctx) -> bool;
  void parse_template_parameter(TemplateParameterAST*& yyast);
  void parse_template_parameter_declaration(TemplateParameterAST*& yyast);
  [[nodiscard]] auto parse_type_parameter(TemplateParameterAST*& yyast) -> bool;
  [[nodiscard]] auto parse_typename_type_parameter(TemplateParameterAST*& yyast)
      -> bool;
  void parse_template_type_parameter(TemplateParameterAST*& yyast);
  [[nodiscard]] auto parse_constraint_type_parameter(
      TemplateParameterAST*& yyast) -> bool;
  [[nodiscard]] auto parse_type_parameter_key(SourceLocation& classKeyLoc)
      -> bool;
  [[nodiscard]] auto parse_type_constraint(TypeConstraintAST*& yyast,
                                           bool required) -> bool;
  [[nodiscard]] auto parse_unresolved_simple_template_id(
      SimpleTemplateIdAST*& yyast, Symbol* signatureHelpSymbol) -> bool;
  [[nodiscard]] auto parse_simple_template_id(SimpleTemplateIdAST*& yyast)
      -> bool;
  [[nodiscard]] auto parse_simple_template_id(
      SimpleTemplateIdAST*& yyast, NestedNameSpecifierAST* nestedNameSpecifier,
      bool isTemplateIntroduced = false, MemberAccess memberAccess = {},
      TypeNameContext context = TypeNameContext::kGeneral) -> bool;
  [[nodiscard]] auto parse_literal_operator_template_id(
      LiteralOperatorTemplateIdAST*& yyast,
      NestedNameSpecifierAST* nestedNameSpecifier) -> bool;
  [[nodiscard]] auto parse_function_operator_template_id(
      OperatorFunctionTemplateIdAST*& yyast,
      NestedNameSpecifierAST* nestedNameSpecifier) -> bool;
  [[nodiscard]] auto parse_template_id(
      UnqualifiedIdAST*& yyast, NestedNameSpecifierAST* nestedNameSpecifier,
      bool isTemplateIntroduced, MemberAccess memberAccess = {}) -> bool;
  [[nodiscard]] auto parse_template_argument_list(
      List<TemplateArgumentAST*>*& yyast) -> bool;
  [[nodiscard]] auto parse_template_argument(TemplateArgumentAST*& yyast)
      -> bool;
  [[nodiscard]] auto parse_constraint_expression(ExpressionAST*& yyast) -> bool;
  [[nodiscard]] auto parse_deduction_guide(
      DeclarationAST*& yyast, TemplateDeclarationAST* templateHead = nullptr)
      -> bool;
  [[nodiscard]] auto parse_concept_definition(DeclarationAST*& yyast) -> bool;
  [[nodiscard]] auto parse_splicer_specifier(SpecifierAST*& yyast,
                                             DeclSpecs& specs) -> bool;
  [[nodiscard]] auto parse_typename_specifier(SpecifierAST*& yyast,
                                              DeclSpecs& specs) -> bool;
  [[nodiscard]] auto parse_explicit_instantiation(DeclarationAST*& yyast)
      -> bool;
  void instantiateClassTemplateExplicitly(ExplicitInstantiationAST* ast,
                                          SimpleTemplateIdAST* templateId,
                                          ClassSymbol* classSymbol);
  void instantiateMemberClassExplicitly(ExplicitInstantiationAST* ast,
                                        ElaboratedTypeSpecifierAST* elabSpec);

  [[nodiscard]] auto parse_try_block(StatementAST*& yyast,
                                     List<AttributeSpecifierAST*>* attributes)
      -> bool;

  [[nodiscard]] auto parse_function_try_block(FunctionBodyAST*& yyast) -> bool;
  [[nodiscard]] auto parse_skip_handler_seq() -> bool;
  [[nodiscard]] auto defersFunctionBody() const -> bool;
  [[nodiscard]] auto parse_handler(HandlerAST*& yyast) -> bool;
  [[nodiscard]] auto parse_handler_seq(List<HandlerAST*>*& yyast) -> bool;
  [[nodiscard]] auto parse_exception_declaration(
      ExceptionDeclarationAST*& yyast) -> bool;
  [[nodiscard]] auto parse_noexcept_specifier(ExceptionSpecifierAST*& yyast)
      -> bool;
  [[nodiscard]] auto parse_identifier_list(List<NameIdAST*>*& yyast) -> bool;

 private:
  [[nodiscard]] auto lookat(auto... tokens) {
    return lookatHelper(0, tokens...);
  }

  [[nodiscard]] auto lookatHelper(int) const { return true; }

  [[nodiscard]] auto lookatHelper(int n, TokenKind tk, auto... rest) const {
    return LA(n).is(tk) && lookatHelper(n + 1, rest...);
  }

  [[nodiscard]] auto lookatHelper(int n, BuiltinTypeTraitKind bt,
                                  auto... rest) const {
    const auto& tk = LA(n);
    return tk.is(bt) && lookatHelper(n + 1, rest...);
  }

  [[nodiscard]] auto LA(int n = 0) const -> const Token&;

  auto match(TokenKind tk, SourceLocation& location) -> bool;
  auto expect(TokenKind tk, SourceLocation& location) -> bool;

  auto consumeToken() -> SourceLocation {
    return unit_->locationOfIndex(cursor_++);
  }

  [[nodiscard]] auto currentLocation() const -> SourceLocation {
    return unit_->locationOfIndex(cursor_);
  }

  void rewind(SourceLocation location) {
    if (!unit_->ownsLocation(location)) {
      cxx_runtime_error("cannot rewind outside the current token segment");
    }
    cursor_ = unit_->indexOfLocation(location);
  }

  void completePendingFunctionDefinitions();
  [[nodiscard]] auto isDeferredFieldInitializer(Symbol* symbol) const -> bool;
  struct PendingFieldInitializer {
    InitDeclaratorAST* ast;
    ScopeSymbol* scope;
  };
  void recordFieldInitializer(InitDeclaratorAST* ast,
                              SpecifierAST* typeSpecifier,
                              PlaceholderReplacement* listReplacement);
  [[nodiscard]] auto isDeferredDefaultArgument(bool templParam) const -> bool;
  [[nodiscard]] auto isDeferredNoexceptSpecifier() const -> bool;
  [[nodiscard]] auto parametersBelongToMemberDeclaration() const -> bool;
  [[nodiscard]] auto hasPendingFieldInitializer(ClassSymbol* classSymbol,
                                                std::size_t mark) const -> bool;
  [[nodiscard]] auto hasPendingNoexceptSpecifier(ClassSymbol* classSymbol,
                                                 std::size_t mark) const
      -> bool;
  struct PendingDefaultArgument {
    ParameterDeclarationAST* ast;
    ParameterSymbol* symbol;
    FunctionParametersSymbol* scope;
  };

  void completePendingDefaultArguments(std::size_t mark);
  void parseDefaultArgumentsOfTemplate(ParameterDeclarationClauseAST* clause);
  void completeDefaultArguments(
      const std::vector<PendingDefaultArgument>& pending);
  void completeFieldInitializers(
      const std::vector<PendingFieldInitializer>& pending);
  void completePendingFieldInitializers(std::size_t mark);
  struct PendingNoexceptSpecifier {
    FunctionDeclaratorChunkAST* ast;
    ScopeSymbol* scope;
    FunctionSymbol* symbol = nullptr;
  };
  void associatePendingNoexceptSpecifier(DeclaratorAST* declarator,
                                         FunctionSymbol* symbol);
  void completePendingNoexceptSpecifiers(std::size_t mark);
  void completeNoexceptSpecifiers(
      const std::vector<PendingNoexceptSpecifier>& pending);
  void completeFunctionDefinition(FunctionDefinitionAST* ast);

  [[nodiscard]] auto getCurrentNonClassScope() const -> ScopeSymbol*;

  [[nodiscard]] auto scope() const -> ScopeSymbol*;
  void setScope(ScopeSymbol* scope);

  void enterScopeChain(ScopeSymbol* scope);
  void enterDeclaratorScopeChain(ScopeSymbol* scope);
  [[nodiscard]] auto declaresMemberTemplateOf(ScopeSymbol* scope) const -> bool;

  [[nodiscard]] auto isOnLexicalScopeChain(ScopeSymbol* symbol) const -> bool;

  [[nodiscard]] static auto templateParameterScopeDepth(
      TemplateParametersSymbol* templateParameters) -> std::optional<int>;
  [[nodiscard]] auto lexicalTemplateParametersAt(int depth) const
      -> TemplateParametersSymbol*;
  [[nodiscard]] auto templateParametersToEnter(ScopeSymbol* scope) const
      -> TemplateParametersSymbol*;

  [[nodiscard]] auto findsDeclaration(
      NestedNameSpecifierAST* nestedNameSpecifier,
      UnqualifiedIdAST* unqualifiedId) const -> bool;
  [[nodiscard]] auto elaboratedTypeCandidate(const Identifier* name,
                                             TokenKind classKey,
                                             const DeclSpecs& specs) const
      -> Symbol*;

  [[nodiscard]] auto boundTemplateParameter(const Name* name,
                                            Symbol* declared) const -> Symbol*;
  void checkTemplateParameterRebinding(const Name* name,
                                       SourceLocation location,
                                       Symbol* declared = nullptr);
  void checkTemplateParameterRebinding(Symbol* declared);
  void checkTemplateParameterRebinding(const Decl& decl, Symbol* declared);
  void checkTagNameBinding(NestedNameSpecifierAST* nestedNameSpecifier,
                           UnqualifiedIdAST* unqualifiedId, Symbol* declared);
  void checkInitCaptureBindings(LambdaExpressionAST* ast);
  void checkCaptureNames(LambdaExpressionAST* ast);

  void pushScope(ScopeSymbol* symbol);

  [[nodiscard]] auto lexicalScope() const -> Scope* { return lexicalScope_; }

  void check(ExpressionAST** ast,
             ExpressionPosition position = ExpressionPosition::kOperand);
  void check_splicer_operand(ExpressionAST*& expression);

  void resolve_user_defined_literal(ExpressionAST* ast,
                                    std::string_view suffix);

  [[nodiscard]] auto resolve_user_defined_numeric_literal(
      ExpressionAST* ast, std::string_view suffix, bool hasComplexSuffix)
      -> bool;

  [[nodiscard]] auto resolve_literal_operator_call(ExpressionAST* ast,
                                                   std::string_view suffix)
      -> bool;

  void report_invalid_numeric_suffix(ExpressionAST* ast,
                                     std::string_view suffix);

  [[nodiscard]] auto literal_operator_candidates(std::string_view suffix)
      -> Symbol*;

  [[nodiscard]] auto make_literal_operator_call(
      UnqualifiedIdAST* unqualifiedId, Symbol* literalOperators,
      List<ExpressionAST*>* argumentList) -> ExpressionAST*;
  void check(StatementAST* ast);

  void check_function_body(FunctionSymbol* functionSymbol,
                           FunctionBodyAST* functionBody);

  struct DiscardedIfBranches {
    bool statement = false;
    bool elseStatement = false;
  };

  [[nodiscard]] auto discardedIfBranches(IfStatementAST* ast)
      -> DiscardedIfBranches;
  void check(DeclarationAST* ast);

  void check_bool_condition(ExpressionAST*& ast);
  void check_constant_expression(ExpressionAST* ast,
                                 const std::optional<ConstValue>& value,
                                 std::string_view construct);
  void check_discarded_value(ExpressionAST*& ast);
  void check_integral_condition(ExpressionAST*& ast);
  void check_init_declarator(InitDeclaratorAST* initDecl,
                             SpecifierAST* typeSpecifier,
                             PlaceholderReplacement* listReplacement);
  void check_mem_initializers(FunctionDefinitionAST* ast);

  [[nodiscard]] auto enterOrCreateNamespace(const Identifier* identifier,
                                            SourceLocation identifeirLoc,
                                            bool isInline) -> NamespaceSymbol*;

  void enterFunctionScope(FunctionDeclaratorChunkAST* functionDeclarator);

  void check_type_traits();

  [[nodiscard]] auto evaluate_constant_expression(ExpressionAST* expr)
      -> std::optional<ConstValue>;

  void synthesizeAbbreviatedTemplateParams(
      ParameterDeclarationClauseAST* params);

  [[nodiscard]] auto takeAbbreviatedTemplateHead(Decl& decl)
      -> TemplateDeclarationAST*;

  void replaceAbbreviatedPlaceholder(ParameterDeclarationAST* parameter,
                                     ParameterSymbol* parameterSymbol,
                                     SpecifierAST* placeholder,
                                     TemplateParameterAST* templateParameter);
  void setFunctionTemplateHead(FunctionSymbol* functionSymbol, const Decl& decl,
                               TemplateDeclarationAST* templateHead);

  void attachFunctionTemplateDeclarations(SimpleDeclarationAST* declaration);

  void synthesizeLambdaAbbreviatedTemplateParams(LambdaExpressionAST* ast);

  [[nodiscard]] auto lookupUnqualifiedName(const Name* name) -> Symbol*;
  auto rebindParenthesizedCallee(ExpressionAST*& callee) -> bool;
  void lookupUnqualifiedIdExpression(IdExpressionAST* ast,
                                     IdExpressionContext ctx);
  [[nodiscard]] auto lookupUnqualifiedTemplateName(const Name* name) -> Symbol*;

  void checkNestedNameSpecifierAccess(NestedNameSpecifierAST* prefix,
                                      Symbol* symbol, SourceLocation loc,
                                      MemberAccess memberAccess);

  void deferAccessCheck(NestedNameSpecifierAST* nestedNameSpecifier,
                        Symbol* symbol, SourceLocation loc);
  void replayDeferredAccessChecks(std::span<const DeferredAccessCheck> checks);

  [[nodiscard]] auto nestedNameSpecifierComponentError(
      NestedNameSpecifierAST* prefix, Symbol* found,
      const Identifier* identifier, bool ambiguous,
      MemberAccess memberAccess) const -> std::optional<std::string>;

  void reportNonScopeQualifier(const Type* type, SourceLocation loc);

  [[nodiscard]] auto resolveQualifier(Symbol* symbol, SourceLocation loc,
                                      MemberAccess memberAccess) -> Symbol*;

  void reportUnsuitableDeclaratorQualifier(
      NestedNameSpecifierAST* nestedNameSpecifier);

  void checkInjectedClassName(Symbol* symbol, SourceLocation loc);

  ScopeSymbol* accessCheckScope_ = nullptr;

  void flushDeferredAccessChecks(ScopeSymbol* accessingScope);
  void discardDeferredAccessChecks(std::size_t count);

  [[nodiscard]] auto declareFunction(DeclaratorAST* declarator, Decl& decl)
      -> FunctionSymbol*;

  struct DeferredAccessChecksGuard {
    explicit DeferredAccessChecksGuard(Parser* parser) : parser_(parser) {}
    ~DeferredAccessChecksGuard() {
      parser_->flushDeferredAccessChecks(parser_->binder_.scope());
    }

    DeferredAccessChecksGuard(const DeferredAccessChecksGuard&) = delete;
    auto operator=(const DeferredAccessChecksGuard&)
        -> DeferredAccessChecksGuard& = delete;

   private:
    Parser* parser_;
  };

  struct AccessCheckScopeGuard {
    AccessCheckScopeGuard(Parser* parser, const Decl& decl,
                          DeclaratorAST* declarator);
    AccessCheckScopeGuard(Parser* parser, ScopeSymbol* scope);
    ~AccessCheckScopeGuard() { parser_->accessCheckScope_ = saved_; }

    AccessCheckScopeGuard(const AccessCheckScopeGuard&) = delete;
    auto operator=(const AccessCheckScopeGuard&)
        -> AccessCheckScopeGuard& = delete;

   private:
    Parser* parser_;
    ScopeSymbol* saved_ = nullptr;
  };

  [[nodiscard]] auto isC() const { return lang_ == LanguageKind::kC; }

  [[nodiscard]] auto isCxx() const { return lang_ == LanguageKind::kCXX; }

 private:
  TranslationUnit* unit_ = nullptr;
  TypeTraits traits;
  Binder binder_;
  Arena* pool_ = nullptr;
  Control* control_ = nullptr;
  DiagnosticsClient* diagnosticClient_ = nullptr;
  ScopeSymbol* globalScope_ = nullptr;
  Scope* lexicalScope_ = nullptr;
  std::vector<DeferredAccessCheck> deferredAccessChecks_;
  LanguageKind lang_ = LanguageKind::kCXX;
  bool skipFunctionBody_ = false;
  bool moduleUnit_ = false;
  const Identifier* moduleId_ = nullptr;
  const Identifier* importId_ = nullptr;
  const Identifier* finalId_ = nullptr;
  const Identifier* overrideId_ = nullptr;
  int templArgDepth_ = 0;
  int classDepth_ = 0;
  ClassSymbol* outermostClassBeingDefined_ = nullptr;
  int uncheckedInitializerDepth_ = 0;
  int unevaluatedOperandDepth_ = 0;
  struct MarkedOperand {
    SourceLocation location;
    ExpressionPosition position = ExpressionPosition::kOperand;
  };
  MarkedOperand markedOperand_;
  std::uint32_t cursor_ = 0;
  FailedParse deepestFailedParse_;
  std::uint32_t rejectedTypeNameCursor_ = 0;
  Scope* rejectedTypeNameScope_ = nullptr;
  TypeNameContext rejectedTypeNameContext_{};
  int anonNamespaceCount_ = 0;
  int templateParameterDepth_ = -1;
  int parameterClauseDepth_ = 0;
  int templateParameterCount_ = 0;
  TemplateDeclarationAST* abbreviatedTemplateHead_ = nullptr;
  TemplateDeclarationAST* enclosingExplicitTemplateHead_ = nullptr;
  bool didAcceptCompletionToken_ = false;
  EnclosingStatements enclosingStatements_;
  std::unique_ptr<TopLevelDeclarationSequence> topLevelDeclarationSequence_;
  std::vector<FunctionDefinitionAST*> pendingFunctionDefinitions_;
  std::vector<PendingFieldInitializer> pendingFieldInitializers_;
  std::vector<ClassSymbol*> classesWithDeferredFieldInitializers_;

  std::vector<PendingDefaultArgument> pendingDefaultArguments_;
  std::vector<PendingNoexceptSpecifier> pendingNoexceptSpecifiers_;

  template <typename T>
  class CachedAST {
   public:
    struct Entry {
      ScopeSymbol* scope = nullptr;
      int classDepth = 0;
      bool suppressAccessChecks = false;
      SourceLocation endLoc;
      T* ast = nullptr;
      bool parsed = false;
      std::vector<Diagnostic> diagnostics;
      std::vector<DeferredAccessCheck> deferredAccessChecks;
    };

    CachedAST(const CachedAST&) = delete;
    auto operator=(const CachedAST&) -> CachedAST& = delete;

    CachedAST() = default;

    [[nodiscard]] auto empty() const -> bool { return entries_.empty(); }

    [[nodiscard]] auto get(SourceLocation loc, ScopeSymbol* scope,
                           int classDepth, bool suppressAccessChecks) const
        -> const Entry* {
      for (const auto& [key, entry] : entries_) {
        if (key == loc && entry.scope == scope &&
            entry.classDepth == classDepth &&
            entry.suppressAccessChecks == suppressAccessChecks)
          return &entry;
      }
      return nullptr;
    }

    void erase(SourceLocation loc) {
      std::erase_if(entries_,
                    [loc](const auto& item) { return item.first == loc; });
    }

    void eraseBefore(SourceLocation loc) {
      if (entries_.empty()) return;
      std::erase_if(entries_,
                    [loc](const auto& item) { return item.first < loc; });
    }

    void set(SourceLocation startLoc, ScopeSymbol* scope, int classDepth,
             bool suppressAccessChecks, SourceLocation endLoc, T* ast,
             bool parsed, std::vector<Diagnostic> diagnostics,
             std::vector<DeferredAccessCheck> deferredAccessChecks = {}) {
      Entry parse{scope,
                  classDepth,
                  suppressAccessChecks,
                  endLoc,
                  ast,
                  parsed,
                  std::move(diagnostics),
                  std::move(deferredAccessChecks)};
      for (auto& [key, entry] : entries_) {
        if (key == startLoc && entry.scope == scope &&
            entry.classDepth == classDepth &&
            entry.suppressAccessChecks == suppressAccessChecks) {
          entry = std::move(parse);
          return;
        }
      }
      entries_.emplace_back(startLoc, std::move(parse));
    }

   private:
    std::vector<std::pair<SourceLocation, Entry>> entries_;
  };

  void forgetParsesBeforeCursor();

  std::uint32_t backtrackPoints_ = 0;
  CachedAST<ParameterDeclarationClauseAST> parameter_declaration_clauses_;
  CachedAST<TemplateArgumentAST> template_arguments_;
};
}  // namespace cxx
