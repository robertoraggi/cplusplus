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

#include <cxx/decl.h>
#include <cxx/diagnostics_client.h>
#include <cxx/type_traits.h>

// cxx
#include <cxx/ast.h>
#include <cxx/ast_interpreter.h>
#include <cxx/attributes.h>
#include <cxx/control.h>
#include <cxx/dependent_types.h>
#include <cxx/memory_layout.h>
#include <cxx/names.h>
#include <cxx/standard_conversion.h>
#include <cxx/symbols.h>
#include <cxx/translation_unit.h>
#include <cxx/type_checker.h>
#include <cxx/types.h>

namespace cxx {

void checkFunctionType(TranslationUnit* unit, const FunctionType* type,
                       SourceLocation location) {
  if (!type) return;

  const auto returnType = type->returnType();

  if (unit->typeTraits().is_array(returnType)) {
    unit->error(location,
                std::format("function returning array type '{}' is not allowed",
                            to_diag_string(returnType)));
  } else if (unit->typeTraits().is_function(returnType)) {
    unit->error(
        location,
        std::format("function returning function type '{}' is not allowed",
                    to_diag_string(returnType)));
  }

  if (unit->control()->memoryLayout()->isAArch64()) return;

  if (unqualified_cast<HalfType>(returnType))
    unit->error(location,
                "function return value cannot have __fp16 type on this target");

  for (auto parameter : type->parameterTypes()) {
    if (unqualified_cast<HalfType>(parameter))
      unit->error(location,
                  "function parameter cannot have __fp16 type on this target");
  }
}

auto exceptionSpecifierIsNoexcept(TranslationUnit* unit,
                                  ExceptionSpecifierAST* ast) -> bool {
  if (ast_cast<ThrowExceptionSpecifierAST>(ast)) return true;

  auto noexceptSpecifier = ast_cast<NoexceptSpecifierAST>(ast);
  if (!noexceptSpecifier) return false;
  if (!noexceptSpecifier->expression) return true;

  auto interpreter = ASTInterpreter{unit};
  auto value = interpreter.evaluate(noexceptSpecifier->expression);
  if (!value.has_value()) return false;
  return interpreter.toBool(*value).value_or(false);
}

void setFunctionNoexcept(Control* control, FunctionSymbol* function,
                         bool isNoexcept) {
  if (!function) return;
  auto functionType = type_cast<FunctionType>(function->type());
  if (!functionType || functionType->exceptionSpecification() ==
                           ExceptionSpecification{isNoexcept})
    return;

  function->setType(control->getFunctionType(
      functionType->returnType(),
      std::vector<const Type*>(functionType->parameterTypes().begin(),
                               functionType->parameterTypes().end()),
      functionType->isVariadic(), functionType->cvQualifiers(),
      functionType->refQualifier(), isNoexcept));
}

namespace {

struct ArrayBound {
  enum class Kind { kConstant, kNegative, kNonConstant, kDependent };

  Kind kind = Kind::kDependent;
  std::uint64_t size = 0;
  bool evaluated = false;
};

[[nodiscard]] auto evaluateArrayBound(TranslationUnit* unit,
                                      ArrayDeclaratorChunkAST* ast)
    -> ArrayBound {
  ASTInterpreter interp{unit, ast->evaluationScope};
  const auto constValue = interp.evaluate(ast->expression);

  if (constValue) {
    auto sizeType = unit->control()->getSizeType();
    auto converted = interp.toIntegralType(constValue.value(), sizeType);

    if (converted) {
      auto size = std::get<ConstInt>(*converted);
      auto number = std::get_if<ConstInt>(&constValue.value());
      if (number && *number != size)
        return {.kind = ArrayBound::Kind::kNegative, .evaluated = true};
      return {.kind = ArrayBound::Kind::kConstant,
              .size = size.toUIntMax(),
              .evaluated = true};
    }
  }

  if (isDependent(unit, ast->expression))
    return {.kind = ArrayBound::Kind::kDependent};

  return {.kind = ArrayBound::Kind::kNonConstant,
          .evaluated = constValue.has_value()};
}

class GetFunctionPrototype {
  enum class Kind { Direct, Ptr, Function, Array };

  FunctionDeclaratorChunkAST* prototype_ = nullptr;
  Kind kind_ = Kind::Direct;

 public:
  GetFunctionPrototype() = default;

  FunctionDeclaratorChunkAST* operator()(DeclaratorAST* declarator) {
    makeDirect();
    process(declarator);
    return prototype_;
  }

  [[nodiscard]] auto appliesNoTypeOperator() const -> bool {
    return kind_ == Kind::Direct;
  }

 private:
  void makeDirect() {
    prototype_ = nullptr;
    kind_ = Kind::Direct;
  }

  void makePtr() {
    prototype_ = nullptr;
    kind_ = Kind::Ptr;
  }

  void makeArray() {
    prototype_ = nullptr;
    kind_ = Kind::Array;
  }

  void makeFunction(FunctionDeclaratorChunkAST* prototype) {
    prototype_ = prototype;
    kind_ = Kind::Function;
  }

  void process(DeclaratorAST* declarator) {
    if (!declarator) return;
    if (declarator->ptrOpList) makePtr();
    if (declarator->declaratorChunkList) {
      auto chunk = declarator->declaratorChunkList->value;
      if (auto prototype = ast_cast<FunctionDeclaratorChunkAST>(chunk))
        makeFunction(prototype);
      else if (ast_cast<ArrayDeclaratorChunkAST>(chunk))
        makeArray();
    }
    auto nested = ast_cast<NestedDeclaratorAST>(declarator->coreDeclarator);
    if (nested) process(nested->declarator);
  }
};

struct GetDeclaratorType {
  TranslationUnit* unit = nullptr;
  bool diagnoses = false;
  bool adjustsArrays = false;
  ArrayDeclaratorChunkAST* adjustedArray = nullptr;
  const Type* type_ = nullptr;
  bool formedReference_ = false;

  auto control() const -> Control* { return unit->control(); }

  auto operator()(DeclaratorAST* ast, const Type* type) -> const Type* {
    if (!ast) return type;

    std::swap(type_, type);

    std::invoke(*this, ast);

    std::swap(type_, type);

    return type;
  }

  void operator()(DeclaratorAST* ast) {
    for (auto it = ast->ptrOpList; it; it = it->next) visit(*this, it->value);

    std::invoke(*this, ast->declaratorChunkList);

    if (ast->coreDeclarator) visit(*this, ast->coreDeclarator);
  }

  void operator()(List<DeclaratorChunkAST*>* chunks) {
    if (!chunks) return;
    std::invoke(*this, chunks->next);
    visit(*this, chunks->value);
  }

  void operator()(PointerOperatorAST* ast) {
    if (unit->typeTraits().is_reference(type_)) {
      if (diagnoses) {
        unit->error(ast->firstSourceLocation(),
                    std::format("pointer to reference type '{}' is not allowed",
                                to_diag_string(type_)));
      }
      type_ = unit->typeTraits().remove_reference(type_);
    }

    formedReference_ = false;
    type_ = control()->getPointerType(type_);

    applyCvQualifiers(ast->cvQualifierList);

    type_ = applyTypeAttributes(unit, ast->attributeList, type_,
                                ast->firstSourceLocation(), diagnoses);
  }

  void operator()(BlockPointerOperatorAST* ast) {
    formedReference_ = false;

    auto functionType = unqualified_cast<FunctionType>(type_);
    if (!functionType) {
      if (diagnoses && type_) {
        unit->error(ast->caretLoc,
                    std::format("a block pointer requires a function type, "
                                "not '{}'",
                                to_diag_string(type_)));
      }
      return;
    }

    type_ = control()->getBlockPointerType(functionType);

    applyCvQualifiers(ast->cvQualifierList);

    type_ = applyTypeAttributes(unit, ast->attributeList, type_,
                                ast->firstSourceLocation(), diagnoses);
  }

  void applyCvQualifiers(List<SpecifierAST*>* cvQualifierList) {
    for (auto it = cvQualifierList; it; it = it->next) {
      if (ast_cast<ConstQualifierAST>(it->value)) {
        type_ = unit->typeTraits().add_const(type_);
      } else if (ast_cast<VolatileQualifierAST>(it->value)) {
        type_ = unit->typeTraits().add_volatile(type_);
      }
    }
  }

  void operator()(ReferenceOperatorAST* ast) {
    if (unit->typeTraits().is_void(type_)) {
      if (diagnoses) {
        unit->error(ast->firstSourceLocation(),
                    "reference to void type is not allowed");
      }
      return;
    }

    if (formedReference_) {
      if (diagnoses) {
        unit->error(
            ast->firstSourceLocation(),
            std::format("reference to reference type '{}' is not allowed",
                        to_diag_string(type_)));
      }
      return;
    }

    if (ast->refOp == TokenKind::T_AMP_AMP) {
      type_ = unit->typeTraits().add_rvalue_reference(type_);
    } else {
      type_ = unit->typeTraits().add_lvalue_reference(type_);
    }

    formedReference_ = true;
    type_ = applyTypeAttributes(unit, ast->attributeList, type_,
                                ast->firstSourceLocation(), diagnoses);
  }

  void operator()(PtrToMemberOperatorAST* ast) {
    formedReference_ = false;

    if (!type_) return;

    auto symbol = ast->nestedNameSpecifier->symbol;
    if (!symbol) return;

    auto classType = symbol->type();
    const auto designatesClass =
        classType && (isDependent(unit, classType) ||
                      unit->typeTraits().is_class_or_union(classType));
    if (!designatesClass) {
      if (diagnoses)
        unit->error(ast->nestedNameSpecifier->firstSourceLocation(),
                    "a pointer to member shall designate a class");
      type_ = nullptr;
      return;
    }

    if (unit->typeTraits().is_reference(type_)) {
      if (diagnoses) {
        unit->error(
            ast->firstSourceLocation(),
            std::format(
                "pointer to member of reference type '{}' is not allowed",
                to_diag_string(type_)));
      }
      type_ = unit->typeTraits().remove_reference(type_);
    } else if (diagnoses && unit->typeTraits().is_void(type_)) {
      unit->error(ast->firstSourceLocation(),
                  "pointer to member of void type is not allowed");
    }

    type_ = control()->getMemberPointerType(classType, type_);

    applyCvQualifiers(ast->cvQualifierList);

    type_ = applyTypeAttributes(unit, ast->attributeList, type_,
                                ast->firstSourceLocation(), diagnoses);
  }

  void operator()(BitfieldDeclaratorAST* ast) {}

  void operator()(ParameterPackAST* ast) {
    if (ast->coreDeclarator) visit(*this, ast->coreDeclarator);
  }

  void operator()(IdDeclaratorAST* ast) {
    type_ = applyTypeAttributes(unit, ast->attributeList, type_,
                                ast->firstSourceLocation(), diagnoses);
  }

  void operator()(NestedDeclaratorAST* ast) {
    std::invoke(*this, ast->declarator);
  }

  void operator()(FunctionDeclaratorChunkAST* ast) {
    formedReference_ = false;

    auto returnType = type_;
    auto parameterTypes =
        getParameterTypes(unit, ast->parameterDeclarationClause);
    bool isVariadic = false;

    if (auto params = ast->parameterDeclarationClause) {
      isVariadic = params->isVariadic;
    }

    CvQualifiers cvQualifiers = CvQualifiers::kNone;
    for (auto it = ast->cvQualifierList; it; it = it->next) {
      if (ast_cast<ConstQualifierAST>(it->value))
        cvQualifiers |= CvQualifiers::kConst;
      else if (ast_cast<VolatileQualifierAST>(it->value))
        cvQualifiers |= CvQualifiers::kVolatile;
    }

    RefQualifier refQualifier = RefQualifier::kNone;

    if (ast->refOp != TokenKind::T_EOF_SYMBOL) {
      if (ast->refOp == TokenKind::T_AMP_AMP) {
        refQualifier = RefQualifier::kRvalue;
      } else {
        refQualifier = RefQualifier::kLvalue;
      }
    }

    ExceptionSpecification exceptionSpecification = false;
    if (auto specification =
            ast_cast<NoexceptSpecifierAST>(ast->exceptionSpecifier);
        specification && isDependent(unit, specification->expression)) {
      exceptionSpecification = specification->expression;
    } else if (ast->exceptionSpecifier) {
      exceptionSpecification = visit(*this, ast->exceptionSpecifier);
    }

    if (ast->trailingReturnType) {
#if false
        if (!type_cast<AutoType>(returnType)) {
          p->parse_warn(ast->trailingReturnType->firstSourceLocation(),
                        std::format("function with trailing return type must "
                                    "be declared with 'auto', not '{}'",
                                    to_diag_string(returnType)));
        }
#endif

      if (ast->trailingReturnType->typeId) {
        returnType = ast->trailingReturnType->typeId->type;
      }
    }

    if (unit->language() == LanguageKind::kC) {
      auto traits = unit->typeTraits();
      returnType = traits.remove_cv(traits.remove_atomic(returnType));
    }

    auto functionType = control()->getFunctionType(
        returnType, std::move(parameterTypes), isVariadic, cvQualifiers,
        refQualifier, exceptionSpecification);
    if (diagnoses) {
      checkFunctionType(unit, functionType, ast->firstSourceLocation());
      rejectNullabilityQualifiers(ast->cvQualifierList, functionType);
    }
    type_ = functionType;

    type_ = applyTypeAttributes(unit, ast->attributeList, type_,
                                ast->firstSourceLocation(), diagnoses);
  }

  void operator()(ArrayDeclaratorChunkAST* ast) {
    auto traits = unit->typeTraits();
    const auto location = ast->firstSourceLocation();

    if (traits.is_reference(type_)) {
      if (diagnoses) {
        unit->error(location,
                    std::format("array element type '{}' is a reference type",
                                to_diag_string(type_)));
      }
      type_ = traits.remove_reference(type_);
    } else if (diagnoses && traits.is_function(type_)) {
      unit->error(location,
                  std::format("array element type '{}' is a function type",
                              to_diag_string(type_)));
    } else if (diagnoses && traits.is_unbounded_array(type_)) {
      unit->error(
          location,
          std::format("array element type '{}' is an array of unknown bound",
                      to_diag_string(type_)));
    } else if (diagnoses && traits.is_void(type_)) {
      unit->error(location, "array element type 'void' is void");
    }

    formedReference_ = false;
    type_ = arrayTypeOf(ast);
    if (diagnoses && ast != adjustedArray)
      rejectNullabilityQualifiers(ast->typeQualifierList, type_);
    type_ = applyTypeAttributes(unit, ast->attributeList, type_, location,
                                diagnoses);
  }

  void rejectNullabilityQualifiers(List<SpecifierAST*>* qualifiers,
                                   const Type* type) {
    for (auto qualifier : ListView{qualifiers}) {
      if (auto nullability = ast_cast<NullabilityQualifierAST>(qualifier))
        rejectNullabilityQualifier(nullability, type);
    }
  }

  void rejectNullabilityQualifier(NullabilityQualifierAST* qualifier,
                                  const Type* type) {
    unit->error(
        qualifier->nullabilityLoc,
        std::format("nullability qualifier '{}' cannot apply to non-pointer "
                    "type '{}'",
                    Token::spell(qualifier->nullability),
                    to_diag_string(type)));
  }

  void checkSpecifiersNullability(const DeclSpecs& specs,
                                  DeclaratorAST* declarator) {
    auto qualifier = specs.nullabilityQualifier;
    if (!qualifier) return;
    if (unit->typeTraits().can_have_nullability(specs.type())) return;
    if (adjustsSpecifiersArray(specs.type(), declarator)) return;
    rejectNullabilityQualifier(qualifier, specs.type());
  }

  [[nodiscard]] auto adjustsSpecifiersArray(const Type* type,
                                            DeclaratorAST* declarator) const
      -> bool {
    if (!adjustsArrays || outermostDerivation(declarator)) return false;
    return unit->typeTraits().is_array(type);
  }

  [[nodiscard]] static auto outermostDerivation(DeclaratorAST* ast) -> AST* {
    if (!ast) return nullptr;
    if (auto nested = ast_cast<NestedDeclaratorAST>(ast->coreDeclarator)) {
      if (auto derivation = outermostDerivation(nested->declarator))
        return derivation;
    }
    if (ast->declaratorChunkList) return ast->declaratorChunkList->value;
    PtrOperatorAST* last = nullptr;
    for (auto ptrOp : ListView{ast->ptrOpList}) last = ptrOp;
    return last;
  }

  [[nodiscard]] auto arrayTypeOf(ArrayDeclaratorChunkAST* ast) -> const Type* {
    if (!ast->expression) return control()->getUnboundedArrayType(type_);

    const auto bound = evaluateArrayBound(unit, ast);
    const auto isSfinae = unit->diagnosticsClient()->isSfinae();

    switch (bound.kind) {
      case ArrayBound::Kind::kNegative:
        return control()->getBoundedArrayType(type_, 1);
      case ArrayBound::Kind::kConstant:
        if (!bound.size && isSfinae)
          return control()->getBoundedArrayType(type_, 1);
        return control()->getBoundedArrayType(type_, bound.size);
      case ArrayBound::Kind::kNonConstant:
        if (isSfinae) return control()->getBoundedArrayType(type_, 1);
        break;
      case ArrayBound::Kind::kDependent:
        break;
    }

    return control()->getUnresolvedBoundedArrayType(unit, type_,
                                                    ast->expression);
  }

  auto operator()(ThrowExceptionSpecifierAST* ast) -> bool {
    return exceptionSpecifierIsNoexcept(unit, ast);
  }

  auto operator()(NoexceptSpecifierAST* ast) -> bool {
    return exceptionSpecifierIsNoexcept(unit, ast);
  }
};

}  // namespace

void checkArrayBound(TranslationUnit* unit, ArrayDeclaratorChunkAST* ast) {
  if (!ast || !ast->expression) return;

  StandardConversion{unit}.prepareConstantValueOperand(ast->expression);

  const auto bound = evaluateArrayBound(unit, ast);
  const auto location = ast->expression->firstSourceLocation();

  if (bound.evaluated)
    unit->dischargeImmediateEscalations(location,
                                        ast->expression->lastSourceLocation());

  switch (bound.kind) {
    case ArrayBound::Kind::kNegative:
      unit->error(location, "array declared with a negative size");
      return;
    case ArrayBound::Kind::kConstant:
      if (!bound.size && unit->diagnosticsClient()->isSfinae())
        unit->error(location, "array declared with a size of zero");
      return;
    case ArrayBound::Kind::kNonConstant:
      break;
    case ArrayBound::Kind::kDependent:
      return;
  }

  if (unit->diagnosticsClient()->isSfinae()) {
    unit->error(location, "array bound is not a constant expression");
    return;
  }

  TypeChecker check{unit};
  check.setScope(ast->evaluationScope);
  check.setReportErrors(true);
  check.evaluateImmediateInitializer(ast->expression);
}

[[nodiscard]] auto getFunctionPrototype(DeclaratorAST* declarator)
    -> FunctionDeclaratorChunkAST* {
  GetFunctionPrototype prototype;
  return prototype(declarator);
}

auto declared_function_prototype(FunctionSymbol* function)
    -> FunctionDeclaratorChunkAST* {
  auto declaration = template_declaration_ast(function);
  if (auto definition = ast_cast<FunctionDefinitionAST>(declaration))
    return getFunctionPrototype(definition->declarator);
  auto simple = ast_cast<SimpleDeclarationAST>(declaration);
  if (!simple) return nullptr;
  for (auto initDeclarator : ListView{simple->initDeclaratorList}) {
    auto declared = symbol_cast<FunctionSymbol>(initDeclarator->symbol);
    if (declared && declared->canonical() == function->canonical())
      return getFunctionPrototype(initDeclarator->declarator);
  }
  return nullptr;
}

auto declaresFunction(DeclaratorAST* declarator, const Type* type) -> bool {
  GetFunctionPrototype classification;
  if (classification(declarator)) return true;
  return classification.appliesNoTypeOperator() &&
         type_cast<FunctionType>(type) != nullptr;
}

auto declaresExplicitObjectParameter(ParameterDeclarationClauseAST* clause)
    -> bool {
  if (!clause || !clause->parameterDeclarationList) return false;
  return clause->parameterDeclarationList->value->isThisIntroduced;
}

auto getParameterTypes(TranslationUnit* unit,
                       ParameterDeclarationClauseAST* clause)
    -> std::vector<const Type*> {
  std::vector<const Type*> parameterTypes;
  if (!clause) return parameterTypes;

  for (auto parameter : ListView{clause->parameterDeclarationList}) {
    if (!parameter || !parameter->type) continue;
    if (unit->typeTraits().is_void(parameter->type)) continue;
    if (parameter->isPack) {
      parameterTypes.push_back(
          unit->control()->getPackExpansionType(parameter->type));
      continue;
    }
    parameterTypes.push_back(parameter->type);
  }

  return parameterTypes;
}

[[nodiscard]] auto getDeclaratorType(TranslationUnit* unit,
                                     DeclaratorAST* declarator,
                                     const Type* type) -> const Type* {
  return GetDeclaratorType{.unit = unit}(declarator, type);
}

void checkDeclaratorType(TranslationUnit* unit, DeclaratorAST* declarator,
                         const DeclSpecs& specs, bool adjustsArrays) {
  const auto type = specs.type();
  if (isDependent(unit, getDeclaratorType(unit, declarator, type))) return;
  GetDeclaratorType check{
      .unit = unit, .diagnoses = true, .adjustsArrays = adjustsArrays};
  if (adjustsArrays) {
    check.adjustedArray = ast_cast<ArrayDeclaratorChunkAST>(
        GetDeclaratorType::outermostDerivation(declarator));
  }
  std::ignore = check(declarator, type);
  check.checkSpecifiersNullability(specs, declarator);
}

namespace {

[[nodiscard]] auto isVectorTypeAttribute(AttributeKind kind) -> bool {
  return kind == AttributeKind::kVectorSize ||
         kind == AttributeKind::kExtVectorType;
}

[[nodiscard]] auto vectorKindOf(AttributeKind kind) -> VectorKind {
  return kind == AttributeKind::kExtVectorType ? VectorKind::kExt
                                               : VectorKind::kGnu;
}

[[nodiscard]] auto vectorSizeKindOf(AttributeKind kind) -> VectorSizeKind {
  return kind == AttributeKind::kExtVectorType ? VectorSizeKind::kElements
                                               : VectorSizeKind::kBytes;
}

[[nodiscard]] auto attributeArgumentExpression(
    AttributeArgumentClauseAST* clause) -> ExpressionAST* {
  if (!clause || !clause->expressionList) return nullptr;
  if (clause->expressionList->next) return nullptr;
  return clause->expressionList->value;
}

}  // namespace

namespace {

[[nodiscard]] auto applyVectorTypeAttributes(
    TranslationUnit* unit, std::span<const AttributeRef> attributes,
    const Type* type, SourceLocation location, bool diagnose) -> const Type* {
  if (!type) return type;

  auto found = std::ranges::find_if(attributes, isVectorTypeAttribute,
                                    &AttributeRef::kind);

  if (found == attributes.end()) return type;

  const auto attribute = *found;
  const auto at = attribute.location ? attribute.location : location;
  const auto vectorKind = vectorKindOf(attribute.kind());
  const auto sizeKind = vectorSizeKindOf(attribute.kind());
  const auto attributeName = attribute.spelling->name;

  auto sizeExpression = attributeArgumentExpression(attribute.argumentClause);

  if (!sizeExpression) {
    if (diagnose)
      unit->error(
          at, std::format("'{}' attribute takes one argument", attributeName));
    return type;
  }

  auto control = unit->control();

  if (isDependent(unit, type) || isDependent(unit, sizeExpression)) {
    return control->getUnresolvedVectorType(unit, type, sizeExpression,
                                            vectorKind, sizeKind);
  }

  if (!unit->typeTraits().is_vector_element_type(type, vectorKind)) {
    if (diagnose)
      unit->error(at, std::format("invalid vector element type '{}'",
                                  to_diag_string(type)));
    return type;
  }

  ASTInterpreter interp{unit};
  auto constValue = interp.evaluate(sizeExpression);
  auto size = constValue ? interp.toInt(*constValue) : std::nullopt;

  if (!size) {
    if (diagnose)
      unit->error(at, std::format("'{}' attribute requires an integer constant",
                                  attributeName));
    return type;
  }

  if (*size < 0) {
    if (diagnose) unit->error(at, "vector must have non-negative size");
    return type;
  }

  auto elementCount = static_cast<std::size_t>(*size);

  if (sizeKind == VectorSizeKind::kBytes) {
    auto elementSize = control->memoryLayout()->sizeOf(type);
    if (!elementSize || *elementSize == 0) {
      if (diagnose)
        unit->error(at, std::format("invalid vector element type '{}'",
                                    to_diag_string(type)));
      return type;
    }
    if (elementCount % *elementSize != 0) {
      if (diagnose)
        unit->error(at,
                    "vector size not an integral multiple of component size");
      return type;
    }
    elementCount /= *elementSize;
  }

  if (elementCount == 0) {
    if (diagnose) unit->error(at, "zero vector size");
    return type;
  }

  return control->getVectorType(type, elementCount, vectorKind);
}

[[nodiscard]] auto applyAddressSpaceAttribute(TranslationUnit* unit,
                                              const AttributeRef& attribute,
                                              const Type* type,
                                              SourceLocation location,
                                              bool diagnose) -> const Type* {
  const auto at = attribute.location ? attribute.location : location;
  auto expression = attributeArgumentExpression(attribute.argumentClause);
  if (!expression) {
    if (diagnose)
      unit->error(at, "'address_space' attribute takes one argument");
    return type;
  }
  auto traits = unit->typeTraits();
  if (traits.is_reference(type) || traits.is_function(type)) {
    if (diagnose)
      unit->error(at,
                  "address space cannot qualify a reference or function type");
    return type;
  }
  if (isDependent(unit, expression)) return type;
  ASTInterpreter interpreter{unit};
  auto value = interpreter.evaluate(expression);
  auto number = value ? std::get_if<ConstInt>(&*value) : nullptr;
  if (!number) {
    if (diagnose)
      unit->error(at, "'address_space' attribute requires an integer constant");
    return type;
  }
  if (number->isNegative() || number->toUWide() > QualType::MaxAddressSpace) {
    if (diagnose)
      unit->error(at, "address space must be between 0 and 16777215");
    return type;
  }
  const auto space = std::uint32_t(number->toUIntMax());
  if (auto previous = address_space(type)) {
    if (!diagnose) return type;
    if (*previous == space)
      unit->warning(at, "duplicate address space qualifier");
    else
      unit->error(at, "conflicting address space qualifiers");
    return type;
  }
  return traits.add_qualifiers(type, CvQualifiers::kNone, space);
}

}  // namespace

auto applyTypeAttributes(TranslationUnit* unit,
                         List<AttributeSpecifierAST*>* attributeList,
                         const Type* type, SourceLocation location,
                         bool diagnose) -> const Type* {
  if (!type || !attributeList) return type;
  const auto attributes = knownAttributes(unit, attributeList);
  for (const auto& attribute : attributes) {
    if (attribute.kind() != AttributeKind::kAddressSpace) continue;
    type =
        applyAddressSpaceAttribute(unit, attribute, type, location, diagnose);
  }
  return applyVectorTypeAttributes(unit, attributes, type, location, diagnose);
}

[[nodiscard]] auto getGenericSelectionExpression(
    GenericSelectionExpressionAST* ast) -> ExpressionAST* {
  if (!ast || ast->matchedAssocIndex < 0) return nullptr;

  int index = 0;
  for (auto assoc : ListView{ast->genericAssociationList}) {
    if (index++ != ast->matchedAssocIndex) continue;
    if (auto entry = ast_cast<DefaultGenericAssociationAST>(assoc))
      return entry->expression;
    if (auto entry = ast_cast<TypeGenericAssociationAST>(assoc))
      return entry->expression;
    break;
  }

  return nullptr;
}

[[nodiscard]] auto getDeclaratorId(DeclaratorAST* declarator)
    -> IdDeclaratorAST* {
  if (!declarator) return nullptr;

  if (auto id = ast_cast<IdDeclaratorAST>(declarator->coreDeclarator)) {
    return id;
  }

  if (auto nested = ast_cast<NestedDeclaratorAST>(declarator->coreDeclarator)) {
    return getDeclaratorId(nested->declarator);
  }

  return nullptr;
}

Decl::Decl(const DeclSpecs& specs, DeclaratorAST* declarator) : specs{specs} {
  declaratorId = getDeclaratorId(declarator);

  if (declarator) {
    bitfieldDeclarator =
        ast_cast<BitfieldDeclaratorAST>(declarator->coreDeclarator);
  }
}

auto Decl::location() const -> SourceLocation {
  if (bitfieldDeclarator) return bitfieldDeclarator->firstSourceLocation();
  if (declaratorId) return declaratorId->firstSourceLocation();
  return {};
}

auto Decl::nameLocation() const -> SourceLocation {
  if (declaratorId && declaratorId->unqualifiedId)
    return declaratorId->unqualifiedId->firstSourceLocation();
  return location();
}

auto Decl::getName() const -> const Name* {
  auto control = specs.control();

  if (bitfieldDeclarator)
    return get_name(control, bitfieldDeclarator->unqualifiedId);

  if (!declaratorId) return nullptr;
  if (!declaratorId->unqualifiedId) return nullptr;

  return get_name(control, declaratorId->unqualifiedId);
}

auto Decl::getNestedNameSpecifier() const -> NestedNameSpecifierAST* {
  if (!declaratorId) return nullptr;
  return declaratorId->nestedNameSpecifier;
}

auto Decl::getScope() const -> ScopeSymbol* {
  auto nestedNameSpecifier = getNestedNameSpecifier();
  if (!nestedNameSpecifier) return nullptr;

  auto symbol = nestedNameSpecifier->symbol;
  if (!symbol) return nullptr;

  if (auto alias = symbol_cast<TypeAliasSymbol>(symbol)) {
    if (auto classType = unqualified_cast<ClassType>(alias->type())) {
      symbol = classType->symbol();
    }
  }

  if (auto classSymbol = symbol_cast<ClassSymbol>(symbol))
    return classSymbol->resolvedDefinition();

  if (auto namespaceSymbol = symbol_cast<NamespaceSymbol>(symbol))
    return namespaceSymbol;

  return nullptr;
}

auto Decl::getReturnType(ScopeSymbol* currentScope) const -> const Type* {
  auto control = specs.control();

  auto name = getName();

  auto returnType = specs.type();
  if (!returnType) {
    if (name_cast<DestructorId>(name)) {
      returnType = control->getVoidType();
    } else if (auto castId = name_cast<ConversionFunctionId>(name)) {
      returnType = castId->type();
    } else if (auto id = name_cast<Identifier>(name)) {
      // For constructor templates, scope may be TemplateParametersSymbol.
      // Look through to find the enclosing class.
      auto classScope = currentScope;
      if (classScope && classScope->isTemplateParameters()) {
        classScope = classScope->parent();
      }
      if (id && classScope && classScope->isClass()) {
        bool isCtor = (id == classScope->name());
        if (!isCtor && classScope->name()) {
          if (auto typeName = name_cast<Identifier>(classScope->name())) {
            if (typeName->name() == id->name()) isCtor = true;
          }
        }
        if (isCtor) returnType = control->getVoidType();
      }
    }
  }

  return returnType;
}

}  // namespace cxx
