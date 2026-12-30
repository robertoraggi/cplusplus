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
#include <cxx/const_int.h>
#include <cxx/control.h>
#include <cxx/decl.h>
#include <cxx/decl_specs.h>
#include <cxx/dependent_types.h>
#include <cxx/memory_layout.h>
#include <cxx/name_lookup.h>
#include <cxx/names.h>
#include <cxx/reflection.h>
#include <cxx/substitution.h>
#include <cxx/symbols.h>
#include <cxx/translation_unit.h>
#include <cxx/type_traits.h>
#include <cxx/types.h>

namespace cxx {

struct DeclSpecs::Visitor {
  DeclSpecs& specs;

  [[nodiscard]] auto control() const -> Control* { return specs.control(); }

  void operator()(TypedefSpecifierAST* ast);
  void operator()(FriendSpecifierAST* ast);
  void operator()(ConstevalSpecifierAST* ast);
  void operator()(ConstinitSpecifierAST* ast);
  void operator()(ConstexprSpecifierAST* ast);
  void operator()(InlineSpecifierAST* ast);
  void operator()(NoreturnSpecifierAST* ast);
  void operator()(StaticSpecifierAST* ast);
  void operator()(ExternSpecifierAST* ast);
  void operator()(RegisterSpecifierAST* ast);
  void operator()(ThreadLocalSpecifierAST* ast);
  void operator()(ThreadSpecifierAST* ast);
  void operator()(MutableSpecifierAST* ast);
  void operator()(VirtualSpecifierAST* ast);
  void operator()(ExplicitSpecifierAST* ast);
  void operator()(AutoTypeSpecifierAST* ast);
  void operator()(VoidTypeSpecifierAST* ast);
  void operator()(SizeTypeSpecifierAST* ast);
  void operator()(SignTypeSpecifierAST* ast);
  void operator()(BuiltinTypeSpecifierAST* ast);
  void operator()(UnaryBuiltinTypeSpecifierAST* ast);
  void operator()(BinaryBuiltinTypeSpecifierAST* ast);
  void operator()(IntegralTypeSpecifierAST* ast);
  void operator()(FloatingPointTypeSpecifierAST* ast);
  void operator()(ComplexTypeSpecifierAST* ast);
  void operator()(NamedTypeSpecifierAST* ast);

  [[nodiscard]] auto templateTypeParameterSpecialization(
      NamedTypeSpecifierAST* ast) -> const Type*;
  void operator()(AtomicTypeSpecifierAST* ast);
  void operator()(BitIntTypeSpecifierAST* ast);
  void operator()(UnderlyingTypeSpecifierAST* ast);
  void operator()(PackIndexTypeSpecifierAST* ast);
  void operator()(ElaboratedTypeSpecifierAST* ast);
  void operator()(DecltypeAutoSpecifierAST* ast);
  void operator()(DecltypeSpecifierAST* ast);
  void operator()(PlaceholderTypeSpecifierAST* ast);
  void operator()(ConstQualifierAST* ast);
  void operator()(VolatileQualifierAST* ast);
  void operator()(RestrictQualifierAST* ast);
  void operator()(AtomicQualifierAST* ast);
  void operator()(OpaqueEnumSpecifierAST* ast);

  void operator()(EnumSpecifierAST* ast);
  void operator()(ClassSpecifierAST* ast);
  void operator()(TypenameSpecifierAST* ast);
  void operator()(SplicerTypeSpecifierAST* ast);
};

void DeclSpecs::Visitor::operator()(TypedefSpecifierAST* ast) {
  specs.isTypedef = true;
}

void DeclSpecs::Visitor::operator()(FriendSpecifierAST* ast) {
  specs.isFriend = true;
}

void DeclSpecs::Visitor::operator()(ConstevalSpecifierAST* ast) {
  specs.isConsteval = true;
}

void DeclSpecs::Visitor::operator()(ConstinitSpecifierAST* ast) {
  specs.isConstinit = true;
}

void DeclSpecs::Visitor::operator()(ConstexprSpecifierAST* ast) {
  specs.isConstexpr = true;
}

void DeclSpecs::Visitor::operator()(NoreturnSpecifierAST* ast) {
  specs.isNoreturn = true;
}

void DeclSpecs::Visitor::operator()(InlineSpecifierAST* ast) {
  specs.isInline = true;
}

void DeclSpecs::Visitor::operator()(StaticSpecifierAST* ast) {
  specs.isStatic = true;
}

void DeclSpecs::Visitor::operator()(ExternSpecifierAST* ast) {
  specs.isExtern = true;
}

void DeclSpecs::Visitor::operator()(RegisterSpecifierAST* ast) {
  specs.isRegister = true;
}

void DeclSpecs::Visitor::operator()(ThreadLocalSpecifierAST* ast) {
  specs.threadLocalKind = ThreadLocalKind::Cxx;
}

void DeclSpecs::Visitor::operator()(ThreadSpecifierAST* ast) {
  specs.threadLocalKind = ThreadLocalKind::Gnu;
}

void DeclSpecs::Visitor::operator()(MutableSpecifierAST* ast) {
  specs.isMutable = true;
}

void DeclSpecs::Visitor::operator()(VirtualSpecifierAST* ast) {
  specs.isVirtual = true;
}

void DeclSpecs::Visitor::operator()(ExplicitSpecifierAST* ast) {
  specs.explicitSpecifier = ast;
  if (!ast->expression) {
    specs.isExplicit = true;
    return;
  }
  if (isDependent(specs.unit_, ast->expression)) {
    specs.isExplicit = false;
    return;
  }
  auto interp = ASTInterpreter{specs.unit_};
  auto value = interp.evaluate(ast->expression);
  if (value.has_value()) {
    auto boolVal = interp.toBool(*value);
    specs.isExplicit = boolVal.value_or(true);
    return;
  }
  specs.isExplicit = true;
}

void DeclSpecs::Visitor::operator()(AutoTypeSpecifierAST* ast) {
  specs.typeSpecifier_ = ast;
  specs.type_ = control()->getAutoType();
  specs.isAuto = true;
}

void DeclSpecs::Visitor::operator()(VoidTypeSpecifierAST* ast) {
  specs.typeSpecifier_ = ast;
  specs.type_ = control()->getVoidType();
}

void DeclSpecs::Visitor::operator()(SizeTypeSpecifierAST* ast) {
  switch (ast->specifier) {
    case TokenKind::T_SHORT:
      specs.isShort = true;
      break;

    case TokenKind::T_LONG:
      if (specs.isLong)
        specs.isLongLong = true;
      else
        specs.isLong = true;
      break;

    default:
      break;
  }
}

void DeclSpecs::Visitor::operator()(SignTypeSpecifierAST* ast) {
  switch (ast->specifier) {
    case TokenKind::T_SIGNED:
      specs.isSigned = true;
      break;

    case TokenKind::T_UNSIGNED:
      specs.isUnsigned = true;
      break;

    default:
      break;
  }
}

void DeclSpecs::Visitor::operator()(BuiltinTypeSpecifierAST* ast) {
  specs.typeSpecifier_ = ast;

  switch (ast->specifier) {
    case TokenKind::T___BUILTIN_VA_LIST:
      specs.type_ = control()->getBuiltinVaListType();
      break;

    case TokenKind::T___BUILTIN_META_INFO:
      specs.type_ = control()->getBuiltinMetaInfoType();
      break;

#define SVE_TYPE_CASE(id, _)                                  \
  case TokenKind::T_##id:                                     \
    specs.type_ = control()->getSveType(SveTypeKind::T_##id); \
    break;
      FOR_EACH_SVE_TYPE(SVE_TYPE_CASE)
#undef SVE_TYPE_CASE

    default:
      break;
  }
}

void DeclSpecs::Visitor::operator()(UnaryBuiltinTypeSpecifierAST* ast) {
  specs.typeSpecifier_ = ast;
  if (!ast->typeId || !ast->typeId->type) return;
  if (isDependent(specs.translationUnit(), ast->typeId)) {
    specs.type_ = control()->getUnresolvedBuiltinType(
        specs.translationUnit(), ast->builtinKind, ast->typeId);
    return;
  }
  auto inputType = ast->typeId->type;
  switch (ast->builtinKind) {
    case UnaryBuiltinTypeKind::T___REMOVE_CV:
      specs.type_ = specs.translationUnit()->typeTraits().remove_cv(inputType);
      break;
    case UnaryBuiltinTypeKind::T___REMOVE_CONST:
      specs.type_ =
          specs.translationUnit()->typeTraits().remove_const(inputType);
      break;
    case UnaryBuiltinTypeKind::T___REMOVE_VOLATILE:
      specs.type_ =
          specs.translationUnit()->typeTraits().remove_volatile(inputType);
      break;
    case UnaryBuiltinTypeKind::T___REMOVE_CVREF:
      specs.type_ =
          specs.translationUnit()->typeTraits().remove_cvref(inputType);
      break;
    case UnaryBuiltinTypeKind::T___REMOVE_REFERENCE_T:
      specs.type_ =
          specs.translationUnit()->typeTraits().remove_reference(inputType);
      break;
    case UnaryBuiltinTypeKind::T___REMOVE_POINTER:
      specs.type_ =
          specs.translationUnit()->typeTraits().remove_pointer(inputType);
      break;
    case UnaryBuiltinTypeKind::T___REMOVE_EXTENT:
      specs.type_ =
          specs.translationUnit()->typeTraits().remove_extent(inputType);
      break;
    case UnaryBuiltinTypeKind::T___REMOVE_ALL_EXTENTS:
      specs.type_ =
          specs.translationUnit()->typeTraits().remove_all_extents(inputType);
      break;
    case UnaryBuiltinTypeKind::T___ADD_LVALUE_REFERENCE:
      specs.type_ =
          specs.translationUnit()->typeTraits().add_lvalue_reference(inputType);
      break;
    case UnaryBuiltinTypeKind::T___ADD_RVALUE_REFERENCE:
      specs.type_ =
          specs.translationUnit()->typeTraits().add_rvalue_reference(inputType);
      break;
    case UnaryBuiltinTypeKind::T___ADD_POINTER:
      specs.type_ =
          specs.translationUnit()->typeTraits().add_pointer(inputType);
      break;
    case UnaryBuiltinTypeKind::T___DECAY:
      specs.type_ = specs.translationUnit()->typeTraits().decay(inputType);
      break;
    case UnaryBuiltinTypeKind::T___MAKE_SIGNED:
      specs.type_ =
          specs.translationUnit()->typeTraits().make_signed(inputType);
      break;
    case UnaryBuiltinTypeKind::T___MAKE_UNSIGNED:
      specs.type_ =
          specs.translationUnit()->typeTraits().make_unsigned(inputType);
      break;
    case UnaryBuiltinTypeKind::T___REMOVE_RESTRICT:
      specs.type_ = inputType;
      break;
    default:
      break;
  }
}

void DeclSpecs::Visitor::operator()(BinaryBuiltinTypeSpecifierAST* ast) {
  specs.typeSpecifier_ = ast;
}

void DeclSpecs::Visitor::operator()(IntegralTypeSpecifierAST* ast) {
  specs.typeSpecifier_ = ast;
  switch (ast->specifier) {
    case TokenKind::T_CHAR:
      specs.type_ = control()->getCharType();
      break;

    case TokenKind::T_CHAR8_T:
      specs.type_ = control()->getChar8Type();
      break;

    case TokenKind::T_CHAR16_T:
      specs.type_ = control()->getChar16Type();
      break;

    case TokenKind::T_CHAR32_T:
      specs.type_ = control()->getChar32Type();
      break;

    case TokenKind::T_WCHAR_T:
      specs.type_ = control()->getWideCharType();
      break;

    case TokenKind::T_BOOL:
      specs.type_ = control()->getBoolType();
      break;

    case TokenKind::T_INT:
      specs.type_ = control()->getIntType();
      break;

    case TokenKind::T___INT64:
      specs.type_ = control()->getLongLongIntType();
      break;

    case TokenKind::T___INT128_T:
    case TokenKind::T___INT128:
      specs.type_ = control()->getInt128Type();
      break;

    case TokenKind::T___UINT128_T:
      specs.type_ = control()->getUnsignedInt128Type();
      break;

    default:
      break;
  }
}

void DeclSpecs::Visitor::operator()(FloatingPointTypeSpecifierAST* ast) {
  specs.typeSpecifier_ = ast;
  switch (ast->specifier) {
    case TokenKind::T_FLOAT:
      specs.type_ = control()->getFloatType();
      break;

    case TokenKind::T_DOUBLE:
      specs.type_ = control()->getDoubleType();
      break;

    case TokenKind::T_LONG:
      specs.type_ = control()->getLongDoubleType();
      break;

    case TokenKind::T___FP16:
      specs.type_ = control()->getHalfType();
      break;

    case TokenKind::T__FLOAT16:
      specs.type_ = control()->getFloat16Type();
      break;

    case TokenKind::T___FLOAT80:
      break;

    case TokenKind::T___FLOAT128:
      specs.type_ = control()->getFloat128Type();
      break;

    default:
      break;
  }
}

void DeclSpecs::Visitor::operator()(ComplexTypeSpecifierAST* ast) {
  specs.complexTypeSpecifier = ast;
}

void DeclSpecs::Visitor::operator()(NamedTypeSpecifierAST* ast) {
  specs.typeSpecifier_ = ast;

  if (auto type = templateTypeParameterSpecialization(ast)) {
    specs.type_ = type;
  } else if (ast->symbol) {
    specs.type_ = ast->symbol->type();
  } else {
    specs.type_ = control()->getUnresolvedNameType(
        specs.translationUnit(), ast->nestedNameSpecifier, ast->unqualifiedId);
  }
}

auto DeclSpecs::Visitor::templateTypeParameterSpecialization(
    NamedTypeSpecifierAST* ast) -> const Type* {
  auto templateParameter =
      symbol_cast<TemplateTypeParameterSymbol>(ast->symbol);
  if (!templateParameter) return nullptr;
  auto templateId = ast_cast<SimpleTemplateIdAST>(ast->unqualifiedId);
  if (!templateId) return nullptr;
  auto unit = specs.translationUnit();
  auto templateArguments = Substitution::writtenTemplateArguments(
      unit, TemplateArguments{unit}.complete(templateParameter,
                                             templateId->templateArgumentList));
  if (!templateArguments) return nullptr;
  return control()->getTemplateTypeParameterSpecializationType(
      specs.translationUnit(),
      type_cast<TemplateTypeParameterType>(templateParameter->type()),
      std::move(*templateArguments));
}

void DeclSpecs::Visitor::operator()(AtomicTypeSpecifierAST* ast) {
  specs.typeSpecifier_ = ast;
  if (!ast->typeId) return;
  specs.type_ = specs.makeAtomicType(ast->typeId->type, ast->atomicLoc);
}

void DeclSpecs::Visitor::operator()(BitIntTypeSpecifierAST* ast) {
  specs.typeSpecifier_ = ast;
  if (ast->bitCount > 0) {
    specs.type_ = control()->getBitIntType(ast->bitCount);
  } else if (ast->sizeExpression &&
             isDependent(specs.translationUnit(), ast->sizeExpression)) {
    specs.type_ = control()->getUnresolvedBitIntType(
        specs.translationUnit(), ast->sizeExpression, false);
  } else if (ast->sizeExpression) {
    auto interp = ASTInterpreter{specs.translationUnit()};
    if (auto value = interp.evaluate(ast->sizeExpression)) {
      if (auto v = std::get_if<ConstInt>(&*value)) {
        ast->bitCount = static_cast<int>(v->toIntMax());
      }
    }
    specs.type_ = control()->getBitIntType(ast->bitCount);
  }
}

void DeclSpecs::Visitor::operator()(UnderlyingTypeSpecifierAST* ast) {
  specs.typeSpecifier_ = ast;

  if (!ast->typeId) return;
  const auto& traits = specs.translationUnit()->typeTraits();
  const auto type = ast->typeId->type;
  if (traits.is_enum(type)) {
    const auto underlying = traits.underlying_type(type);
    specs.type_ = traits.is_enum(underlying) ? nullptr : underlying;
    return;
  }
  specs.type_ = control()->getUnresolvedUnderlyingType(specs.translationUnit(),
                                                       ast->typeId);
}

auto computed_specifier_type(TranslationUnit* unit, SpecifierAST* specifier)
    -> const Type* {
  if (!specifier) return nullptr;
  DeclSpecs specs{unit};
  specs.accept(specifier);
  specs.finish();
  return specs.type();
}

void DeclSpecs::Visitor::operator()(PackIndexTypeSpecifierAST* ast) {
  specs.typeSpecifier_ = ast;
  auto pack = ast->packSpecifier ? ast->packSpecifier->symbol : nullptr;
  if (!pack) return;
  specs.type_ = control()->getUnresolvedPackIndexType(
      specs.translationUnit(), pack->type(), ast->indexExpression);
}

void DeclSpecs::Visitor::operator()(ElaboratedTypeSpecifierAST* ast) {
  specs.typeSpecifier_ = ast;

  if (ast->symbol) {
    specs.type_ = ast->symbol->type();
    return;
  }

  if (!isDependent(specs.translationUnit(), ast->nestedNameSpecifier)) return;

  specs.type_ = control()->getUnresolvedNameType(
      specs.translationUnit(), ast->nestedNameSpecifier, ast->unqualifiedId);
}

void DeclSpecs::Visitor::operator()(DecltypeAutoSpecifierAST* ast) {
  specs.typeSpecifier_ = ast;
  specs.type_ = control()->getDecltypeAutoType();
  specs.isDecltypeAuto = true;
}

void DeclSpecs::Visitor::operator()(DecltypeSpecifierAST* ast) {
  specs.typeSpecifier_ = ast;
  specs.type_ = ast->type;
}

void DeclSpecs::Visitor::operator()(PlaceholderTypeSpecifierAST* ast) {
  if (ast->specifier) visit(*this, ast->specifier);
  specs.typeSpecifier_ = ast;
}

void DeclSpecs::Visitor::operator()(ConstQualifierAST* ast) {
  specs.isConst = true;
}

void DeclSpecs::Visitor::operator()(VolatileQualifierAST* ast) {
  specs.isVolatile = true;
}

void DeclSpecs::Visitor::operator()(RestrictQualifierAST* ast) {
  specs.isRestrict = true;
}

void DeclSpecs::Visitor::operator()(AtomicQualifierAST* ast) {
  specs.atomicQualifier = ast;
}

void DeclSpecs::Visitor::operator()(OpaqueEnumSpecifierAST* ast) {
  specs.typeSpecifier_ = ast;
  if (auto symbol = ast->declaration->symbol) specs.type_ = symbol->type();
}

void DeclSpecs::Visitor::operator()(EnumSpecifierAST* ast) {
  specs.typeSpecifier_ = ast;
  if (ast->symbol) specs.type_ = ast->symbol->type();
}

void DeclSpecs::Visitor::operator()(ClassSpecifierAST* ast) {
  specs.typeSpecifier_ = ast;
  if (ast->symbol) specs.type_ = ast->symbol->type();
}

void DeclSpecs::Visitor::operator()(TypenameSpecifierAST* ast) {
  specs.typeSpecifier_ = ast;

  if (ast->symbol) {
    specs.type_ = ast->symbol->type();
    return;
  }

  specs.type_ = control()->getUnresolvedNameType(
      specs.translationUnit(), ast->nestedNameSpecifier, ast->unqualifiedId);
}

void DeclSpecs::Visitor::operator()(SplicerTypeSpecifierAST* ast) {
  specs.typeSpecifier_ = ast;

  auto interp = ASTInterpreter{specs.translationUnit()};
  auto value = interp.evaluate(ast->splicer->expression);
  if (!value.has_value()) return;

  auto metaPtr = std::get_if<std::shared_ptr<Meta>>(&*value);
  if (!metaPtr) return;

  auto meta = *metaPtr;

  specs.type_ = Reflection::type(*meta);
}

DeclSpecs::DeclSpecs(TranslationUnit* unit) : unit_(unit) {}

auto DeclSpecs::translationUnit() const -> TranslationUnit* { return unit_; }

auto DeclSpecs::control() const -> Control* {
  return translationUnit()->control();
}

void DeclSpecs::accept(SpecifierAST* specifier) {
  if (!specifier) return;
  visit(Visitor{*this}, specifier);
}

auto DeclSpecs::type() const -> const Type* {
  if (!finished_) {
    cxx_runtime_error("DeclSpecs::finish() not called");
  }

  return type_;
}

void DeclSpecs::setType(const Type* type) { type_ = type; }

void DeclSpecs::finish() {
  if (finished_) {
    cxx_runtime_error("DeclSpecs::finish() called twice");
  }

  finished_ = true;
  if (!type_ || type_ == control()->getIntType()) {
    if (isLongLong && isUnsigned)
      type_ = control()->getUnsignedLongLongIntType();
    else if (isLongLong)
      type_ = control()->getLongLongIntType();
    else if (isLong && isUnsigned)
      type_ = control()->getUnsignedLongIntType();
    else if (isLong)
      type_ = control()->getLongIntType();
    else if (isShort && isUnsigned)
      type_ = control()->getUnsignedShortIntType();
    else if (isShort)
      type_ = control()->getShortIntType();
    else if (isUnsigned)
      type_ = control()->getUnsignedIntType();
    else if (isSigned)
      type_ = control()->getIntType();
  }

  if (type_ == control()->getInt128Type() && isUnsigned) {
    type_ = control()->getUnsignedInt128Type();
  }

  if (!type_ && complexTypeSpecifier) {
    translationUnit()->warning(
        complexTypeSpecifier->complexLoc,
        "plain '_Complex' requires a type specifier; assuming '_Complex "
        "double'");
    type_ = control()->getDoubleType();
  }

  if (!type_) {
    return;
  }

  if (type_ == control()->getDoubleType() && isLong)
    type_ = control()->getLongDoubleType();

  if (isSigned && type_ == control()->getCharType())
    type_ = control()->getSignedCharType();

  if (isUnsigned) {
    switch (type_->kind()) {
      case TypeKind::kChar:
        type_ = control()->getUnsignedCharType();
        break;
      case TypeKind::kShortInt:
        type_ = control()->getUnsignedShortIntType();
        break;
      case TypeKind::kInt:
        type_ = control()->getUnsignedIntType();
        break;
      case TypeKind::kLongInt:
        type_ = control()->getUnsignedLongIntType();
        break;
      case TypeKind::kLongLongInt:
        type_ = control()->getUnsignedLongLongIntType();
        break;
      case TypeKind::kChar8:
        type_ = control()->getUnsignedCharType();
        break;
      case TypeKind::kChar16:
        type_ = control()->getUnsignedShortIntType();
        break;
      case TypeKind::kChar32:
        type_ = control()->getUnsignedIntType();
        break;
      case TypeKind::kWideChar:
        type_ = control()->getUnsignedIntType();
        break;
      case TypeKind::kBitInt: {
        auto bitIntType = type_cast<BitIntType>(type_);
        type_ = control()->getUnsignedBitIntType(bitIntType->numBits());
        break;
      }
      case TypeKind::kUnresolvedBitInt: {
        auto ubt = type_cast<UnresolvedBitIntType>(type_);
        type_ = control()->getUnresolvedBitIntType(translationUnit(),
                                                   ubt->sizeExpression(), true);
        break;
      }
      default:
        break;
    }
  }

  if (auto bitIntSpec = ast_cast<BitIntTypeSpecifierAST>(typeSpecifier_);
      bitIntSpec &&
      !(bitIntSpec->sizeExpression &&
        isDependent(translationUnit(), bitIntSpec->sizeExpression))) {
    const int bits = bitIntSpec->bitCount;
    if (isUnsigned) {
      if (bits < 0 || bits > 128) {
        translationUnit()->error(
            bitIntSpec->bitintLoc,
            "unsigned _BitInt of bit sizes greater than 128 not supported");
        type_ = control()->getUnsignedBitIntType(1);
      } else if (bits < 1) {
        translationUnit()->error(
            bitIntSpec->bitintLoc,
            "unsigned _BitInt must have a bit size of at least 1");
        type_ = control()->getUnsignedBitIntType(1);
      }
    } else {
      if (bits < 0 || bits > 128) {
        translationUnit()->error(
            bitIntSpec->bitintLoc,
            "signed _BitInt of bit sizes greater than 128 not supported");
        type_ = control()->getBitIntType(2);
      } else if (bits < 2) {
        translationUnit()->error(
            bitIntSpec->bitintLoc,
            "signed _BitInt must have a bit size of at least 2");
        type_ = control()->getBitIntType(2);
      }
    }
  }

  if (complexTypeSpecifier) type_ = makeComplexType(type_);

  rejectAlignmentSpecifiers(translationUnit(), typeAttributeList, "a type");

  type_ =
      applyTypeAttributes(translationUnit(), attributeList, type_,
                          typeSpecifier_ ? typeSpecifier_->firstSourceLocation()
                                         : SourceLocation{});

  if (atomicQualifier)
    type_ = makeAtomicType(type_, atomicQualifier->atomicLoc);
  if (isConst) type_ = translationUnit()->typeTraits().add_const(type_);
  if (isVolatile) type_ = translationUnit()->typeTraits().add_volatile(type_);
}

auto DeclSpecs::makeAtomicType(const Type* type, SourceLocation location) const
    -> const Type* {
  const auto traits = translationUnit()->typeTraits();

  std::string_view rejected;

  if (traits.is_array(type))
    rejected = "array";
  else if (traits.is_function(type))
    rejected = "function";
  else if (traits.is_reference(type))
    rejected = "reference";
  else if (traits.is_atomic(type))
    rejected = "atomic";
  else if (traits.is_const(type) || traits.is_volatile(type))
    rejected = "qualified";

  if (rejected.empty()) return traits.add_atomic(type);

  translationUnit()->error(
      location, std::format("_Atomic cannot be applied to {} type '{}'",
                            rejected, to_diag_string(type)));

  if (rejected == "qualified") return traits.add_atomic(traits.remove_cv(type));
  return type;
}

auto DeclSpecs::makeComplexType(const Type* type) const -> const Type* {
  const auto traits = translationUnit()->typeTraits();

  const auto isValidElementType =
      traits.is_floating_point(type) ||
      (traits.is_integral(type) && type != control()->getBoolType() &&
       !type_cast<BitIntType>(type) && !type_cast<UnsignedBitIntType>(type));

  if (!isValidElementType) {
    translationUnit()->error(
        complexTypeSpecifier->complexLoc,
        std::format("'_Complex {}' is invalid", to_diag_string(type)));
    return type;
  }

  return control()->getComplexType(type);
}

auto DeclSpecs::isTreatedAsExtern() const -> bool {
  return isExtern || isDirectlyInLinkageSpecification;
}

auto DeclSpecs::hasTypeOrSizeSpecifier() const -> bool {
  if (hasTypeSpecifier()) return true;
  if (isShort || isLong) return true;
  if (isSigned || isUnsigned) return true;
  if (complexTypeSpecifier) return true;
  return false;
}

auto DeclSpecs::hasTypeSpecifier() const -> bool {
  if (typeSpecifier_) return true;
  return false;
}

auto DeclSpecs::typeSpecifier() const -> SpecifierAST* {
  return typeSpecifier_;
}

void DeclSpecs::setTypeSpecifier(SpecifierAST* specifier) {
  typeSpecifier_ = specifier;
}

auto DeclSpecs::hasClassOrElaboratedTypeSpecifier() const -> bool {
  if (!typeSpecifier_) return false;
  switch (typeSpecifier_->kind()) {
    case ASTKind::ClassSpecifier:
    case ASTKind::EnumSpecifier:
    case ASTKind::OpaqueEnumSpecifier:
    case ASTKind::ElaboratedTypeSpecifier:
    case ASTKind::TypenameSpecifier:
      return true;
    default:
      return false;
  }
}

auto DeclSpecs::hasPlaceholderTypeSpecifier() const -> bool {
  if (!typeSpecifier_) return false;
  switch (typeSpecifier_->kind()) {
    case ASTKind::AutoTypeSpecifier:
    case ASTKind::DecltypeAutoSpecifier:
    case ASTKind::PlaceholderTypeSpecifier:
    case ASTKind::DecltypeSpecifier:
      return true;
    default:
      return false;
  }
}
}  // namespace cxx
