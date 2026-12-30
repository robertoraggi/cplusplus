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
#include <cxx/binder.h>
#include <cxx/class_value_abi.h>
#include <cxx/codegen/codegen.h>
#include <cxx/const_value.h>
#include <cxx/control.h>
#include <cxx/decl.h>
#include <cxx/device_profile_limits.h>
#include <cxx/external_name_encoder.h>
#include <cxx/literals.h>
#include <cxx/memory_layout.h>
#include <cxx/names.h>
#include <cxx/reflection.h>
#include <cxx/symbols.h>
#include <cxx/translation_unit.h>
#include <cxx/type_checker.h>
#include <cxx/type_traits.h>
#include <cxx/types.h>
#include <cxx/util.h>
#include <cxx/views/symbols.h>

#include <algorithm>
#include <bit>
#include <filesystem>
#include <format>
#include <limits>
#include <map>
#include <ranges>

namespace cxx {
namespace {
[[nodiscard]] auto invocationIdKind(KernelInvocationIdKind kind)
    -> ir::KernelInvocationIdKind {
  switch (kind) {
    case KernelInvocationIdKind::kGlobal:
      return ir::KernelInvocationIdKind::Global;
    case KernelInvocationIdKind::kLocal:
      return ir::KernelInvocationIdKind::Local;
    case KernelInvocationIdKind::kWorkgroup:
      return ir::KernelInvocationIdKind::Workgroup;
  }
  return ir::KernelInvocationIdKind::Global;
}

[[nodiscard]] auto kernelBufferInfo(const TypeTraits& traits,
                                    ParameterSymbol* parameter,
                                    std::uint32_t index,
                                    const KernelBufferBinding& binding)
    -> ir::KernelBufferInfo {
  auto type = parameter->type();
  auto isUniform = traits.is_reference(type);
  auto object =
      isUniform ? traits.remove_reference(type) : traits.get_element_type(type);
  auto scalar = object;
  if (auto vector = type_cast<VectorType>(unqualified_type(object)))
    scalar = vector->elementType();
  auto name = name_cast<Identifier>(parameter->name());
  return {
      .parameter = index,
      .name = name ? name->name() : std::string_view{},
      .binding = binding.binding,
      .kind = isUniform ? ir::KernelBufferKind::Uniform
                        : ir::KernelBufferKind::Storage,
      .readOnly = traits.is_const(object) ||
                  address_space(object) == kConstantAddressSpace,
      .unsignedElements = traits.is_unsigned(scalar),
  };
}

[[nodiscard]] auto sectionNameOf(Symbol* symbol) -> std::string_view {
  auto section = attributeArgument(symbol->canonical()->attributes(),
                                   AttributeKind::kSection);
  return section ? std::string_view{section->name()} : std::string_view{};
}

[[nodiscard]] auto anonymousMemberObjectOf(ClassSymbol* classSymbol,
                                           FieldSymbol* field) -> FieldSymbol* {
  ClassSymbol* outermost = nullptr;
  for (auto scope = field->parent(); scope && scope != classSymbol;
       scope = scope->parent()) {
    if (auto anonymous = symbol_cast<ClassSymbol>(scope)) outermost = anonymous;
  }
  if (!outermost) return nullptr;
  for (auto object : views::members(classSymbol) | views::non_static_fields) {
    if (anonymous_member_class(object) == outermost) return object;
  }
  return nullptr;
}

[[nodiscard]] auto directMembersOf(ClassSymbol* classSymbol,
                                   const ConstObject::Members& members)
    -> ConstObject::Members {
  ConstObject::Members direct;
  std::vector<std::pair<FieldSymbol*, ConstObject::Members>> anonymousObjects;
  for (const auto& member : members) {
    auto field = symbol_cast<FieldSymbol>(const_cast<Symbol*>(member.symbol));
    auto object = field ? anonymousMemberObjectOf(classSymbol, field) : nullptr;
    if (!object) {
      direct.push_back(member);
      continue;
    }
    auto it = std::ranges::find(anonymousObjects, object,
                                &decltype(anonymousObjects)::value_type::first);
    if (it == anonymousObjects.end()) {
      direct.push_back({object, {}});
      it = anonymousObjects.insert(anonymousObjects.end(), {object, {}});
    }
    it->second.push_back(member);
  }
  for (auto& [object, objectMembers] : anonymousObjects) {
    auto slot = std::ranges::find(direct, object, &ConstObject::Member::symbol);
    slot->value =
        std::make_shared<ConstObject>(object->type(), std::move(objectMembers));
  }
  return direct;
}

void packBitField(std::vector<std::uint8_t>& storage, std::uintmax_t bits,
                  const ClassLayout::MemberInfo& info) {
  const auto width = std::min<std::uint32_t>(
      info.bitWidth, std::numeric_limits<std::uintmax_t>::digits);
  for (std::uint32_t bit = 0; bit < width; ++bit) {
    if (!((bits >> bit) & 1)) continue;
    const auto position = info.bitOffset + bit;
    if (position / 8 >= storage.size()) break;
    storage[position / 8] |= static_cast<std::uint8_t>(1u << (position % 8));
  }
}
}  // namespace

namespace {
[[nodiscard]] auto structorPrincipalOrSelf(FunctionSymbol* function)
    -> FunctionSymbol* {
  if (!function) return nullptr;
  if (auto principal = function->structorPrincipal()) return principal;
  return function;
}
}  // namespace

auto ir::Emitter::enclosingLocation() const -> SourceLocation {
  for (auto expression : std::views::reverse(expressions_))
    if (auto location = expression->firstSourceLocation()) return location;
  return {};
}

auto Codegen::hasVagueFunctionEmission(FunctionSymbol* function) const -> bool {
  if (!function) return false;
  function = structorPrincipalOrSelf(function);
  if (is_inline_or_templated(function)) return true;
  if (!function->isSpecialization()) function = function->canonical();
  if (function->isDefaulted()) return true;
  return hasVagueFunctionEmission(function->enclosingFunction());
}

auto Codegen::hasVagueEmission(Symbol* symbol) const -> bool {
  if (!symbol) return false;
  if (auto variable = symbol_cast<VariableSymbol>(symbol);
      variable && variable->isTemplateParameterObject())
    return true;
  if (auto function = symbol_cast<FunctionSymbol>(symbol))
    return hasVagueFunctionEmission(function);
  if (auto function = symbol->enclosingFunction())
    return hasVagueFunctionEmission(function);
  return is_inline_or_templated_variable(symbol);
}

auto Codegen::isDeclaredWithTranslationUnitLocalType(Symbol* symbol) const
    -> bool {
  if (auto enclosingClass = symbol_cast<ClassSymbol>(symbol->parent());
      enclosingClass &&
      traits.is_translation_unit_local(enclosingClass->type()))
    return true;

  struct DeclaredTypeVisitor {
    const TypeTraits& traits;

    [[nodiscard]] auto operator()(FunctionSymbol* function) const -> bool {
      if (traits.has_c_language_linkage(function)) return false;
      auto functionType = type_cast<FunctionType>(function->type());
      if (!functionType) return false;
      if (function->placeholderDeduction() != PlaceholderDeduction::kDeduced &&
          traits.is_translation_unit_local(functionType->returnType()))
        return true;
      return std::ranges::any_of(
          functionType->parameterTypes(), [this](const Type* parameterType) {
            return traits.is_translation_unit_local(parameterType);
          });
    }

    [[nodiscard]] auto operator()(VariableSymbol* variable) const -> bool {
      if (traits.has_c_language_linkage(variable)) return false;
      if (is_block_variable(variable)) return false;
      return traits.is_translation_unit_local(variable->type());
    }

    [[nodiscard]] auto operator()(FieldSymbol* field) const -> bool {
      if (!field->isStatic()) return false;
      return traits.is_translation_unit_local(field->type());
    }

    [[nodiscard]] auto operator()(Symbol*) const -> bool { return false; }
  };

  return visit(DeclaredTypeVisitor{traits}, symbol);
}

auto Codegen::hasInternalLinkage(Symbol* symbol) const -> bool {
  if (!symbol) return false;
  if (isMaterializedTemporary(symbol)) return true;
  if (traits.is_translation_unit_local(symbol)) return true;
  if (isDeclaredWithTranslationUnitLocalType(symbol)) return true;

  auto enclosingFunction = symbol->enclosingFunction();
  if (!enclosingFunction) return false;

  if (hasInternalLinkage(enclosingFunction)) return true;
  return !hasVagueFunctionEmission(enclosingFunction);
}

namespace {
struct ExplicitInstantiationDefinitionQuery {
  TranslationUnit* unit;

  [[nodiscard]] auto operator()(FunctionSymbol* function) const -> bool {
    return unit->isExplicitInstantiationDefinition(
        structorPrincipalOrSelf(function));
  }

  [[nodiscard]] auto operator()(Symbol* variable) const -> bool {
    return unit->isExplicitInstantiationDefinition(variable);
  }
};
}  // namespace

auto Codegen::isExplicitInstantiationDefinition(Symbol* symbol) const -> bool {
  if (!symbol) return false;
  return visit(ExplicitInstantiationDefinitionQuery{unit_}, symbol);
}

auto Codegen::declaresExternalVariable(VariableSymbol* variable,
                                       ir::Linkage linkage) const -> bool {
  if (linkage == ir::Linkage::AvailableExternally) return false;
  if (is_explicit_instantiation_declaration_only(unit_, variable)) return true;
  return !Binder::declaresVariableDefinition(
      variable->canonical()->resolvedDefinition());
}

auto Codegen::symbolLinkage(Symbol* symbol) const -> ir::Linkage {
  if (hasInternalLinkage(symbol)) return ir::Linkage::Internal;
  if (symbol && symbol->isWeak()) return ir::Linkage::Weak;
  if (isExplicitInstantiationDefinition(symbol)) return ir::Linkage::WeakODR;
  if (is_explicit_instantiation_declaration_only(unit_, symbol)) {
    if (traits.is_usable_in_constant_expressions(symbol))
      return ir::Linkage::AvailableExternally;
    return ir::Linkage::External;
  }
  if (options_.runsAlwaysInliner && hasInlineOnlyDefinition(symbol))
    return ir::Linkage::AvailableExternally;
  if (hasVagueEmission(symbol)) return ir::Linkage::LinkOnceODR;
  if (traits.is_constexpr_static_data_member_redeclaration(symbol))
    return ir::Linkage::WeakODR;
  return ir::Linkage::External;
}

auto Codegen::hasDiscardableLinkage(Symbol* symbol) const -> bool {
  auto linkage = symbolLinkage(symbol);
  return linkage == ir::Linkage::Internal ||
         linkage == ir::Linkage::LinkOnceODR;
}

auto Codegen::emitsOnlyWhenReferenced(
    Symbol* variable, const std::optional<ConstValue>& constantValue) -> bool {
  if (!constantValue || variable->isUsed()) return false;
  if (!hasDiscardableLinkage(variable)) return false;
  auto type = traits.remove_cv(variable->type());
  auto destructor = objectDestructor(type);
  return !destructor || traits.has_trivial_destructor(type);
}

auto Codegen::hasInlineOnlyDefinition(Symbol* symbol) const -> bool {
  auto function = symbol_cast<FunctionSymbol>(symbol);
  if (!function || !function->isAlwaysInline()) return false;
  return is_explicit_instantiation_declaration_only(
      unit_, structorPrincipalOrSelf(function));
}

Codegen::Codegen(ir::Emitter& emitter, TranslationUnit* unit, Options options)
    : emitter_(emitter),
      unit_(unit),
      traits(unit),
      options_(std::move(options)),
      debugInfo_(options_.debugInfo) {
  const auto triple = unit->control()->memoryLayout()->triple();
  const auto arch = triple.substr(0, triple.find('-'));
  isWasmTarget_ = arch == "wasm32" || arch == "wasm64";
}

Codegen::~Codegen() {}

auto Codegen::control() const -> Control* { return unit_->control(); }

auto Codegen::getAlignment(const Type* type) -> uint64_t {
  return control()->memoryLayout()->alignmentOf(type).value_or(1);
}

auto Codegen::getAlignment(VariableSymbol* var) -> uint64_t {
  return variableAlignment(var->type(), var->explicitAlignment());
}

auto Codegen::getAlignment(FieldSymbol* field) -> uint64_t {
  return variableAlignment(field->type(), field->explicitAlignment());
}

auto Codegen::variableAlignment(const Type* type, int explicitAlignment)
    -> uint64_t {
  if (explicitAlignment > 0) return static_cast<uint64_t>(explicitAlignment);
  return control()->memoryLayout()->variableAlignmentOf(type).value_or(1);
}

namespace {

[[nodiscard]] auto isVagueLinkage(ir::Linkage linkage) -> bool {
  return linkage == ir::Linkage::LinkOnceODR || linkage == ir::Linkage::WeakODR;
}

[[nodiscard]] auto initializingConstructor(TypeTraits& traits,
                                           ExpressionAST* initializer,
                                           FunctionSymbol* constructor)
    -> FunctionSymbol* {
  if (initializer || !constructor) return constructor;
  if (traits.is_trivial_special_member(constructor)) return nullptr;
  return constructor;
}

[[nodiscard]] auto isReadOnlyStorage(TypeTraits& traits, const Type* type,
                                     bool isConstantInitialized) -> bool {
  if (!isConstantInitialized) return false;
  if (traits.is_reference(type)) return true;
  if (!traits.is_const(type)) return false;
  if (traits.has_mutable_subobject(type)) return false;
  return traits.has_trivial_destructor(type);
}

[[nodiscard]] auto alignmentAtOffset(uint64_t alignment, uint64_t offset)
    -> uint64_t {
  if (offset == 0) return alignment;
  return std::min(alignment, offset & (~offset + 1));
}

[[nodiscard]] auto functionInlineKind(FunctionSymbol* function)
    -> ir::InlineKind {
  if (function->isNoInline()) return ir::InlineKind::NoInline;
  if (function->isAlwaysInline()) return ir::InlineKind::AlwaysInline;
  if (function->isInline()) return ir::InlineKind::InlineHint;
  return ir::InlineKind::Default;
}

}  // namespace

auto Codegen::lvalueAlignment(ExpressionAST* expression) -> uint64_t {
  expression = stripParentheses(expression);

  if (auto member = ast_cast<MemberExpressionAST>(expression))
    return memberAlignment(member);

  if (auto subscript = ast_cast<SubscriptExpressionAST>(expression))
    return elementAlignment(subscript);

  if (ast_cast<TargetExpressionAST>(expression) && targetExpression_)
    return lvalueAlignment(targetExpression_);

  if (auto id = ast_cast<IdExpressionAST>(expression)) {
    if (auto variable = objectVariable(id->symbol))
      return getAlignment(variable);
    if (auto field = symbol_cast<FieldSymbol>(id->symbol);
        field && field->isStatic() && !traits.is_reference(field->type()))
      return getAlignment(field);
  }

  return getAlignment(expression->type);
}

auto Codegen::lvalueAccess(ExpressionAST* expression) -> ir::Access {
  return objectAccess(expression->type, lvalueAlignment(expression));
}

auto Codegen::objectAccess(const Type* type, std::uint64_t alignment)
    -> ir::Access {
  auto isVolatile = traits.is_volatile(type) &&
                    !traits.is_class_or_union(traits.remove_cv(type));
  return ir::Access{.alignment = alignment, .isVolatile = isVolatile};
}

auto Codegen::objectVariable(Symbol* symbol) -> VariableSymbol* {
  auto variable = symbol_cast<VariableSymbol>(symbol);
  if (!variable || traits.is_reference(variable->type())) return nullptr;
  return variable;
}

auto Codegen::memberAlignment(MemberExpressionAST* member) -> uint64_t {
  if (auto variable = objectVariable(member->symbol))
    return getAlignment(variable);

  auto field = symbol_cast<FieldSymbol>(member->symbol);
  if (!field || traits.is_reference(field->type()))
    return getAlignment(member->type);
  if (field->isStatic()) return getAlignment(field);

  auto baseAlignment = getAlignment(member->type);
  if (member->accessOp == TokenKind::T_MINUS_GREATER) {
    auto pointer =
        type_cast<PointerType>(traits.remove_cv(member->baseExpression->type));
    if (!pointer) return baseAlignment;
    baseAlignment = getAlignment(pointer->elementType());
  } else {
    baseAlignment = lvalueAlignment(member->baseExpression);
  }

  return fieldAlignment(field, baseAlignment);
}

auto Codegen::fieldAlignment(FieldSymbol* field, uint64_t objectAlignment)
    -> uint64_t {
  if (auto owner = symbol_cast<ClassSymbol>(field->parent()))
    objectAlignment = std::min(objectAlignment, getAlignment(owner->type()));
  return alignmentAtOffset(objectAlignment,
                           static_cast<uint64_t>(field->localOffset()));
}

auto Codegen::addressAlignment(ir::ValueRef address, const Type* type)
    -> uint64_t {
  const auto alignment = getAlignment(type);
  auto recorded = underalignedAddresses_.find(address);
  if (recorded == underalignedAddresses_.end()) return alignment;
  return std::min(alignment, recorded->second);
}

void Codegen::recordSubobjectAddress(ir::ValueRef address, const Type* type,
                                     ir::ValueRef object,
                                     const Type* objectType, uint64_t offset) {
  if (!address) return;
  const auto alignment =
      alignmentAtOffset(addressAlignment(object, objectType), offset);
  if (alignment < getAlignment(type))
    underalignedAddresses_.insert_or_assign(address, alignment);
}

auto Codegen::elementAlignment(SubscriptExpressionAST* subscript) -> uint64_t {
  auto base = stripParentheses(subscript->baseExpression);
  if (auto decay = ast_cast<ImplicitCastExpressionAST>(base);
      decay && decay->castKind == ImplicitCastKind::kArrayToPointerConversion)
    base = decay->expression;

  if (!traits.is_array(traits.remove_cv(base->type)))
    return getAlignment(subscript->type);

  auto elementSize =
      control()->memoryLayout()->sizeOf(subscript->type).value_or(1);
  return alignmentAtOffset(lvalueAlignment(base), elementSize);
}

auto Codegen::pointerSize() const -> std::int64_t {
  return static_cast<std::int64_t>(control()->memoryLayout()->sizeOfPointer());
}

auto Codegen::pointerSizedIntType() -> ir::TypeRef {
  return emitter_.integerType(static_cast<unsigned>(pointerSize() * 8));
}

auto Codegen::currentBlockMightHaveTerminator() -> bool {
  auto block = emitter_.insertionBlock();
  if (!block) {
    cxx_runtime_error("current block is null");
  }
  return emitter_.hasTerminator(block);
}

auto Codegen::newBlock() -> ir::BlockRef {
  return emitter_.createBlock(ir::FunctionRef{});
}

auto Codegen::newUniqueSymbolName(std::string_view prefix) -> std::string {
  auto& uniqueName = uniqueSymbolNames_[prefix];
  if (uniqueName == 0) {
    uniqueName = 1;
    return std::format("{}{}", prefix, uniqueName);
  }
  return std::format("{}{}", prefix, ++uniqueName);
}

namespace {

struct ConstantStringSections {
  std::string_view eightBitData;
  std::string_view utf16Data;
  std::string_view record;
};

[[nodiscard]] auto constantStringSections(const MemoryLayout* layout)
    -> ConstantStringSections {
  if (layout->isDarwin())
    return {"__TEXT,__cstring,cstring_literals", "__TEXT,__ustring",
            "__DATA,__cfstring"};
  if (layout->isWebAssembly()) return {{}, {}, "cfstring"};
  return {".rodata", ".rodata", "cfstring"};
}

[[nodiscard]] auto isEightBitConstantString(std::string_view value) -> bool {
  return std::ranges::all_of(value, [](char ch) {
    const auto byte = static_cast<unsigned char>(ch);
    return byte != 0 && byte < 0x80;
  });
}

}  // namespace

auto Codegen::constantStringData(SourceLocation loc,
                                 const StringLiteral* literal, bool isUtf16)
    -> std::string {
  const auto sections = constantStringSections(control()->memoryLayout());
  auto name = newUniqueSymbolName(".str");

  ir::TypeRef type;
  ir::Initializer initializer;
  std::uint64_t alignment = 1;
  std::string_view section = sections.eightBitData;

  if (isUtf16) {
    auto unitType = emitter_.integerType(16);
    auto units = literal->utf16CodeUnits();
    units.push_back(0);
    std::vector<ir::Initializer> elements;
    for (auto unit : units)
      elements.push_back(ir::Initializer::integerValue(unitType, unit));
    type = arrayType(unitType, units.size());
    initializer = ir::Initializer::aggregate(std::move(elements));
    alignment = 2;
    section = sections.utf16Data;
  } else {
    std::string bytes(literal->stringValue());
    bytes.push_back('\0');
    type = arrayType(emitter_.integerType(8), bytes.size());
    initializer = ir::Initializer::byteString(bytes);
  }

  auto guard = ir::InsertionGuard(emitter_);
  emitter_.setModuleInsertionPoint(false);
  (void)declareGlobal(loc, {.name = name,
                            .type = type,
                            .linkage = ir::Linkage::Internal,
                            .isConstant = true,
                            .alignment = alignment,
                            .initializer = std::move(initializer),
                            .section = section});
  return name;
}

auto Codegen::constantStringRecord(SourceLocation loc,
                                   const StringLiteral* literal)
    -> std::string {
  const auto value = literal->stringValue();
  if (auto it = constantStrings_.find(value); it != constantStrings_.end())
    return it->second;

  const auto isUtf16 = !isEightBitConstantString(value);
  auto data = constantStringData(loc, literal, isUtf16);

  constexpr std::string_view classReference =
      "__CFConstantStringClassReference";
  if (!findGlobal(classReference)) {
    auto guard = ir::InsertionGuard(emitter_);
    emitter_.setModuleInsertionPoint(true);
    (void)declareGlobal(
        SourceLocation{},
        {.name = classReference,
         .type = arrayType(convertType(control()->getIntType()), 0),
         .linkage = ir::Linkage::External,
         .unknownLocation = true});
  }

  auto recordType = control()->getConstantStringType();
  auto classSymbol = type_cast<ClassType>(recordType)->symbol();
  auto layout = classSymbol->layout();
  auto irType = convertType(recordType);
  auto name = newUniqueSymbolName("_unnamed_cfstring_");
  const auto sections = constantStringSections(control()->memoryLayout());

  auto guard = ir::InsertionGuard(emitter_);
  emitter_.setModuleInsertionPoint(true);
  auto global = declareGlobal(
      loc, {.name = name,
            .type = irType,
            .linkage = ir::Linkage::Internal,
            .alignment = static_cast<std::uint64_t>(classSymbol->alignment()),
            .section = sections.record});
  emitter_.beginGlobalInitializer(global);

  const auto flags = isUtf16 ? 2000 : 1992;
  const auto length = isUtf16 ? literal->utf16CodeUnits().size() : value.size();

  std::vector<FieldSymbol*> fields;
  for (auto field : views::members(classSymbol) | views::non_static_fields)
    fields.push_back(field);

  const ir::ValueRef values[] = {
      emitter_.addressOfSymbol(loc, convertType(fields[0]->type()),
                               classReference),
      emitter_.constantInt(loc, convertType(fields[1]->type()), flags),
      emitter_.addressOfSymbol(loc, convertType(fields[2]->type()), data),
      emitter_.constantInt(loc, convertType(fields[3]->type()),
                           static_cast<std::int64_t>(length))};

  auto record = emitter_.undef(loc, irType);
  for (std::size_t i = 0; i < fields.size(); ++i) {
    auto index = layout->getFieldInfo(fields[i])->index;
    record = emitter_.insertValue(loc, irType, record, values[i], index);
  }
  emitter_.ret(loc, {&record, 1});

  constantStrings_.emplace(value, name);
  return name;
}

auto Codegen::getFloatAttr(const std::optional<ConstValue>& value,
                           const Type* type) -> std::optional<ir::Initializer> {
  if (!value.has_value()) return {};

  auto ty = traits.remove_cvref(type);
  if (!traits.is_floating_point(ty)) return {};

  if (auto half = std::get_if<ConstFloat16>(&*value))
    return ir::Initializer::floatingBits(
        convertType(ty), *ConstInt::make(half->bits, 16, false));

  auto format = control()->memoryLayout()->floatingPointFormat(ty);
  if (!format) return {};
  auto bits = std::visit(
      [&](const auto& stored) -> std::optional<ConstInt::UWide> {
        if constexpr (std::is_floating_point_v<std::decay_t<decltype(stored)>>)
          return format->representation(stored);
        return std::nullopt;
      },
      *value);
  if (!bits) {
    auto converted = ASTInterpreter{unit_}.toDouble(*value);
    if (!converted) return {};
    bits = format->representation(*converted);
  }
  auto width = 1 + format->exponentBits + format->fractionBits();
  auto integer =
      ConstInt::make(static_cast<ConstInt::Wide>(*bits), width, false);
  if (!integer) return {};
  return ir::Initializer::floatingBits(convertType(ty), *integer);
}

auto Codegen::nullMemberObjectPointer() const -> std::int64_t {
  return control()->memoryLayout()->nullMemberObjectPointer();
}

auto Codegen::classConstantSlots(const ConstValue& value,
                                 const ClassType* classType)
    -> std::optional<std::vector<ConstantSlot>> {
  if (auto listPtr = std::get_if<std::shared_ptr<InitializerList>>(&value)) {
    if (!*listPtr) return std::nullopt;
    std::vector<ConstantSlot> slots;
    slots.reserve((*listPtr)->size());
    for (std::size_t index = 0; index < (*listPtr)->size(); ++index) {
      const auto& [elementValue, elementType] = (*listPtr)->element(index);
      slots.push_back(ClassConstantSlot{elementValue, elementType});
    }
    return slots;
  }

  auto objectPtr = std::get_if<std::shared_ptr<ConstObject>>(&value);
  if (!objectPtr || !*objectPtr) return std::nullopt;

  auto classSymbol = classType ? classType->symbol() : nullptr;
  if (!classSymbol) return std::nullopt;

  const auto members = directMembersOf(classSymbol->resolvedDefinition(),
                                       (*objectPtr)->members());
  auto interp = ASTInterpreter{unit_};

  if (classSymbol->isUnion()) {
    if (members.empty()) return std::nullopt;
    auto activeMember =
        symbol_cast<FieldSymbol>(const_cast<Symbol*>(members.front().symbol));
    if (!activeMember) return std::nullopt;
    std::vector<ConstantSlot> slots;
    if (activeMember->isBitField() &&
        getSize(activeMember->type()) > classSymbol->sizeInBytes()) {
      auto info = classSymbol->layout()->getFieldInfo(activeMember);
      auto bits = interp.toInt(members.front().value);
      if (!info || !bits) return std::nullopt;
      BitFieldStorageSlot storage{
          std::vector<std::uint8_t>(info->allocUnitSizeBytes)};
      packBitField(storage.bytes, static_cast<std::uintmax_t>(*bits), *info);
      slots.push_back(std::move(storage));
      return slots;
    }
    slots.push_back(ClassConstantSlot{members.front().value,
                                      activeMember->type(),
                                      activeMember->isNoUniqueAddress()});
    return slots;
  }

  auto layout = classSymbol->layout();
  if (!layout) return std::nullopt;

  std::map<std::uint32_t, ConstantSlot> slotMap;
  const auto virtualBases =
      storedVirtualBases(classSymbol->resolvedDefinition());

  for (const auto& member : members) {
    auto symbol = const_cast<Symbol*>(member.symbol);

    if (auto virtualBase = symbol_cast<ClassSymbol>(symbol)) {
      auto stored = std::ranges::find(
          virtualBases, virtualBase->resolvedDefinition(),
          &std::pair<ClassSymbol*, ClassLayout::MemberInfo>::first);
      if (stored == virtualBases.end()) continue;
      auto baseLayout = virtualBase->layout();
      if (!baseLayout) return std::nullopt;
      if (baseLayout->isAbiEmpty()) continue;
      slotMap[stored->second.index] =
          ClassConstantSlot{member.value, virtualBase->type(),
                            /*isPotentiallyOverlapping=*/true,
                            /*isBaseClassSubobject=*/true};
      continue;
    }

    if (auto base = symbol_cast<BaseClassSymbol>(symbol)) {
      if (base->isVirtual()) return std::nullopt;
      auto baseSymbol = symbol_cast<ClassSymbol>(base->symbol());
      if (!baseSymbol) return std::nullopt;
      auto info = layout->getBaseInfo(baseSymbol);
      if (!info) continue;
      auto baseLayout = baseSymbol->layout();
      if (!baseLayout) return std::nullopt;
      if (baseLayout->isAbiEmpty()) continue;
      slotMap[info->index] =
          ClassConstantSlot{member.value, baseSymbol->type(),
                            /*isPotentiallyOverlapping=*/true,
                            /*isBaseClassSubobject=*/true};
      continue;
    }

    auto field = symbol_cast<FieldSymbol>(symbol);
    if (!field) return std::nullopt;

    auto info = layout->getFieldInfo(field);
    if (!info) continue;

    if (info->bitWidth == 0) {
      slotMap[info->index] = ClassConstantSlot{member.value, field->type(),
                                               field->isNoUniqueAddress()};
      continue;
    }

    auto bits = interp.toInt(member.value);
    if (!bits) return std::nullopt;
    auto& slot = slotMap[info->index];
    if (!slot) {
      slot = BitFieldStorageSlot{
          std::vector<std::uint8_t>(info->allocUnitSizeBytes)};
    }
    auto storage = std::get_if<BitFieldStorageSlot>(&*slot);
    if (!storage) return std::nullopt;
    packBitField(storage->bytes, static_cast<std::uintmax_t>(*bits), *info);
  }

  if (slotMap.empty()) return std::vector<ConstantSlot>{};

  std::vector<ConstantSlot> slots(slotMap.rbegin()->first + 1);
  for (const auto& [index, slot] : slotMap) slots[index] = slot;
  return slots;
}

auto Codegen::bitFieldStorageInitializer(std::span<const std::uint8_t> storage)
    -> ir::Initializer {
  auto storageType = bitFieldStorageType(storage.size());
  if (emitter_.typeKind(storageType) == ir::TypeKind::Integer) {
    ConstInt::UWide bits = 0;
    for (auto byte : storage | std::views::reverse) bits = (bits << 8) | byte;
    auto value = ConstInt::make(static_cast<ConstInt::Wide>(bits),
                                static_cast<int>(storage.size() * 8),
                                /*isSigned=*/false);
    return ir::Initializer::integerValue(storageType, *value);
  }
  auto i8Type = emitter_.integerType(8);
  std::vector<ir::Initializer> elements;
  for (auto byte : storage)
    elements.push_back(ir::Initializer::integerValue(i8Type, ConstInt{byte}));
  return ir::Initializer::aggregate(std::move(elements));
}

auto Codegen::emitBitFieldStorageValue(SourceLocation loc,
                                       std::span<const std::uint8_t> storage)
    -> ir::ValueRef {
  auto storageType = bitFieldStorageType(storage.size());
  if (emitter_.typeKind(storageType) == ir::TypeKind::Integer)
    return emitter_.constantLiteral(loc, storageType,
                                    bitFieldStorageInitializer(storage));
  auto i8Type = emitter_.integerType(8);
  auto result = emitter_.undef(loc, storageType);
  for (std::size_t i = 0; i < storage.size(); ++i) {
    auto byte = emitter_.constantLiteral(
        loc, i8Type,
        ir::Initializer::integerValue(i8Type, ConstInt{storage[i]}));
    result = emitter_.insertValue(loc, storageType, result, byte,
                                  static_cast<std::int64_t>(i));
  }
  return result;
}

auto Codegen::emitConstantSlotValue(SourceLocation loc,
                                    const ConstantSlotValue& slot,
                                    ir::TypeRef layoutType) -> ir::ValueRef {
  if (auto storage = std::get_if<BitFieldStorageSlot>(&slot))
    return emitBitFieldStorageValue(loc, storage->bytes);
  const auto& subobject = std::get<ClassConstantSlot>(slot);
  return emitConstInitValue(loc, subobject.type, subobject.value, layoutType,
                            subobject.isBaseClassSubobject);
}

auto Codegen::constantSlotStorage(const ConstantSlotValue& slot)
    -> SubobjectStorage {
  if (auto storage = std::get_if<BitFieldStorageSlot>(&slot))
    return {.type = bitFieldStorageType(storage->bytes.size()),
            .size = storage->bytes.size()};
  const auto& subobject = std::get<ClassConstantSlot>(slot);
  return {.type = convertType(subobject.type), .size = getSize(subobject.type)};
}

auto Codegen::constantSlotInitializer(const ConstantSlotValue& slot,
                                      ir::TypeRef layoutType)
    -> std::optional<ir::Initializer> {
  if (auto storage = std::get_if<BitFieldStorageSlot>(&slot))
    return bitFieldStorageInitializer(storage->bytes);
  const auto& subobject = std::get<ClassConstantSlot>(slot);
  return constValueToInitializer(subobject.value, subobject.type, layoutType);
}

struct Codegen::ConstantStorageTypeVisitor {
  Codegen& gen;
  const ConstValue& value;
  ir::TypeRef storage;

  [[nodiscard]] auto defineStorage(const ClassType* type,
                                   const ClassMemberTypes& members)
      -> ir::TypeRef {
    auto result =
        gen.declareClassType(gen.uniqueClassTypeName(std::format(
                                 "{}.constant", gen.className(storage))),
                             type->isUnion());
    gen.defineClassType(result, members.members, members.packed,
                        gen.classTypes_.at(storage).alignment, members.padding);
    return result;
  }

  [[nodiscard]] static auto overlappingPayloadClass(
      const ClassConstantSlot& payload) -> const ClassType* {
    if (!payload.isPotentiallyOverlapping) return nullptr;
    return unqualified_cast<ClassType>(payload.type);
  }

  [[nodiscard]] auto embeddedPayloadLayout(const ClassConstantSlot& payload)
      -> ir::TypeRef {
    if (auto payloadClass = overlappingPayloadClass(payload))
      return gen.convertPotentiallyOverlappingMemberType(
          payloadClass->symbol());
    return gen.convertType(payload.type);
  }

  [[nodiscard]] auto embeddedPayloadSize(const ClassConstantSlot& payload)
      -> std::uint64_t {
    if (auto payloadClass = overlappingPayloadClass(payload))
      return gen.potentiallyOverlappingMemberSize(payloadClass);
    return gen.control()->memoryLayout()->sizeOf(payload.type).value_or(0);
  }

  [[nodiscard]] auto baseSubobjectUnionStorage(const ClassType* type,
                                               const ClassConstantSlot& payload)
      -> ir::TypeRef {
    auto payloadSize = embeddedPayloadSize(payload);
    auto storageSize = gen.traits.non_virtual_size(type);
    if (!payloadSize || payloadSize > storageSize) return storage;
    ClassMemberTypes members{
        .members = {gen.constantStorageType(payload.value, payload.type,
                                            embeddedPayloadLayout(payload))},
        .packed = gen.classTypes_.at(storage).isPacked};
    if (payloadSize < storageSize) {
      members.padding.push_back(1);
      members.members.push_back(gen.arrayType(gen.emitter_.integerType(8),
                                              storageSize - payloadSize));
    }
    return defineStorage(type, members);
  }

  [[nodiscard]] auto unionStorage(const ClassType* type,
                                  const std::vector<ConstantSlot>& slots)
      -> ir::TypeRef {
    if (slots.empty() || !slots[0]) return storage;
    auto payload = std::get_if<ClassConstantSlot>(&*slots[0]);
    if (payload && gen.isBaseSubobjectType(type->symbol(), storage))
      return baseSubobjectUnionStorage(type, *payload);
    auto member = gen.constantSlotStorage(*slots[0]);
    if (payload)
      member.type = gen.constantStorageType(payload->value, payload->type);
    auto original = gen.classMembers(storage);
    if (!original.empty() && original.front() == member.type) return storage;
    if (!member.size) return storage;
    ClassMemberTypes members{.members = {member.type}};
    gen.completeUnionStorage(members, type->definition(), member.size);
    return defineStorage(type, members);
  }

  [[nodiscard]] auto operator()(const ClassType* type) -> ir::TypeRef {
    auto slots = gen.classConstantSlots(value, type);
    if (!slots) return storage;
    if (type->isUnion()) return unionStorage(type, *slots);
    auto original = gen.classMembers(storage);
    std::vector<ir::TypeRef> members(original.begin(), original.end());
    for (std::size_t i = 0; i < slots->size() && i < members.size(); ++i) {
      if (!(*slots)[i]) continue;
      auto payload = std::get_if<ClassConstantSlot>(&*(*slots)[i]);
      if (!payload) continue;
      members[i] =
          gen.constantStorageType(payload->value, payload->type, members[i]);
    }
    if (std::ranges::equal(original, members)) return storage;
    const auto& info = gen.classTypes_.at(storage);
    return defineStorage(type, {.members = std::move(members),
                                .padding = info.padding,
                                .packed = info.isPacked});
  }

  [[nodiscard]] auto operator()(const BoundedArrayType* type) -> ir::TypeRef {
    auto list = std::get_if<std::shared_ptr<InitializerList>>(&value);
    if (!list || !*list || (*list)->size() == 0) return storage;
    auto original = gen.emitter_.elementType(storage);
    std::vector<ir::TypeRef> members;
    for (const auto& [element, elementType] : (*list)->initializedElements())
      members.push_back(
          gen.constantStorageType(element, type->elementType(), original));
    auto fillerType = (*list)->hasFiller() ? gen.constantStorageType(
                                                 std::get<0>((*list)->filler()),
                                                 type->elementType(), original)
                                           : ir::TypeRef{};
    auto elementTypes = members;
    if (fillerType) elementTypes.push_back(fillerType);
    if (std::ranges::all_of(elementTypes,
                            [original](auto type) { return type == original; }))
      return storage;
    if (std::ranges::all_of(elementTypes,
                            [first = elementTypes.front()](auto type) {
                              return type == first;
                            }))
      return gen.arrayType(elementTypes.front(), type->size());
    if (fillerType)
      members.push_back(gen.arrayType(
          fillerType, (*list)->size() - (*list)->initializedElements().size()));
    auto result =
        gen.declareClassType(gen.uniqueClassTypeName("$constant.array"), false);
    gen.defineClassType(result, members, false, 1);
    return result;
  }

  [[nodiscard]] auto operator()(const auto*) -> ir::TypeRef { return storage; }
};

auto Codegen::constantStorageType(const ConstValue& value, const Type* type,
                                  ir::TypeRef layoutType) -> ir::TypeRef {
  type = traits.remove_cv(traits.remove_atomic(type));
  auto storage = layoutType ? layoutType : convertType(type);
  return visit(ConstantStorageTypeVisitor{*this, value, storage}, type);
}

auto Codegen::constValueToInitializer(const ConstValue& value, const Type* type,
                                      ir::TypeRef layoutType)
    -> std::optional<ir::Initializer> {
  type = traits.remove_cv(traits.remove_atomic(type));
  auto interp = ASTInterpreter{unit_};

  if (type_cast<BuiltinMetaInfoType>(type)) {
    auto reflection = std::get_if<std::shared_ptr<Meta>>(&value);
    if (reflection && *reflection && Reflection::equal(**reflection, Meta{}))
      return ir::Initializer::zero();
    return std::nullopt;
  }

  if (traits.is_integral_or_enum(type)) {
    auto constValue = interp.toIntegralType(value, type);
    if (!constValue) return ir::Initializer::integerValue(convertType(type), 0);
    auto number = std::get<ConstInt>(*constValue);
    return ir::Initializer::integerValue(emitter_.integerType(number.width()),
                                         number);
  }

  if (type_cast<MemberObjectPointerType>(type)) {
    auto constValue = interp.memberObjectPointerOffset(value);
    return ir::Initializer::integerValue(
        emitter_.integerType(64),
        constValue.value_or(nullMemberObjectPointer()));
  }

  if (auto attr = getFloatAttr(value, type)) {
    return *attr;
  }

  if (traits.is_pointer(type) || traits.is_block_pointer(type) ||
      traits.is_reference(type)) {
    if (std::get_if<std::shared_ptr<ConstLabelAddress>>(&value))
      return std::nullopt;
    if (auto intVal = std::get_if<ConstInt>(&value)) {
      if (intVal->isZero()) return ir::Initializer::null();
    }
    return std::nullopt;
  }

  if (traits.is_class_or_union(type)) {
    auto classType = unqualified_cast<ClassType>(type);
    if (!classType) return std::nullopt;
    if (classType->symbol()->layout()->hasVtable()) return std::nullopt;
    auto storage = layoutType ? layoutType : convertType(type);
    auto members = classMembers(storage);
    auto slots = classConstantSlots(value, classType);
    if (!slots) return std::nullopt;

    std::vector<ir::Initializer> elements(members.size(),
                                          ir::Initializer::zero());
    if (classType->isUnion()) {
      if (slots->empty() || !(*slots)[0] || members.empty())
        return std::nullopt;
      const auto& active = *(*slots)[0];
      const bool plainStorage =
          storage == convertType(type) ||
          isBaseSubobjectType(classType->symbol(), storage);
      if (plainStorage && constantSlotStorage(active).type != members[0])
        return std::nullopt;
      auto initializer = constantSlotInitializer(active, members[0]);
      if (!initializer) return std::nullopt;
      elements[0] = *initializer;
      return ir::Initializer::aggregate(elements);
    }
    for (std::size_t i = 0; i < slots->size() && i < members.size(); ++i) {
      if (!(*slots)[i]) continue;
      auto initializer = constantSlotInitializer(*(*slots)[i], members[i]);
      if (!initializer) return std::nullopt;
      elements[i] = *initializer;
    }
    return ir::Initializer::aggregate(elements);
  }

  if (auto vector = unqualified_cast<VectorType>(type))
    return vectorInitializer(value, vector);

  if (traits.is_array(type)) {
    if (auto literal = std::get_if<const StringLiteral*>(&value))
      return stringLiteralInitializer(*literal, type);
    auto list = std::get_if<std::shared_ptr<InitializerList>>(&value);
    if (!list || !*list) return std::nullopt;
    return arrayInitializer(**list,
                            layoutType ? layoutType : convertType(type));
  }

  return std::nullopt;
}

namespace {

[[nodiscard]] auto isZeroInitializer(const ir::Initializer& initializer)
    -> bool {
  switch (initializer.kind) {
    case ir::Initializer::Kind::Zero:
    case ir::Initializer::Kind::ScalarZero:
    case ir::Initializer::Kind::Null:
      return true;
    case ir::Initializer::Kind::Integer:
    case ir::Initializer::Kind::FloatingBits:
      return initializer.integer.isZero();
    case ir::Initializer::Kind::Floating:
      return std::bit_cast<std::uint64_t>(initializer.floating) == 0;
    case ir::Initializer::Kind::Aggregate:
    case ir::Initializer::Kind::Vector:
      return std::ranges::all_of(initializer.elements, isZeroInitializer);
    default:
      return false;
  }
}

}  // namespace

auto Codegen::arrayInitializer(const InitializerList& list, ir::TypeRef storage)
    -> std::optional<ir::Initializer> {
  auto array = emitter_.asType(ir::TypeKind::Array, storage);
  auto members = array ? std::span<const ir::TypeRef>{} : classMembers(storage);
  auto memberType = [&](std::size_t index) {
    return array ? emitter_.elementType(array) : members[index];
  };
  std::vector<ir::Initializer> elements;
  for (const auto& [elemValue, elemType] : list.initializedElements()) {
    auto attr = constValueToInitializer(elemValue, elemType,
                                        memberType(elements.size()));
    if (!attr) return std::nullopt;
    elements.push_back(std::move(*attr));
  }
  if (!list.hasFiller()) return ir::Initializer::aggregate(std::move(elements));

  const auto trailing = list.size() - list.initializedElements().size();
  const auto& [fillerValue, fillerType] = list.filler();
  auto fillerStorage = array ? emitter_.elementType(array)
                             : emitter_.elementType(members.back());
  auto filler = constValueToInitializer(fillerValue, fillerType, fillerStorage);
  if (!filler) return std::nullopt;
  if (!array) {
    elements.push_back(
        isZeroInitializer(*filler)
            ? ir::Initializer::zero()
            : ir::Initializer::aggregate(
                  std::vector<ir::Initializer>(trailing, *filler)));
    return ir::Initializer::aggregate(std::move(elements));
  }
  if (!isZeroInitializer(*filler))
    elements.resize(elements.size() + trailing, *filler);
  return ir::Initializer::aggregate(std::move(elements));
}

auto Codegen::vectorInitializer(const ConstValue& value,
                                const VectorType* vector)
    -> std::optional<ir::Initializer> {
  auto list = std::get_if<std::shared_ptr<InitializerList>>(&value);
  if (!list || !*list || (*list)->size() > vector->elementCount())
    return std::nullopt;
  auto interp = ASTInterpreter{unit_};
  auto elementType = vector->elementType();
  auto laneType = convertType(elementType);
  auto lane = [&](const ConstValue& element) -> std::optional<ir::Initializer> {
    if (traits.is_floating_point(elementType))
      return getFloatAttr(element, elementType);
    auto integer = interp.toIntegralType(element, elementType);
    if (!integer) return std::nullopt;
    return ir::Initializer::integerValue(laneType,
                                         std::get<ConstInt>(*integer));
  };
  std::vector<ir::Initializer> lanes;
  for (std::size_t index = 0; index < (*list)->size(); ++index) {
    auto initializer = lane(std::get<0>((*list)->element(index)));
    if (!initializer) return std::nullopt;
    lanes.push_back(*initializer);
  }
  auto zero = lane(ConstValue{ConstInt::make(0, 32, true).value()});
  if (!zero) return std::nullopt;
  lanes.resize(vector->elementCount(), *zero);
  return ir::Initializer::vector(convertType(vector), std::move(lanes));
}

auto Codegen::pointerCast(SourceLocation loc, ir::TypeRef pointerType,
                          ir::ValueRef address) -> ir::ValueRef {
  auto rebound = emitter_.rebindPointerType(emitter_.typeOf(address),
                                            emitter_.elementType(pointerType));
  if (rebound == pointerType)
    return emitter_.bitcast(loc, pointerType, address);
  return emitter_.convert(loc, ir::CastKind::AddressSpace, address,
                          pointerType);
}

auto Codegen::displacedAddress(SourceLocation loc, ir::TypeRef pointerType,
                               ir::ValueRef address, std::intmax_t bytes)
    -> ir::ValueRef {
  if (bytes == 0) return emitter_.bitcast(loc, pointerType, address);
  auto bytePointerType = emitter_.rebindPointerType(emitter_.typeOf(address),
                                                    emitter_.integerType(8));
  auto offset = emitter_.constantInt(loc, pointerSizedIntType(),
                                     static_cast<std::int64_t>(bytes));
  return emitter_.bitcast(
      loc, pointerType,
      emitter_.pointerAdd(loc, bytePointerType,
                          emitter_.bitcast(loc, bytePointerType, address),
                          offset));
}

auto Codegen::stringLiteralInitializer(const StringLiteral* literal,
                                       const Type* arrayType)
    -> std::optional<ir::Initializer> {
  auto boundedArray = type_cast<BoundedArrayType>(traits.remove_cv(arrayType));
  if (!boundedArray) return std::nullopt;
  literal->initialize(literal->encoding());
  auto bytes = literal->stringValue();
  const auto unitSize = literal->codeUnitSize();
  auto elementType = convertType(boundedArray->elementType());
  std::vector<ir::Initializer> elements;
  elements.reserve(boundedArray->size());
  for (std::size_t index = 0; index < boundedArray->size(); ++index) {
    ConstInt::UWide unit = 0;
    for (std::size_t byte = 0; byte < unitSize; ++byte) {
      const auto position = index * unitSize + byte;
      if (position >= bytes.size()) break;
      unit |= ConstInt::UWide{static_cast<unsigned char>(bytes[position])}
              << (8 * byte);
    }
    auto value = ConstInt::make(static_cast<ConstInt::Wide>(unit),
                                static_cast<int>(unitSize * 8),
                                /*isSigned=*/false);
    if (!value) return std::nullopt;
    elements.push_back(ir::Initializer::integerValue(elementType, *value));
  }
  return ir::Initializer::aggregate(std::move(elements));
}

auto Codegen::emitConstantAggregate(SourceLocation loc, ir::TypeRef irType,
                                    const Type* type, const ConstValue& value)
    -> ir::ValueRef {
  auto initializer = constValueToInitializer(value, type, irType);
  if (!initializer) return {};
  if (initializer->kind != ir::Initializer::Kind::Aggregate) return {};
  return emitter_.constant(loc, irType, *initializer);
}

auto Codegen::loadConstantObject(SourceLocation loc, ir::TypeRef irType,
                                 const Type* type, const ConstValue& value)
    -> ir::ValueRef {
  auto storage = constantStorageType(value, type, irType);
  auto initializer = constValueToInitializer(value, type, storage);
  if (!initializer) return {};
  auto name = newUniqueSymbolName(".const");
  const auto alignment = getAlignment(type);
  {
    auto guard = ir::InsertionGuard(emitter_);
    emitter_.setModuleInsertionPoint(false);
    (void)declareGlobal(loc, {.name = name,
                              .type = storage,
                              .linkage = ir::Linkage::Internal,
                              .isConstant = true,
                              .alignment = alignment,
                              .initializer = std::move(*initializer),
                              .unknownLocation = false});
  }
  auto address =
      emitter_.addressOfSymbol(loc, emitter_.pointerType(irType), name);
  return emitter_.load(loc, irType, address, alignment);
}

auto Codegen::holdsUnionPayload(std::span<const ir::TypeRef> members,
                                const Type* payloadType) -> bool {
  if (members.empty()) return false;
  if (traits.is_scalar(payloadType)) return true;
  auto payload = convertType(payloadType);
  if (payload == members.front()) return true;
  auto source = emitter_.asType(ir::TypeKind::Array, payload);
  auto target = emitter_.asType(ir::TypeKind::Array, members.front());
  return source && target &&
         emitter_.elementType(source) == emitter_.elementType(target);
}

auto Codegen::emitStringLiteralAddress(SourceLocation loc,
                                       ir::TypeRef pointerType,
                                       const StringLiteral* literal)
    -> ir::ValueRef {
  auto object = stringLiterals_.find(literal);
  if (object == stringLiterals_.end()) {
    literal->initialize(literal->encoding());
    const auto unitSize = literal->codeUnitSize();
    std::string bytes(literal->stringValue());
    bytes.append(unitSize, '\0');
    auto type =
        arrayType(emitter_.integerType(unitSize * 8), bytes.size() / unitSize);
    auto name = newUniqueSymbolName(".str");

    auto guard = ir::InsertionGuard(emitter_);
    emitter_.setModuleInsertionPoint(true);
    (void)declareGlobal(loc, {.name = name,
                              .type = type,
                              .linkage = ir::Linkage::Internal,
                              .isConstant = true,
                              .alignment = static_cast<std::uint64_t>(0),
                              .initializer = ir::Initializer::byteString(bytes),
                              .unknownLocation = false});
    object = stringLiterals_.emplace(literal, std::move(name)).first;
  }
  return emitter_.addressOfSymbol(loc, pointerType, object->second);
}

auto Codegen::emitConstantVptrs(SourceLocation loc, ir::ValueRef value,
                                ClassSymbol* classSymbol,
                                ClassSymbol* completeClass,
                                std::uint64_t offset) -> ir::ValueRef {
  auto layout = classSymbol->layout();
  if (!layout || !layout->hasVtable()) return value;
  auto vtable = completeClass->vtableLayout();
  if (!vtable) return value;
  auto type = emitter_.typeOf(value);
  auto members = classMembers(type);
  if (layout->hasDirectVtable()) {
    auto table = vtable->main.tableAt(offset);
    if (table < 0) return value;
    generateVTable(completeClass);
    ExternalNameEncoder encoder{unit_};
    auto pointerType = members[layout->vtableIndex()];
    auto addressPointType =
        emitter_.pointerType(emitter_.pointerType(emitter_.integerType(8)));
    auto address = emitter_.addressOfSymbol(
        loc, addressPointType, encoder.encodeVTable(completeClass));
    auto index = emitter_.constantInt(loc, pointerSizedIntType(),
                                      vtable->main.addressPointIndex(table));
    address = emitter_.pointerAdd(loc, addressPointType, address, index);
    address = emitter_.bitcast(loc, pointerType, address);
    value =
        emitter_.insertValue(loc, type, value, address, layout->vtableIndex());
  }
  for (const auto& [base, info] : layout->sortedBaseInfos()) {
    if (!base->layout()->hasVtable()) continue;
    auto nested =
        emitter_.extractValue(loc, members[info.index], value, info.index);
    nested = emitConstantVptrs(loc, nested, base, completeClass,
                               offset + info.offset);
    value = emitter_.insertValue(loc, type, value, nested, info.index);
  }
  if (classSymbol != completeClass) return value;
  for (const auto& [base, info] : storedVirtualBases(classSymbol)) {
    if (!base->layout() || !base->layout()->hasVtable()) continue;
    auto nested =
        emitter_.extractValue(loc, members[info.index], value, info.index);
    nested = emitConstantVptrs(loc, nested, base, completeClass,
                               offset + info.offset);
    value = emitter_.insertValue(loc, type, value, nested, info.index);
  }
  return value;
}

auto Codegen::emitConstInitValue(SourceLocation loc, const Type* type,
                                 const ConstValue& value,
                                 ir::TypeRef layoutType,
                                 bool isBaseClassSubobject) -> ir::ValueRef {
  type = traits.remove_cv(traits.remove_atomic(type));
  auto interp = ASTInterpreter{unit_};

  if (type_cast<BuiltinMetaInfoType>(type)) {
    if (auto initializer = constValueToInitializer(value, type))
      return emitter_.constantLiteral(loc, convertType(type), *initializer);
    return emitTodoExpr(loc, "non-null reflection outside constant evaluation");
  }

  if (traits.is_integral_or_enum(type)) {
    auto irType = convertType(type);
    auto constValue = interp.toIntegralType(value, type);
    if (!constValue)
      return emitter_.constantLiteral(loc, irType,
                                      ir::Initializer::integerValue(irType, 0));
    return emitter_.constantLiteral(
        loc, irType,
        ir::Initializer::integerValue(irType, std::get<ConstInt>(*constValue)));
  }

  if (type_cast<MemberObjectPointerType>(type)) {
    auto irType = convertType(type);
    auto constValue = interp.memberObjectPointerOffset(value);
    return emitter_.constantLiteral(
        loc, irType,
        ir::Initializer::integerValue(
            irType, constValue.value_or(nullMemberObjectPointer())));
  }

  if (auto memberFunctionPointerType =
          type_cast<MemberFunctionPointerType>(type)) {
    FunctionSymbol* function = nullptr;
    std::int64_t adjustment = 0;
    if (auto addrPtr = std::get_if<std::shared_ptr<ConstAddress>>(&value)) {
      function = symbol_cast<FunctionSymbol>((*addrPtr)->symbol());
      adjustment = static_cast<std::int64_t>((*addrPtr)->memberAdjustment());
    }
    return emitMemberFunctionPointerValue(loc, memberFunctionPointerType,
                                          function, adjustment);
  }

  if (traits.is_floating_point(type)) {
    auto initializer = getFloatAttr(value, type);
    if (!initializer) return {};
    return emitter_.constantLiteral(loc, convertType(type), *initializer);
  }

  if (traits.is_pointer(type) || traits.is_block_pointer(type) ||
      traits.is_reference(type)) {
    auto ptrType = convertType(type);
    auto irPtrType = ptrType;

    if (auto addrPtr = std::get_if<std::shared_ptr<ConstAddress>>(&value)) {
      if (auto block = symbol_cast<BlockLiteralSymbol>((*addrPtr)->symbol()))
        return constantBlockLiteralAddress(loc, block, irPtrType);
      if (auto typeInfoFor = (*addrPtr)->typeInfoFor()) {
        auto typeInfoName = findOrCreateTypeInfo(typeInfoFor);
        return emitter_.addressOfSymbol(loc, irPtrType, typeInfoName);
      }
      auto symbol = (*addrPtr)->symbol();
      auto offset = (*addrPtr)->offset();
      if (auto literal = (*addrPtr)->stringLiteral()) {
        return displacedAddress(
            loc, irPtrType, emitStringLiteralAddress(loc, irPtrType, literal),
            offset * static_cast<std::intmax_t>(literal->codeUnitSize()));
      }
      if (auto result = staticStorageAddress(loc, (*addrPtr)->root()))
        return displacedAddress(loc, irPtrType, result,
                                (*addrPtr)->displacement());
      if (auto result = findOrCreateLocal((*addrPtr)->root()))
        return displacedAddress(loc, irPtrType, *result,
                                (*addrPtr)->displacement());
      if (auto funcSym = symbol_cast<FunctionSymbol>(symbol)) {
        auto funcOp = findOrCreateFunction(funcSym);
        return emitter_.addressOfSymbol(loc, irPtrType,
                                        this->functionName(funcOp));
      }
    }

    if (auto labelAddrPtr =
            std::get_if<std::shared_ptr<ConstLabelAddress>>(&value)) {
      return emitter_.labelAddress(loc, irPtrType, (*labelAddrPtr)->name(),
                                   function_);
    }

    if (auto strLitPtr = std::get_if<const StringLiteral*>(&value)) {
      return emitStringLiteralAddress(loc, irPtrType, *strLitPtr);
    }

    if (auto integer = std::get_if<ConstInt>(&value)) {
      auto integerType = emitter_.integerType(pointerSize() * 8);
      auto bits = emitter_.constantLiteral(
          loc, integerType,
          ir::Initializer::integerValue(integerType, *integer));
      return emitter_.intToPointer(loc, irPtrType, bits);
    }

    return emitter_.nullPointer(loc, irPtrType);
  }

  if (traits.is_class_or_union(type)) {
    auto classType = unqualified_cast<ClassType>(type);
    auto irType = layoutType ? layoutType : convertType(type);
    if (auto aggregate = emitConstantAggregate(loc, irType, type, value))
      return aggregate;
    auto slots = classConstantSlots(value, classType);

    if (classType && classType->isUnion()) {
      if (slots && !slots->empty() && (*slots)[0]) {
        if (std::holds_alternative<BitFieldStorageSlot>(*(*slots)[0]))
          return loadConstantObject(loc, irType, type, value);
        const auto& slot = std::get<ClassConstantSlot>(*(*slots)[0]);
        const auto& elemValue = slot.value;
        bool isZero = false;
        if (auto intVal = std::get_if<ConstInt>(&elemValue)) {
          isZero = intVal->isZero();
        } else if (auto floatVal = std::get_if<float>(&elemValue)) {
          isZero = (*floatVal == 0.0f);
        } else if (auto doubleVal = std::get_if<double>(&elemValue)) {
          isZero = (*doubleVal == 0.0);
        }

        if (isZero) {
          return emitter_.zero(loc, irType);
        }

        auto unionMembers = classMembers(irType);
        if (!holdsUnionPayload(unionMembers, slot.type)) {
          if (auto loaded = loadConstantObject(loc, irType, type, value))
            return loaded;
        }
        auto elemVal = emitConstantSlotValue(
            loc, slot, unionMembers.empty() ? ir::TypeRef{} : unionMembers[0]);
        if (emitter_.isZeroConstant(elemVal)) return emitter_.zero(loc, irType);

        auto unionClassType = emitter_.asType(ir::TypeKind::Class, irType);
        if (unionClassType && !this->classMembers(unionClassType).empty() &&
            emitter_.typeOf(elemVal) == this->classMembers(unionClassType)[0]) {
          auto undef = emitter_.undef(loc, irType);
          return emitter_.insertValue(loc, irType, undef, elemVal,
                                      static_cast<int64_t>(0));
        }

        if (unionClassType && !this->classMembers(unionClassType).empty()) {
          auto dstFieldType = this->classMembers(unionClassType)[0];

          if (auto srcArr = emitter_.asType(ir::TypeKind::Array,
                                            emitter_.typeOf(elemVal))) {
            if (auto dstArr =
                    emitter_.asType(ir::TypeKind::Array, dstFieldType)) {
              if (emitter_.elementType(srcArr) ==
                  emitter_.elementType(dstArr)) {
                ir::ValueRef resized = elemVal;
                if (this->arraySize(srcArr) != this->arraySize(dstArr))
                  resized = emitter_.reshape(loc, dstArr, elemVal);
                auto undef = emitter_.undef(loc, irType);
                return emitter_.insertValue(loc, irType, undef, resized,
                                            static_cast<int64_t>(0));
              }
            }
          }

          auto classSymbol = classType->symbol();
          unsigned unionBits =
              static_cast<unsigned>(classSymbol->sizeInBytes()) * 8;
          auto intUnionType = emitter_.integerType(unionBits);

          ir::ValueRef intRepr;
          if (auto srcInt = emitter_.asType(ir::TypeKind::Integer,
                                            emitter_.typeOf(elemVal))) {
            unsigned srcBits = emitter_.scalarWidth(srcInt);
            if (srcBits < unionBits)
              intRepr = emitter_.zeroExtend(loc, elemVal, intUnionType);
            else if (srcBits > unionBits)
              intRepr = emitter_.truncate(loc, elemVal, intUnionType);
            else
              intRepr = elemVal;
          } else if (auto srcFloat = emitter_.asType(
                         ir::TypeKind::Floating, emitter_.typeOf(elemVal))) {
            unsigned srcBits = emitter_.scalarWidth(srcFloat);
            auto srcIntTy = emitter_.integerType(srcBits);
            ir::ValueRef asInt =
                emitter_.reinterpretBits(loc, elemVal, srcIntTy);
            if (srcBits < unionBits)
              intRepr = emitter_.zeroExtend(loc, asInt, intUnionType);
            else
              intRepr = asInt;
          }

          if (intRepr) {
            ir::ValueRef fieldVal;
            if (auto dstPointer =
                    emitter_.asType(ir::TypeKind::Pointer, dstFieldType)) {
              auto pointerBits = pointerSize() * 8;
              ir::ValueRef bits = intRepr;
              if (unionBits != pointerBits) {
                auto pointerIntType =
                    emitter_.integerType(static_cast<unsigned>(pointerBits));
                bits = emitter_.truncate(loc, bits, pointerIntType);
              }
              fieldVal = emitter_.intToPointer(loc, dstPointer, bits);
            } else if (auto dstFloat = emitter_.asType(ir::TypeKind::Floating,
                                                       dstFieldType)) {
              unsigned dstBits = emitter_.scalarWidth(dstFloat);
              ir::ValueRef bits = intRepr;
              if (unionBits != dstBits) {
                auto dstIntTy = emitter_.integerType(dstBits);
                bits = emitter_.truncate(loc, bits, dstIntTy);
              }
              fieldVal = emitter_.reinterpretBits(loc, bits, dstFloat);
            } else if (emitter_.asType(ir::TypeKind::Integer, dstFieldType)) {
              fieldVal = intRepr;
              if (emitter_.typeOf(intRepr) != dstFieldType)
                fieldVal = emitter_.truncate(loc, intRepr, dstFieldType);
            }
            if (fieldVal) {
              auto undef = emitter_.undef(loc, irType);
              return emitter_.insertValue(loc, irType, undef, fieldVal,
                                          static_cast<int64_t>(0));
            }
          }
        }

        if (auto loaded = loadConstantObject(loc, irType, type, value))
          return loaded;
        return emitter_.bitcast(loc, irType, elemVal);
      }
      return emitter_.zero(loc, irType);
    }

    if (slots) {
      ir::ValueRef result = emitter_.zero(loc, irType);
      auto fieldTypes = this->classMembers(irType);
      for (size_t i = 0; i < slots->size(); ++i) {
        if (!(*slots)[i]) continue;
        const auto& slot = *(*slots)[i];
        ir::TypeRef elemLayout;
        auto subobject = std::get_if<ClassConstantSlot>(&slot);
        if (subobject && i < fieldTypes.size()) elemLayout = fieldTypes[i];
        auto elemVal = emitConstantSlotValue(loc, slot, elemLayout);
        if (i < fieldTypes.size() &&
            emitter_.typeOf(elemVal) != fieldTypes[i]) {
          auto srcArr =
              emitter_.asType(ir::TypeKind::Array, emitter_.typeOf(elemVal));
          auto dstArr = emitter_.asType(ir::TypeKind::Array, fieldTypes[i]);
          if (srcArr && dstArr &&
              emitter_.elementType(srcArr) == emitter_.elementType(dstArr) &&
              this->arraySize(srcArr) != this->arraySize(dstArr)) {
            elemVal = emitter_.reshape(loc, dstArr, elemVal);
          } else if (auto unionClassType =
                         emitter_.asType(ir::TypeKind::Class, fieldTypes[i]);
                     unionClassType && isUnionClassType(unionClassType)) {
            auto unionMembers = this->classMembers(unionClassType);
            if (!unionMembers.empty() &&
                unionMembers.front() == emitter_.typeOf(elemVal)) {
              elemVal = emitter_.insertValue(loc, unionClassType,
                                             emitter_.zero(loc, unionClassType),
                                             elemVal, static_cast<int64_t>(0));
            } else {
              elemVal = emitter_.bitcast(loc, unionClassType, elemVal);
            }
          } else {
            bool isZeroVal = emitter_.isZeroConstant(elemVal);
            if (isZeroVal) continue;

            if (auto intSrc = emitter_.asType(ir::TypeKind::Integer,
                                              emitter_.typeOf(elemVal))) {
              if (auto intDst =
                      emitter_.asType(ir::TypeKind::Integer, fieldTypes[i])) {
                if (emitter_.scalarWidth(intSrc) > emitter_.scalarWidth(intDst))
                  elemVal = emitter_.truncate(loc, elemVal, intDst);
                else if (emitter_.scalarWidth(intSrc) <
                         emitter_.scalarWidth(intDst))
                  elemVal = emitter_.zeroExtend(loc, elemVal, intDst);
              }
            }
          }
        }
        result = emitter_.insertValue(loc, irType, result, elemVal,
                                      static_cast<int64_t>(i));
      }
      if (isBaseClassSubobject) return result;
      return emitConstantVptrs(loc, result, classType->symbol(),
                               classType->symbol());
    }

    return emitter_.zero(loc, irType);
  }

  if (auto vector = unqualified_cast<VectorType>(type)) {
    auto irType = layoutType ? layoutType : convertType(type);
    if (auto initializer = vectorInitializer(value, vector))
      return emitter_.constantLiteral(loc, irType, *initializer);
  }

  if (auto complexType = unqualified_cast<ComplexType>(type)) {
    auto irType = layoutType ? layoutType : convertType(type);
    auto parts = std::get_if<std::shared_ptr<ConstComplex>>(&value);
    if (!parts || !*parts) return emitter_.zero(loc, irType);
    auto elementType = complexType->elementType();
    auto real = emitConstInitValue(loc, elementType, (*parts)->real(), {});
    auto imag = emitConstInitValue(loc, elementType, (*parts)->imag(), {});
    auto result = emitter_.insertValue(loc, irType, emitter_.zero(loc, irType),
                                       real, static_cast<int64_t>(0));
    return emitter_.insertValue(loc, irType, result, imag,
                                static_cast<int64_t>(1));
  }

  if (traits.is_array(type)) {
    auto irType = layoutType ? layoutType : convertType(type);
    auto cxxArrType = emitter_.asType(ir::TypeKind::Array, irType);

    if (auto aggregate = emitConstantAggregate(loc, irType, type, value))
      return aggregate;

    if (auto initListPtr =
            std::get_if<std::shared_ptr<InitializerList>>(&value)) {
      auto& initList = *initListPtr;
      ir::ValueRef result = emitter_.zero(loc, irType);
      for (size_t i = 0; i < initList->size(); ++i) {
        const auto& [elemValue, elemType] = initList->element(i);
        auto elementStorage = cxxArrType ? emitter_.elementType(cxxArrType)
                                         : classMembers(irType)[i];
        auto elemVal =
            emitConstInitValue(loc, elemType, elemValue, elementStorage);
        if (cxxArrType) {
          auto dstElemType = emitter_.elementType(cxxArrType);
          if (emitter_.typeOf(elemVal) != dstElemType) {
            auto srcArr =
                emitter_.asType(ir::TypeKind::Array, emitter_.typeOf(elemVal));
            auto dstArr = emitter_.asType(ir::TypeKind::Array, dstElemType);
            if (srcArr && dstArr &&
                emitter_.elementType(srcArr) == emitter_.elementType(dstArr) &&
                this->arraySize(srcArr) != this->arraySize(dstArr)) {
              elemVal = emitter_.reshape(loc, dstArr, elemVal);
            }
          }
        }
        result = emitter_.insertValue(loc, irType, result, elemVal,
                                      static_cast<int64_t>(i));
      }
      return result;
    }
    return emitter_.zero(loc, irType);
  }

  if (traits.is_null_pointer(type))
    return emitter_.zero(loc, convertType(type));

  return emitTodoExpr(
      loc, std::format("constant initializer of type '{}'", to_string(type)));
}

void Codegen::branch(SourceLocation loc, ir::BlockRef block,
                     std::vector<ir::ValueRef> operands) {
  if (currentBlockMightHaveTerminator()) return;
  emitter_.branch(loc, block, operands);
}

auto Codegen::uncapturedStructuredBindingAlias(Symbol* symbol) const
    -> VariableSymbol* {
  auto binding = symbol_cast<VariableSymbol>(symbol);
  if (!binding || !binding->isStructuredBindingAlias()) return nullptr;
  if (locals_.contains(binding)) return nullptr;
  return binding;
}

auto Codegen::findOrCreateLocal(Symbol* symbol) -> std::optional<ir::ValueRef> {
  if (auto local = locals_.find(symbol); local != locals_.end()) {
    return local->second;
  }

  auto var = symbol_cast<VariableSymbol>(symbol);
  if (!var) return std::nullopt;
  if (var->isStructuredBindingAlias()) return std::nullopt;

  if (var->isStatic() || var->isThreadLocal()) return std::nullopt;
  if (!var->parent()->isBlock()) return std::nullopt;

  auto loc = var->location();

  if (auto vlaType = type_cast<UnresolvedBoundedArrayType>(var->type())) {
    auto countResult = expression(vlaType->size());
    if (!countResult.value) return std::nullopt;

    auto countVal = countResult.value;
    if (emitter_.typeKind(emitter_.typeOf(countVal)) == ir::TypeKind::Pointer) {
      auto valueType = convertType(vlaType->size()->type);
      countVal = emitter_.load(loc, valueType, countVal,
                               getAlignment(vlaType->size()->type));
    }

    auto totalElements = countVal;
    const Type* elemType = vlaType->elementType();

    while (auto inner = type_cast<UnresolvedBoundedArrayType>(elemType)) {
      auto innerResult = expression(inner->size());
      if (!innerResult.value) return std::nullopt;
      auto innerVal = innerResult.value;
      if (emitter_.typeKind(emitter_.typeOf(innerVal)) ==
          ir::TypeKind::Pointer) {
        auto valueType = convertType(inner->size()->type);
        innerVal = emitter_.load(loc, valueType, innerVal,
                                 getAlignment(inner->size()->type));
      }
      const auto countType = emitter_.typeOf(totalElements);
      if (emitter_.typeOf(innerVal) != countType)
        innerVal = emitter_.signExtend(loc, innerVal, countType);
      totalElements =
          emitter_.binaryOp(loc, ir::BinaryOp::MulInt, totalElements, innerVal);
      elemType = inner->elementType();
    }

    auto elementType = convertType(elemType);
    auto ptrType = emitter_.pointerType(elementType);
    auto alignment = getAlignment(var);

    auto leafSizeBytes = static_cast<int64_t>(
        control()->memoryLayout()->sizeOf(elemType).value_or(1));
    auto totalBytes = totalElements;
    if (leafSizeBytes > 1) {
      auto countType = emitter_.typeOf(totalElements);
      auto sizeConst = emitter_.constantInt(loc, countType, leafSizeBytes);
      totalBytes = emitter_.binaryOp(loc, ir::BinaryOp::MulInt, totalElements,
                                     sizeConst);
    }

    auto allocaOp =
        emitter_.dynamicAllocate(loc, ptrType, totalBytes, alignment);
    auto address = allocaOp;
    locals_.emplace(var, address);
    return address;
  }

  auto type = convertType(var->type());
  auto ptrType = emitter_.pointerType(type, address_space(var->type()));

  auto allocaOp =
      is_threadgroup_variable(var)
          ? emitter_.allocateWorkgroup(loc, ptrType, getAlignment(var))
          : emitter_.allocate(loc, ptrType, getAlignment(var));

  attachDebugInfo(allocaOp, var);

  auto address = allocaOp;
  locals_.emplace(var, address);

  if (var->lifetimeExtendingDeclaration() && var->constValue()) {
    auto value = emitConstInitValue(loc, var->type(), *var->constValue());
    emitter_.store(loc, value, address, getAlignment(var->type()));
    if (lifetimeExtension_)
      lifetimeExtension_->extendObject(address, var->type(), loc);
  }

  return address;
}

auto Codegen::newTemp(const Type* type, SourceLocation loc) -> ir::ValueRef {
  return emitter_.allocate(loc, emitter_.pointerType(convertType(type)),
                           getAlignment(type));
}

void Codegen::pushCleanupEntry(CleanupScope& scope, CleanupScope::Entry entry) {
  entry.sequence = nextCleanupSequence_++;
  scope.entries.push_back(std::move(entry));
}

void Codegen::pushCleanup() {
  auto& scope = cleanupStack_.emplace_back();
  scope.version = nextCleanupSequence_++;
  if (auto observer = options_.sourceObserver)
    scope.sourceScope = observer->beginLifetime();
}

void Codegen::defineCleanupLabel(SourceLocation loc, std::string_view name) {
  cleanupLabels_.push_back(
      {name, emitter_.insertionBlock(), collectCleanupSnapshot(0, true)});
  emitter_.defineLabel(loc, name, cleanupStack_.size());
}

void Codegen::emitGotoLabel(SourceLocation loc, std::string_view name) {
  auto block = newBlock();
  branch(loc, block);
  cleanupGotos_.push_back({loc, name, block, cleanupStack_, exceptionScopes_,
                           options_.sourceObserver
                               ? options_.sourceObserver->currentContext()
                               : 0});
}

void Codegen::resolveCleanupGotos() {
  auto guard = ir::InsertionGuard{emitter_};
  auto savedCleanups = std::exchange(cleanupStack_, {});
  auto savedExceptions = std::exchange(exceptionScopes_, {});
  for (const auto& jump : cleanupGotos_) {
    auto context =
        SourceContextActivation{options_.sourceObserver, jump.sourceContext};
    auto label =
        std::ranges::find(cleanupLabels_, jump.label, &CleanupLabel::name);
    if (label == cleanupLabels_.end()) {
      unit_->error(jump.location, "goto target is not defined");
      continue;
    }
    cleanupStack_ = jump.cleanups;
    exceptionScopes_ = jump.exceptions;
    emitter_.setInsertionBlock(jump.block);
    if (auto observer = options_.sourceObserver)
      observer->recordBlock(SourceBlockRole::ExitTarget, label->block);
    auto snapshot = collectCleanupSnapshot();
    std::erase_if(snapshot, [&](const auto& cleanup) {
      return std::ranges::any_of(label->cleanups, [&](const auto& retained) {
        return cleanup.address == retained.address &&
               cleanup.destructor == retained.destructor;
      });
    });
    emitCleanupSnapshot(jump.location, snapshot, false);
    branch(jump.location, label->block);
  }
  cleanupStack_ = std::move(savedCleanups);
  exceptionScopes_ = std::move(savedExceptions);
}

void Codegen::pushFullExpressionCleanup() {
  auto& scope = cleanupStack_.emplace_back();
  scope.isFullExpression = true;
  scope.version = nextCleanupSequence_++;
  if (auto observer = options_.sourceObserver)
    scope.sourceScope = observer->beginLifetime();
  scope.region = emitter_.beginCleanupRegion();
}

void Codegen::popCleanup(SourceLocation loc) {
  auto& scope = cleanupStack_.back();
  if (auto observer = options_.sourceObserver)
    observer->endLifetime(scope.sourceScope);
  if (scope.entries.empty() || currentBlockMightHaveTerminator()) {
    emitter_.endCleanupRegion(scope.region);
    cleanupStack_.pop_back();
    return;
  }
  auto mergeBlock = newBlock();
  auto region = scope.region;
  emitBranchWithCleanups(loc, mergeBlock, cleanupStack_.size() - 1);
  emitter_.setInsertionBlock(mergeBlock);
  emitter_.endCleanupRegion(region);
  cleanupStack_.pop_back();
}

void Codegen::emitBranchWithCleanups(SourceLocation loc, ir::BlockRef target,
                                     std::size_t targetDepth) {
  if (currentBlockMightHaveTerminator()) return;

  auto snapshot = collectCleanupSnapshot(targetDepth);

  if (snapshot.empty()) {
    emitter_.branch(loc, target);
    return;
  }

  emitCleanupSnapshot(implicitLocation(loc), snapshot, false);
  branch(loc, target);
}

void Codegen::removeCleanup(ir::ValueRef address,
                            const CleanupCallee& destructor) {
  for (auto& scope : std::views::reverse(cleanupStack_)) {
    for (auto it = scope.entries.end(); it != scope.entries.begin();) {
      --it;
      if (it->address != address || it->destructor != destructor) continue;
      eraseCleanupEntry(scope, it);
      return;
    }
  }
}

void Codegen::eraseCleanupEntry(
    CleanupScope& scope, std::vector<CleanupScope::Entry>::iterator entry) {
  if (std::next(entry) != scope.entries.end())
    scope.version = nextCleanupSequence_++;
  scope.entries.erase(entry);
}

void Codegen::insertCleanupEntry(CleanupScope& scope,
                                 CleanupScope::Entry entry) {
  auto position = std::ranges::upper_bound(scope.entries, entry.sequence, {},
                                           &CleanupScope::Entry::sequence);
  if (position != scope.entries.end()) scope.version = nextCleanupSequence_++;
  scope.entries.insert(position, std::move(entry));
}

auto Codegen::hasCleanups() const -> bool {
  return std::ranges::any_of(cleanupStack_, [](const CleanupScope& scope) {
    return !scope.entries.empty();
  });
}

auto Codegen::cleanupFunction(const CleanupCallee& callee) -> ir::FunctionRef {
  if (!callee.function) return callee.runtimeFunction;
  if (callee.baseObjectStructor)
    return findOrCreateBaseObjectStructor(callee.function);
  return findOrCreateFunction(callee.function);
}

void Codegen::emitCleanupDestructorCall(SourceLocation loc,
                                        const CleanupScope::Entry& cleanup,
                                        ir::ValueRef address) {
  auto destructor = cleanupFunction(cleanup.destructor);
  auto parameters = emitter_.functionParameterTypes(destructor);
  auto results = emitter_.functionResultTypes(destructor);
  std::vector<ir::ValueRef> arguments;
  if (!parameters.empty()) arguments.push_back(address);
  arguments.insert(arguments.end(), cleanup.additionalArguments.begin(),
                   cleanup.additionalArguments.end());
  (void)emitCallWithUnwind(loc,
                           {.callee = functionName(destructor),
                            .arguments = arguments,
                            .results = results,
                            .parameters = cleanup.parameters,
                            .variadicCalleeType = cleanup.variadicCalleeType},
                           isNonThrowingCleanup(cleanup.destructor));
}

void Codegen::emitCleanupCall(SourceLocation loc,
                              const CleanupScope::Entry& cleanup,
                              bool exceptional) {
  auto context =
      SourceContextGuard{options_.sourceObserver,
                         cleanup.elementCount > 1 || cleanup.initializedCount
                             ? SyntheticSourceContext::ArrayCleanup
                             : SyntheticSourceContext::Destructor};
  const auto terminatesOnException =
      exceptional && !isNonThrowingCleanup(cleanup.destructor);
  if (cleanup.elementCount <= 1 && !cleanup.initializedCount) {
    removeCleanup(cleanup.address, cleanup.destructor);
    if (terminatesOnException)
      emitTerminateOnException(
          [&] { emitCleanupDestructorCall(loc, cleanup, cleanup.address); },
          loc);
    else
      emitCleanupDestructorCall(loc, cleanup, cleanup.address);
    return;
  }

  auto countType = control()->getLongLongIntType();
  auto count = newTemp(countType, loc);
  auto initial = cleanup.initializedCount
                     ? emitter_.load(loc, convertType(countType),
                                     cleanup.initializedCount, 8)
                     : emitter_.constantInt(loc, convertType(countType),
                                            cleanup.elementCount);
  emitter_.store(loc, initial, count, 8);
  for (auto& scope : std::views::reverse(cleanupStack_)) {
    auto entry = std::ranges::find_if(scope.entries, [&](const auto& entry) {
      return entry.address == cleanup.address &&
             entry.destructor == cleanup.destructor;
    });
    if (entry == scope.entries.end()) continue;
    entry->initializedCount = count;
    scope.version = nextCleanupSequence_++;
    break;
  }
  auto condition = newBlock();
  auto body = newBlock();
  auto merge = newBlock();
  if (auto observer = options_.sourceObserver) {
    observer->recordBlock(SourceBlockRole::Condition, condition);
    observer->recordBlock(SourceBlockRole::Body, body);
    observer->recordBlock(SourceBlockRole::Continuation, merge);
  }
  branch(loc, condition);
  emitter_.setInsertionBlock(condition);
  auto remaining = emitter_.load(loc, convertType(countType), count, 8);
  auto zero = emitter_.constantInt(loc, convertType(countType), 0);
  auto more =
      emitter_.compareInt(loc, ir::IntPredicate::NotEqual, remaining, zero);
  emitter_.condBranch(loc, more, body, merge);
  emitter_.setInsertionBlock(body);
  auto one = emitter_.constantInt(loc, convertType(countType), 1);
  auto index = emitter_.binaryOp(loc, ir::BinaryOp::SubInt, remaining, one);
  emitter_.store(loc, index, count, 8);
  auto parameters =
      emitter_.functionParameterTypes(cleanupFunction(cleanup.destructor));
  auto element =
      emitter_.pointerAdd(loc, parameters.front(), cleanup.address, index);
  if (terminatesOnException)
    emitTerminateOnException(
        [&] { emitCleanupDestructorCall(loc, cleanup, element); }, loc);
  else
    emitCleanupDestructorCall(loc, cleanup, element);
  branch(loc, condition);
  emitter_.setInsertionBlock(merge);
  removeCleanup(cleanup.address, cleanup.destructor);
}

Codegen::LeftExceptionScopes::LeftExceptionScopes(
    Codegen& gen, const CleanupScope::Entry& cleanup)
    : gen_(gen) {
  auto owner = std::ranges::find_if(gen.cleanupStack_, [&](const auto& scope) {
    return std::ranges::contains(scope.entries, cleanup.sequence,
                                 &CleanupScope::Entry::sequence);
  });
  if (owner == gen.cleanupStack_.end()) return;
  const auto depth =
      static_cast<std::size_t>(owner - gen.cleanupStack_.begin());
  auto left = std::ranges::find_if(
      gen.exceptionScopes_,
      [&](const ExceptionScope& scope) { return scope.cleanupDepth > depth; });
  scopes_.assign(left, gen.exceptionScopes_.end());
  gen.exceptionScopes_.erase(left, gen.exceptionScopes_.end());
}

Codegen::LeftExceptionScopes::~LeftExceptionScopes() {
  std::ranges::move(scopes_, std::back_inserter(gen_.exceptionScopes_));
}

void Codegen::emitCleanupSnapshot(SourceLocation loc,
                                  const CleanupSnapshot& snapshot,
                                  bool exceptional) {
  auto context = SourceContextGuard{options_.sourceObserver,
                                    SyntheticSourceContext::Cleanup};
  auto savedCleanups = cleanupStack_;
  for (const auto& cleanup : snapshot) {
    LeftExceptionScopes leftScopes{*this, cleanup};
    if (!cleanup.activeFlag) {
      emitCleanupCall(loc, cleanup, exceptional);
      continue;
    }
    auto conditionalContext = SourceContextGuard{
        options_.sourceObserver, SyntheticSourceContext::ConditionalCleanup};
    auto body = newBlock();
    auto merge = newBlock();
    if (auto observer = options_.sourceObserver) {
      observer->recordBlock(SourceBlockRole::Then, body);
      observer->recordBlock(SourceBlockRole::Continuation, merge);
    }
    auto type = emitter_.elementType(emitter_.typeOf(cleanup.activeFlag));
    auto active = emitter_.load(loc, type, cleanup.activeFlag, 1);
    emitter_.condBranch(loc, active, body, merge);
    emitter_.setInsertionBlock(body);
    emitCleanupCall(loc, cleanup, exceptional);
    branch(loc, merge);
    emitter_.setInsertionBlock(merge);
  }
  cleanupStack_ = std::move(savedCleanups);
}

void Codegen::addCleanup(ir::ValueRef address, FunctionSymbol* dtor,
                         std::int64_t elementCount, bool exceptionalOnly) {
  for (auto i = cleanupStack_.size(); i > 0; --i) {
    auto& scope = cleanupStack_[i - 1];
    if (scope.isFullExpression) continue;
    pushCleanupEntry(scope, {.address = address,
                             .destructor = {.function = dtor},
                             .elementCount = elementCount,
                             .exceptionalOnly = exceptionalOnly});
    return;
  }
}

void Codegen::addSubobjectCleanup(SourceLocation loc, ir::ValueRef address,
                                  const Type* type, bool completeObject,
                                  bool exceptionalOnly, bool virtualBase) {
  auto shape = classSubobjectShape(type);
  if (!shape) return;
  addSubobjectCleanup(loc, address, *shape, completeObject, exceptionalOnly,
                      virtualBase);
}

void Codegen::addSubobjectCleanup(SourceLocation loc, ir::ValueRef address,
                                  const ClassSubobjectShape& shape,
                                  bool completeObject, bool exceptionalOnly,
                                  bool virtualBase) {
  if (cleanupStack_.empty()) return;
  if (exceptionalOnly && !unit_->config().exceptionsEnabled) return;
  auto cleanup =
      subobjectCleanup(loc, address, shape, completeObject, virtualBase);
  if (!cleanup) return;
  cleanup->exceptionalOnly = exceptionalOnly;
  for (auto i = cleanupStack_.size(); i > 0; --i) {
    auto& scope = cleanupStack_[i - 1];
    if (scope.isFullExpression) continue;
    pushCleanupEntry(scope, std::move(*cleanup));
    return;
  }
}

auto Codegen::subobjectCleanup(SourceLocation loc, ir::ValueRef address,
                               const ClassSubobjectShape& shape,
                               bool completeObject, bool virtualBase)
    -> std::optional<CleanupScope::Entry> {
  if (traits.has_trivial_destructor(shape.elementType)) return std::nullopt;
  auto destructor = shape.classSymbol->destructor();
  if (!destructor) return std::nullopt;
  CleanupScope::Entry cleanup{
      .address = address,
      .destructor = {.function = completeObject ? completeObjectDtor(destructor)
                                                : destructor,
                     .baseObjectStructor = !completeObject},
      .elementCount = static_cast<std::int64_t>(shape.elementCount)};
  if (!completeObject && takesVTTParameter(destructor))
    cleanup.additionalArguments.push_back(
        baseStructorVTTArgument(loc, shape.classSymbol, virtualBase));
  return cleanup;
}

void Codegen::addDestructorSubobjectCleanups(SourceLocation loc,
                                             FunctionSymbol* function) {
  if (!function || !function->isDestructor()) return;
  auto cls = symbol_cast<ClassSymbol>(function->parent());
  if (!cls) return;
  auto object = loadThisPointer(loc, cls);
  if (function->isStructorVariant()) {
    auto principal = function->structorPrincipal();
    if (!principal || principal->completeObjectVariant() != function) return;
    for (auto base : potentially_constructed_virtual_bases(cls)) {
      auto info = cls->layout()->getVirtualBaseInfo(base);
      if (!info) continue;
      auto address = subobjectAddress(loc, object, base, info->offset);
      addSubobjectCleanup(loc, address, base->type(), false, false, true);
    }
  }
  for (auto subobject : subobjectsInDeclarationOrder(cls)) {
    if (!isImplicitlyInitializedSubobject(cls, subobject)) continue;
    auto address = subobjectAddress(loc, object, cls, subobject);
    if (!address) continue;
    addSubobjectCleanup(loc, address, subobjectType(subobject),
                        symbol_cast<FieldSymbol>(subobject) != nullptr, false);
  }
}

auto Codegen::beginArrayConstruction(SourceLocation loc, ir::ValueRef address,
                                     const Type* type) -> ir::ValueRef {
  if (!unit_->config().exceptionsEnabled || !traits.is_array(type)) return {};
  auto shape = classSubobjectShape(traits.remove_all_extents(type));
  if (!shape) return {};
  return beginConstructionRange(loc, address, *shape, true);
}

auto Codegen::beginConstructionRange(SourceLocation loc, ir::ValueRef address,
                                     const ClassSubobjectShape& shape,
                                     bool completeObject) -> ir::ValueRef {
  if (!unit_->config().exceptionsEnabled) return {};
  auto cleanup = subobjectCleanup(loc, address, shape, completeObject);
  if (!cleanup) return {};
  auto countType = control()->getLongLongIntType();
  auto count = newTemp(countType, loc);
  emitter_.store(loc, emitter_.constantInt(loc, convertType(countType), 0),
                 count, 8);
  cleanup->initializedCount = count;
  cleanup->exceptionalOnly = true;
  pushCleanupEntry(cleanupStack_.back(), std::move(*cleanup));
  return count;
}

void Codegen::advanceArrayConstruction(SourceLocation loc, ir::ValueRef count,
                                       const Type* type) {
  if (!count) return;
  auto shape = classSubobjectShape(type);
  auto step = shape ? shape->elementCount : 1;
  auto countType = control()->getLongLongIntType();
  auto value = emitter_.load(loc, convertType(countType), count, 8);
  auto increment = emitter_.constantInt(loc, convertType(countType), step);
  value = emitter_.binaryOp(loc, ir::BinaryOp::AddInt, value, increment);
  emitter_.store(loc, value, count, 8);
}

void Codegen::emitArrayDestruction(SourceLocation loc, ir::ValueRef address,
                                   const Type* elementType,
                                   ir::ValueRef count) {
  auto shape = classSubobjectShape(elementType);
  if (!shape) return;
  auto cleanup = subobjectCleanup(loc, address, *shape, true);
  if (!cleanup) return;
  auto scope = CleanupScopeGuard{*this, loc};
  auto countType = convertType(control()->getLongLongIntType());
  auto initializedCount = newTemp(control()->getLongLongIntType(), loc);
  if (emitter_.typeOf(count) != countType)
    count = emitter_.zeroExtend(loc, count, countType);
  emitter_.store(loc, count, initializedCount, 8);
  cleanup->initializedCount = initializedCount;
  pushCleanupEntry(cleanupStack_.back(), *cleanup);
  emitCleanupCall(loc, *cleanup, false);
}

void Codegen::emitSubobjectConstruction(
    SourceLocation loc, ir::ValueRef address, const ClassSubobjectShape& shape,
    bool completeObject, bool virtualBase,
    const std::function<void(ir::ValueRef)>& body) {
  if (!unit_->config().exceptionsEnabled || shape.elementCount == 1 ||
      traits.has_trivial_destructor(shape.elementType)) {
    forEachSubobjectElement(loc, address, shape, false, body);
    addSubobjectCleanup(loc, address, shape, completeObject, true, virtualBase);
    return;
  }
  auto count = beginConstructionRange(loc, address, shape, completeObject);
  forEachSubobjectElement(
      loc, address, shape, false, [&](ir::ValueRef element) {
        body(element);
        advanceArrayConstruction(loc, count, shape.elementType);
      });
  cancelCleanup(address);
  addSubobjectCleanup(loc, address, shape, completeObject);
}

auto Codegen::objectDestructor(const Type* type) const -> FunctionSymbol* {
  auto shape = classSubobjectShape(type);
  if (!shape) return nullptr;
  return shape->classSymbol->destructor();
}

void Codegen::addArrayCleanup(ir::ValueRef address, const Type* arrayType) {
  auto shape = classSubobjectShape(arrayType);
  if (!shape) return;
  if (traits.has_trivial_destructor(shape->elementType)) return;

  auto dtor = objectDestructor(arrayType);
  if (!dtor) return;

  addCleanup(address, completeObjectDtor(dtor),
             static_cast<std::int64_t>(shape->elementCount));
}

void Codegen::addTemporaryCleanup(ir::ValueRef address, const Type* type) {
  auto shape = classSubobjectShape(type);
  if (!shape || traits.has_trivial_destructor(shape->elementType)) return;
  auto dtor = shape->classSymbol->destructor();
  if (!dtor) return;

  auto fullExpression = std::ranges::find_if(std::views::reverse(cleanupStack_),
                                             &CleanupScope::isFullExpression);
  if (fullExpression == std::views::reverse(cleanupStack_).end())
    cxx_runtime_error("temporary outside of a full-expression");
  auto& scope = *fullExpression;

  ir::ValueRef activeFlag;

  if (conditionalEvaluationDepth_ > 0) {
    activeFlag =
        emitter_.activateConditionalCleanup(address, entryBlock_, scope.region);
  }

  pushCleanupEntry(
      scope, {.address = address,
              .destructor = {.function = completeObjectDtor(dtor)},
              .activeFlag = activeFlag,
              .elementCount = static_cast<std::int64_t>(shape->elementCount)});
}

void Codegen::cancelCleanup(ir::ValueRef address) {
  if (!address) return;

  for (auto& scope : std::views::reverse(cleanupStack_)) {
    auto found = std::ranges::find(scope.entries, address,
                                   &CleanupScope::Entry::address);
    if (found == scope.entries.end()) continue;
    eraseCleanupEntry(scope, found);
    return;
  }
}

auto Codegen::loadThisPointer(SourceLocation loc, ClassSymbol* classSymbol)
    -> ir::ValueRef {
  if (!thisValue_ || !classSymbol) return {};

  auto pointerType = control()->getPointerType(classSymbol->type());

  return emitter_.load(loc,
                       emitter_.pointerType(convertType(classSymbol->type())),
                       thisValue_, getAlignment(pointerType));
}

auto Codegen::loadExplicitObject(SourceLocation loc, ParameterSymbol* parameter,
                                 ClassSymbol*& objectClass) -> ir::ValueRef {
  auto objectType =
      unqualified_cast<ClassType>(traits.remove_reference(parameter->type()));
  if (!objectType) return {};
  auto local = findOrCreateLocal(parameter);
  if (!local) return {};
  objectClass = objectType->symbol()->resolvedDefinition();
  return loadReferenceBinding(loc, parameter->type(), *local);
}

auto Codegen::loadImplicitObject(IdExpressionAST* ast, ClassSymbol* memberClass,
                                 ClassSymbol*& objectClass) -> ir::ValueRef {
  auto loc = ast->firstSourceLocation();
  auto object = loadEnclosingObject(loc, memberClass, objectClass);
  if (!object) return object;
  auto designated = traits.designated_base_class(ast, objectClass->type());
  if (!designated) return object;
  return emitBaseClassAddress(
      loc, object, std::exchange(objectClass, designated), designated);
}

auto Codegen::loadEnclosingObject(SourceLocation loc, ClassSymbol* targetClass,
                                  ClassSymbol*& objectClass) -> ir::ValueRef {
  objectClass = targetClass;
  ParameterSymbol* explicitObject = nullptr;
  if (thisClass_) {
    objectClass = thisClass_;
  } else if (currentFunctionSymbol_) {
    if (auto enclosing =
            symbol_cast<ClassSymbol>(currentFunctionSymbol_->parent()))
      objectClass = enclosing;
    explicitObject = currentFunctionSymbol_->explicitObjectParameter();
  }
  auto object = explicitObject
                    ? loadExplicitObject(loc, explicitObject, objectClass)
                    : loadThisPointer(loc, objectClass);
  if (!object) return object;

  while (objectClass != targetClass && objectClass->isClosureType()) {
    auto capturedThis = objectClass->capturedThisField();
    if (!capturedThis) break;

    auto layout = objectClass->layout();
    auto fieldInfo = layout ? layout->getFieldInfo(capturedThis) : std::nullopt;

    auto fieldType = capturedThis->type();
    const auto capturesPointer = traits.is_pointer(fieldType);
    auto enclosingType = unqualified_cast<ClassType>(
        capturesPointer ? traits.remove_pointer(fieldType) : fieldType);

    if (!fieldInfo || !enclosingType || !enclosingType->symbol()) {
      cxx_runtime_error(std::format(
          "closure capturing 'this' has no usable '__this' field for '{}'",
          to_string(targetClass->type())));
    }

    auto fieldAddress =
        memberAddress(loc, object, capturedThis->type(), fieldInfo->index);

    objectClass = enclosingType->symbol()->resolvedDefinition();

    object = fieldAddress;
    if (capturesPointer)
      object =
          emitter_.load(loc, emitter_.pointerType(convertType(enclosingType)),
                        fieldAddress, getAlignment(fieldType));
  }

  return object;
}

auto Codegen::classSubobjectShape(const Type* type) const
    -> std::optional<ClassSubobjectShape> {
  if (!type) return std::nullopt;

  ClassSubobjectShape shape;

  auto elementType = traits.remove_cv(type);
  while (traits.is_array(elementType)) {
    auto arrayType = type_cast<BoundedArrayType>(elementType);
    if (!arrayType) return std::nullopt;
    shape.elementCount *= arrayType->size();
    elementType = traits.remove_cv(arrayType->elementType());
  }

  auto classType = type_cast<ClassType>(elementType);
  if (!classType || !classType->symbol()) return std::nullopt;

  shape.classSymbol = classType->symbol()->resolvedDefinition();
  shape.elementType = elementType;
  return shape;
}

auto Codegen::subobjectType(Symbol* subobject) const -> const Type* {
  if (auto field = symbol_cast<FieldSymbol>(subobject)) return field->type();
  if (auto base = symbol_cast<BaseClassSymbol>(subobject))
    return base->symbol() ? base->symbol()->type() : nullptr;
  if (auto classSymbol = symbol_cast<ClassSymbol>(subobject))
    return classSymbol->type();
  return nullptr;
}

auto Codegen::subobjectIndex(ClassSymbol* classSymbol, Symbol* subobject) const
    -> std::optional<int> {
  auto layout = classSymbol->layout();

  if (auto field = symbol_cast<FieldSymbol>(subobject)) {
    if (layout) {
      if (auto fi = layout->getFieldInfo(field)) return fi->index;
    }
  } else if (auto base = symbol_cast<BaseClassSymbol>(subobject)) {
    if (layout) {
      if (auto baseSym = symbol_cast<ClassSymbol>(base->symbol())) {
        if (auto bi = layout->getBaseInfo(baseSym, base->isVirtual()))
          return bi->index;
      }
    }
  }

  int index = 0;
  for (auto base : classSymbol->baseClasses()) {
    if (base == subobject) return index;
    ++index;
  }
  for (auto field : views::members(classSymbol) | views::non_static_fields) {
    if (field == subobject) return index;
    ++index;
  }
  return std::nullopt;
}

auto Codegen::subobjectAddress(SourceLocation loc, ir::ValueRef objectPtr,
                               ClassSymbol* classSymbol, Symbol* subobject)
    -> ir::ValueRef {
  if (auto virtualBase = virtual_base_subobject_class(subobject)) {
    auto layout = classSymbol->layout();
    auto info = layout ? layout->getVirtualBaseInfo(virtualBase) : std::nullopt;
    if (!info) return {};
    return subobjectAddress(loc, objectPtr, virtualBase, info->offset);
  }

  if (auto base = symbol_cast<BaseClassSymbol>(subobject)) {
    auto baseClass = symbol_cast<ClassSymbol>(base->symbol());
    if (!baseClass || !classSymbol->layout()) return {};
    auto address = baseSubobjectAddress(loc, objectPtr, classSymbol, baseClass);
    if (auto info = classSymbol->layout()->getBaseInfo(baseClass))
      recordSubobjectAddress(address, baseClass->type(), objectPtr,
                             classSymbol->type(), info->offset);
    return address;
  }

  auto type = subobjectType(subobject);
  if (!type) return {};

  auto declaringClass = symbol_cast<ClassSymbol>(subobject->parent());
  if (declaringClass) declaringClass = declaringClass->resolvedDefinition();

  const auto declaredHere = !declaringClass || declaringClass == classSymbol ||
                            declaringClass == classSymbol->definition();

  if (!declaredHere && !declaringClass->name()) {
    auto enclosingClass = symbol_cast<ClassSymbol>(declaringClass->parent());
    if (!enclosingClass) return {};
    enclosingClass = enclosingClass->resolvedDefinition();

    for (auto field :
         views::members(enclosingClass) | views::non_static_fields) {
      auto fieldClass = unqualified_cast<ClassType>(field->type());
      if (!fieldClass || !fieldClass->symbol()) continue;
      if (fieldClass->symbol()->resolvedDefinition() != declaringClass)
        continue;

      auto enclosing = subobjectAddress(loc, objectPtr, classSymbol, field);
      if (!enclosing) return {};

      return subobjectAddress(loc, enclosing, declaringClass, subobject);
    }

    return {};
  }

  if (auto field = symbol_cast<FieldSymbol>(subobject);
      field && classSymbol->layout()) {
    if (auto info = classSymbol->layout()->getFieldInfo(field))
      return fieldAddress(loc, objectPtr, field, *info);
  }

  auto index = subobjectIndex(classSymbol, subobject);
  if (!index) return {};
  return memberAddress(loc, objectPtr, type, *index);
}

void Codegen::forEachSubobjectElement(
    SourceLocation loc, ir::ValueRef subobjectPtr,
    const ClassSubobjectShape& shape, bool reverse,
    const std::function<void(ir::ValueRef)>& body) {
  if (shape.elementCount == 1) {
    body(subobjectPtr);
    return;
  }

  auto count =
      emitter_.constantInt(loc, convertType(control()->getSizeType()),
                           static_cast<std::int64_t>(shape.elementCount));
  emitArrayLoop(loc, subobjectPtr, shape.elementType, count, reverse, body);
}

auto Codegen::subobjectsInDeclarationOrder(ClassSymbol* classSymbol) const
    -> std::vector<Symbol*> {
  std::vector<Symbol*> subobjects;

  for (auto base : classSymbol->baseClasses()) {
    if (base->isVirtual()) continue;
    subobjects.push_back(base);
  }

  for (auto field : views::members(classSymbol) | views::non_static_fields)
    subobjects.push_back(field);

  return subobjects;
}

auto Codegen::isImplicitlyInitializedSubobject(ClassSymbol* classSymbol,
                                               Symbol* subobject) const
    -> bool {
  auto field = symbol_cast<FieldSymbol>(subobject);
  if (!field) return true;
  if (classSymbol->isUnion()) return false;
  return !is_anonymous_union_member(field);
}

auto Codegen::defaultArguments(FunctionSymbol* function,
                               std::size_t firstParameter)
    -> std::vector<ExpressionResult> {
  std::vector<ExpressionResult> args;

  for (auto parameter :
       function->parameters() | std::views::drop(firstParameter)) {
    auto defaultArgument =
        ASTRewriter::requireDefaultArgument(unit_, parameter);
    if (!defaultArgument) break;
    args.push_back(expression(defaultArgument));
  }

  return args;
}

void Codegen::emitSubobjectDefaultConstruction(SourceLocation loc,
                                               ir::ValueRef objectPtr,
                                               ClassSymbol* classSymbol,
                                               Symbol* subobject) {
  if (!isImplicitlyInitializedSubobject(classSymbol, subobject)) return;

  auto shape = classSubobjectShape(subobjectType(subobject));
  if (!shape) return;

  auto defaultConstructor = shape->classSymbol->defaultConstructor();
  if (!defaultConstructor) return;

  auto subobjectPtr = subobjectAddress(loc, objectPtr, classSymbol, subobject);
  if (!subobjectPtr) return;

  const auto completeObject = symbol_cast<FieldSymbol>(subobject) != nullptr;

  auto construct = [&](ir::ValueRef element) {
    auto fullExpression = FullExpression{*this, loc};
    (void)emitCtorCall(loc, defaultConstructor, element,
                       defaultArguments(defaultConstructor, 0), completeObject);
  };
  emitSubobjectConstruction(loc, subobjectPtr, *shape, completeObject, false,
                            construct);
}

Codegen::LifetimeExtension::LifetimeExtension(
    Codegen& gen, LifetimeExtendedObjects objects, Symbol* declaration,
    ir::GlobalRef staticStorage, ExpressionAST* referencedTemporary)
    : gen_(gen),
      objects_(std::move(objects)),
      declaration_(declaration),
      staticStorage_(staticStorage),
      referencedTemporary_(referencedTemporary),
      previous_(std::exchange(gen.lifetimeExtension_, this)) {
  for (auto i = gen_.cleanupStack_.size(); i > 0; --i) {
    if (gen_.cleanupStack_[i - 1].isFullExpression) continue;
    targetScope_ = i - 1;
    break;
  }
}

Codegen::LifetimeExtension::~LifetimeExtension() {
  gen_.lifetimeExtension_ = previous_;
}

auto Codegen::LifetimeExtension::extends(ExpressionAST* expression) const
    -> bool {
  return std::ranges::contains(objects_.temporaries, expression);
}

auto Codegen::LifetimeExtension::extendsStatically(
    ExpressionAST* expression) const -> bool {
  return staticStorage_ && extends(expression);
}

auto Codegen::LifetimeExtension::temporaryStorage(ExpressionAST* temporary,
                                                  const Type* type,
                                                  SourceLocation loc)
    -> ir::ValueRef {
  auto semanticTemporary = temporary == referencedTemporary_
                               ? lifetime_extended_temporary(
                                     symbol_cast<VariableSymbol>(declaration_))
                               : nullptr;
  if (!extendsStatically(temporary)) {
    auto address = gen_.newTemp(type, loc);
    if (semanticTemporary) gen_.locals_[semanticTemporary] = address;
    return address;
  }
  auto address = staticTemporaryStorage(type, loc);
  if (semanticTemporary)
    gen_.globalOps_[semanticTemporary] = staticTemporaries_.back().second;
  return address;
}

auto Codegen::LifetimeExtension::staticTemporaryStorage(const Type* type,
                                                        SourceLocation loc)
    -> ir::ValueRef {
  auto global = gen_.findOrCreateReferenceTemporary(
      declaration_, type, staticStorage_, staticCount_++, loc);
  auto address = gen_.emitter_.addressOfSymbol(
      loc, gen_.emitter_.pointerType(gen_.convertType(type)),
      gen_.globalName(global));
  staticTemporaries_.emplace_back(address, global);
  return address;
}

auto Codegen::LifetimeExtension::extendsBackingArray(
    List<ExpressionAST*>* elements) const -> bool {
  return std::ranges::contains(objects_.backingArrays, elements);
}

auto Codegen::LifetimeExtension::backingArrayStorage(const Type* arrayType,
                                                     SourceLocation loc)
    -> ir::ValueRef {
  if (staticStorage_) return staticTemporaryStorage(arrayType, loc);
  return gen_.newTemp(arrayType, loc);
}

void Codegen::LifetimeExtension::extendObject(ir::ValueRef address,
                                              const Type* type,
                                              SourceLocation loc) {
  auto destructor = gen_.objectDestructor(type);
  auto shape = gen_.classSubobjectShape(type);
  if (!destructor || gen_.traits.has_trivial_destructor(shape->elementType))
    return;
  auto found =
      std::ranges::find(staticTemporaries_, address,
                        &std::pair<ir::ValueRef, ir::GlobalRef>::first);
  if (found == staticTemporaries_.end()) {
    gen_.addTemporaryCleanup(address, type);
    relocateCleanup(address);
    return;
  }
  gen_.emitGlobalVarDtorRegistration(declaration_, type,
                                     gen_.completeObjectDtor(destructor),
                                     found->second, loc);
}

void Codegen::LifetimeExtension::extend(ExpressionAST* expression,
                                        ir::ValueRef address) {
  if (!extends(expression)) return;
  relocateCleanup(address);
}

void Codegen::LifetimeExtension::relocateCleanup(ir::ValueRef address) {
  if (!targetScope_ || !address) return;
  for (auto i = gen_.cleanupStack_.size(); i > *targetScope_ + 1; --i) {
    auto& scope = gen_.cleanupStack_[i - 1];
    auto found = std::ranges::find(scope.entries, address,
                                   &CleanupScope::Entry::address);
    if (found == scope.entries.end()) continue;
    gen_.insertCleanupEntry(gen_.cleanupStack_[*targetScope_],
                            std::move(*found));
    gen_.eraseCleanupEntry(scope, found);
    return;
  }
}

Codegen::FullExpression::FullExpression(Codegen& gen, SourceLocation endLoc)
    : gen_(gen), endLoc_(endLoc) {
  gen_.pushFullExpressionCleanup();
}

Codegen::FullExpression::~FullExpression() { gen_.popCleanup(endLoc_); }

auto Codegen::takeResultObject(ExpressionAST* ast) -> ir::ValueRef {
  if (!ast || resultObjectOwner_ != ast) return {};
  resultObjectOwner_ = nullptr;
  resultObjectInitialized_ = true;
  return std::exchange(resultObjectAddress_, ir::ValueRef{});
}

auto Codegen::resultObjectSubobject() const -> Symbol* {
  return resultObjectSubobject_;
}

auto Codegen::emitIntoResultObject(ExpressionAST* owner, ExpressionAST* operand)
    -> ir::ValueRef {
  auto object = takeResultObject(owner);
  if (!object) return {};
  (void)emitPrvalueInto(object, owner->type, operand,
                        owner->firstSourceLocation(), resultObjectSubobject());
  return object;
}

auto Codegen::emitAggregateObject(ExpressionAST* owner, const Type* type,
                                  BracedInitListAST* initializer,
                                  SourceLocation loc) -> ir::ValueRef {
  auto object = takeResultObject(owner);
  auto subobject = object ? resultObjectSubobject() : nullptr;
  const bool ownsTemporary = !object;
  if (ownsTemporary) object = newTemp(type, loc);
  if (initializer) emitAggregateInit(object, type, initializer, {}, subobject);
  if (ownsTemporary) addTemporaryCleanup(object, type);
  return object;
}

auto Codegen::takeIndirectResultObject(ExpressionAST* ast,
                                       const FunctionType* functionType)
    -> ir::ValueRef {
  if (!ast || !functionType) return {};

  const auto abi = classifyClassValueAbi(functionType->returnType(),
                                         ClassValueAbiContext::Return);

  if (abi.kind != ClassValueAbi::Kind::Indirect) return {};

  return takeResultObject(ast);
}

auto Codegen::holdsClassValue(const Type* objectType) const -> bool {
  return traits.is_class_or_union(traits.remove_atomic(objectType));
}

auto Codegen::emitPrvalueInto(ir::ValueRef object, const Type* objectType,
                              ExpressionAST* ast, SourceLocation loc,
                              Symbol* subobject) -> bool {
  if (traits.is_reference(objectType)) {
    auto result = expression(ast);
    if (!result.value) return false;
    emitter_.store(loc, result.value, object, getAlignment(objectType));
    return true;
  }

  auto resultObject = ResultObject{*this, ast, object, subobject};

  auto result = expression(ast);

  if (resultObject.wasConsumed()) return true;
  if (!result.value) return false;

  auto objectIrType = convertType(objectType);
  auto value = result.value;

  const bool yieldedClassAddress =
      holdsClassValue(objectType) && emitter_.typeOf(value) != objectIrType &&
      (emitter_.typeKind(emitter_.typeOf(value)) == ir::TypeKind::Pointer);

  const auto storageSize = subobjectStorageSize(objectType, subobject);

  if (storageSize < getSize(objectType)) {
    if (!storageSize) return true;
    auto source = value;
    if (!yieldedClassAddress) {
      source = newTemp(objectType, loc);
      emitter_.store(loc, value, source, getAlignment(objectType));
    }
    emitter_.memcpy(loc, object, source, storageSize);
    return true;
  }

  if (yieldedClassAddress) {
    value = emitter_.load(loc, objectIrType, value, getAlignment(objectType));
  }

  emitter_.store(
      loc, value, object,
      objectAccess(objectType, addressAlignment(object, objectType)));

  return true;
}

Codegen::ResultObject::ResultObject(Codegen& gen, ExpressionAST* ast,
                                    ir::ValueRef address, Symbol* subobject)
    : gen_(gen),
      savedOwner_(std::exchange(gen.resultObjectOwner_, ast)),
      savedAddress_(std::exchange(gen.resultObjectAddress_, address)),
      savedInitialized_(std::exchange(gen.resultObjectInitialized_, false)),
      savedSubobject_(std::exchange(gen.resultObjectSubobject_, subobject)) {}

Codegen::ResultObject::~ResultObject() {
  gen_.resultObjectOwner_ = savedOwner_;
  gen_.resultObjectAddress_ = savedAddress_;
  gen_.resultObjectInitialized_ = savedInitialized_;
  gen_.resultObjectSubobject_ = savedSubobject_;
}

auto Codegen::ResultObject::wasConsumed() const -> bool {
  return gen_.resultObjectInitialized_;
}

auto Codegen::collectCleanupSnapshot(std::size_t targetDepth, bool exceptional)
    -> CleanupSnapshot {
  CleanupSnapshot snapshot;

  for (auto end = cleanupStack_.size(); end > targetDepth;) {
    auto begin = end - 1;
    while (begin > targetDepth && !cleanupStack_[begin].isFullExpression)
      --begin;
    const auto first = snapshot.size();
    for (auto i = begin; i < end; ++i) {
      for (const auto& entry : cleanupStack_[i].entries) {
        if (entry.exceptionalOnly && !exceptional) continue;
        snapshot.push_back(entry);
      }
    }
    std::ranges::sort(snapshot.begin() + first, snapshot.end(),
                      std::ranges::greater{}, &CleanupScope::Entry::sequence);
    end = begin;
  }

  return snapshot;
}

auto Codegen::structorReturnsThis(FunctionSymbol* symbol) -> bool {
  if (!symbol) return false;
  if (!symbol->isConstructor() && !name_cast<DestructorId>(symbol->name())) {
    return false;
  }
  if (symbol->isDeletingDtorVariant()) return false;
  return control()->memoryLayout()->structorsReturnThis();
}

auto Codegen::classifyClassValueAbi(const Type* type,
                                    ClassValueAbiContext context)
    -> ClassValueAbi {
  return cxx::classifyClassValueAbi(unit_, type, context);
}

auto Codegen::getSize(const Type* type) -> std::uint64_t {
  return control()->memoryLayout()->sizeOf(type).value_or(0);
}

auto Codegen::abiSlotAddress(SourceLocation loc, ir::ValueRef address,
                             const ClassValueAbiSlot& slot) -> ir::ValueRef {
  auto slotPtrType = emitter_.pointerType(convertType(slot.type));
  return displacedAddress(loc, slotPtrType, address,
                          static_cast<std::intmax_t>(slot.offset));
}

auto Codegen::abiCoerceStorage(SourceLocation loc, const Type* valueType,
                               const ClassValueAbi& abi, ir::ValueRef address)
    -> ir::ValueRef {
  if (getSize(valueType) >= abi.coerceSize) return address;

  auto byteType = emitter_.integerType(8);
  auto storageType = this->arrayType(byteType, abi.coerceSize);

  return emitter_.allocate(loc, emitter_.pointerType(storageType),
                           abi.coerceAlignment);
}

void Codegen::abiLoadClassValue(SourceLocation loc, const Type* valueType,
                                const ClassValueAbi& abi, ir::ValueRef address,
                                std::vector<ir::ValueRef>& values) {
  auto storage = abiCoerceStorage(loc, valueType, abi, address);
  if (storage != address)
    emitter_.memcpy(loc, storage, address, getSize(valueType));

  for (const auto& slot : abi.slots) {
    values.push_back(emitter_.load(loc, convertType(slot.type),
                                   abiSlotAddress(loc, storage, slot),
                                   getAlignment(slot.type)));
  }
}

void Codegen::abiStoreClassValue(SourceLocation loc, const Type* valueType,
                                 const ClassValueAbi& abi,
                                 std::span<const ir::ValueRef> values,
                                 ir::ValueRef address) {
  auto storage = abiCoerceStorage(loc, valueType, abi, address);

  for (std::size_t i = 0; i < values.size() && i < abi.slots.size(); ++i) {
    emitter_.store(loc, values[i], abiSlotAddress(loc, storage, abi.slots[i]),
                   getAlignment(abi.slots[i].type));
  }

  if (storage != address)
    emitter_.memcpy(loc, address, storage, getSize(valueType));
}

auto Codegen::classValueAddress(SourceLocation loc, const Type* type,
                                ir::ValueRef value) -> ir::ValueRef {
  if ((emitter_.typeKind(emitter_.typeOf(value)) == ir::TypeKind::Pointer))
    return value;
  auto temp = newTemp(type, loc);
  emitter_.store(loc, value, temp, getAlignment(type));
  return temp;
}

auto Codegen::classValueLoad(SourceLocation loc, const Type* type,
                             ir::ValueRef value) -> ir::ValueRef {
  auto expectedType = convertType(type);
  if (emitter_.typeOf(value) == expectedType) return value;
  if (emitter_.typeKind(emitter_.typeOf(value)) != ir::TypeKind::Pointer)
    return value;
  return emitter_.load(loc, expectedType, value, getAlignment(type));
}

void Codegen::abiLowerClassArgument(SourceLocation loc, const Type* paramType,
                                    const ClassValueAbi& abi,
                                    ir::ValueRef value,
                                    std::vector<ir::ValueRef>& args) {
  switch (abi.kind) {
    case ClassValueAbi::Kind::Direct:
      args.push_back(classValueLoad(loc, paramType, value));
      break;

    case ClassValueAbi::Kind::Empty:
      break;

    case ClassValueAbi::Kind::Indirect:
      args.push_back(classValueAddress(loc, paramType, value));
      break;

    case ClassValueAbi::Kind::Coerce:
      abiLoadClassValue(loc, paramType, abi,
                        classValueAddress(loc, paramType, value), args);
      break;
  }
}

auto Codegen::abiPrepareResult(SourceLocation loc, const Type* returnType,
                               std::vector<ir::TypeRef>& resultTypes,
                               ir::ValueRef resultObject) -> ir::ValueRef {
  if (traits.is_void(returnType)) return {};

  const auto abi =
      classifyClassValueAbi(returnType, ClassValueAbiContext::Return);

  switch (abi.kind) {
    case ClassValueAbi::Kind::Direct:
      resultTypes.push_back(convertType(returnType));
      return {};

    case ClassValueAbi::Kind::Coerce:
      for (const auto& slot : abi.slots)
        resultTypes.push_back(convertType(slot.type));
      return {};

    case ClassValueAbi::Kind::Empty:
      return {};

    case ClassValueAbi::Kind::Indirect:
      if (resultObject) return resultObject;
      return newTemp(returnType, loc);
  }

  return {};
}

auto Codegen::abiFinishResult(SourceLocation loc, const Type* returnType,
                              std::span<const ir::ValueRef> callResults,
                              ir::ValueRef sretTemp) -> ExpressionResult {
  if (traits.is_void(returnType)) return {};

  const auto abi =
      classifyClassValueAbi(returnType, ClassValueAbiContext::Return);

  auto loadFrom = [&](ir::ValueRef address) -> ExpressionResult {
    return {emitter_.load(loc, convertType(returnType), address,
                          getAlignment(returnType))};
  };

  switch (abi.kind) {
    case ClassValueAbi::Kind::Direct:
      return {ir::singleValue(callResults)};

    case ClassValueAbi::Kind::Indirect:
      if (!traits.is_class_or_union(returnType)) return loadFrom(sretTemp);
      return {sretTemp};

    case ClassValueAbi::Kind::Coerce: {
      auto temp = newTemp(returnType, loc);
      abiStoreClassValue(loc, returnType, abi, callResults, temp);
      return loadFrom(temp);
    }

    case ClassValueAbi::Kind::Empty:
      return loadFrom(newTemp(returnType, loc));
  }

  return {};
}

namespace {
auto classDefinition(ClassSymbol* classSymbol) -> ClassSymbol* {
  return classSymbol ? classSymbol->resolvedDefinition() : nullptr;
}

auto findBaseClassPath(ClassSymbol* from, ClassSymbol* target,
                       std::vector<BaseClassSymbol*>& path) -> bool {
  for (auto base : from->baseClasses()) {
    auto baseClass = classDefinition(symbol_cast<ClassSymbol>(base->symbol()));
    if (!baseClass) continue;
    path.push_back(base);
    if (baseClass == target) return true;
    if (findBaseClassPath(baseClass, target, path)) return true;
    path.pop_back();
  }
  return false;
}
}  // namespace

auto Codegen::emitVirtualBaseAddress(SourceLocation loc, ir::ValueRef objectPtr,
                                     ClassSymbol* fromClass,
                                     ClassSymbol* vbaseClass) -> ir::ValueRef {
  std::int64_t words = 0;
  if (auto fromVTable = fromClass->vtableLayout())
    words = fromVTable->primary().offsetWordsBeforeAddressPoint(vbaseClass);

  const auto wordSize =
      static_cast<std::int64_t>(control()->memoryLayout()->sizeOfPointer());
  const auto slotByteOffset = -wordSize * words;

  auto i8Type = emitter_.integerType(8);
  auto i8PtrType =
      emitter_.rebindPointerType(emitter_.typeOf(objectPtr), i8Type);

  auto objectI8 = emitter_.bitcast(loc, i8PtrType, objectPtr);
  auto adjusted = adjustByVtableWord(loc, objectI8, slotByteOffset);

  auto vbasePtrType = emitter_.rebindPointerType(
      emitter_.typeOf(objectPtr), convertType(vbaseClass->type()));
  return emitter_.bitcast(loc, vbasePtrType, adjusted);
}

auto Codegen::adjustByVtableWord(SourceLocation loc, ir::ValueRef objectPtrI8,
                                 std::int64_t byteOffset) -> ir::ValueRef {
  auto i8Type = emitter_.integerType(8);
  auto i8PtrType = emitter_.pointerType(i8Type);

  const auto wordSize = pointerSize();
  auto wordType = pointerSizedIntType();

  auto vptr =
      emitter_.load(loc, i8PtrType, vptrAddress(loc, objectPtrI8), wordSize);

  auto offsetConstOp = emitter_.constantInt(loc, wordType, byteOffset);
  auto slotAddr = emitter_.pointerAdd(loc, i8PtrType, vptr, offsetConstOp);
  auto wordPtrType = emitter_.pointerType(wordType);
  auto slotPtr = emitter_.bitcast(loc, wordPtrType, slotAddr);
  auto word = emitter_.load(loc, wordType, slotPtr, wordSize);

  return emitter_.pointerAdd(loc, emitter_.typeOf(objectPtrI8), objectPtrI8,
                             word);
}

auto Codegen::emitBaseClassAddress(SourceLocation loc, ir::ValueRef objectPtr,
                                   ClassSymbol* fromClass,
                                   ClassSymbol* targetClass) -> ir::ValueRef {
  if (!objectPtr || !fromClass || !targetClass) return objectPtr;
  if (!(emitter_.typeKind(emitter_.typeOf(objectPtr)) == ir::TypeKind::Pointer))
    return objectPtr;

  fromClass = classDefinition(fromClass);
  targetClass = classDefinition(targetClass);
  if (fromClass == targetClass) return objectPtr;

  std::vector<BaseClassSymbol*> path;
  if (!findBaseClassPath(fromClass, targetClass, path)) return objectPtr;

  auto current = objectPtr;
  auto currentClass = fromClass;

  for (auto step : path) {
    auto baseClass = classDefinition(symbol_cast<ClassSymbol>(step->symbol()));

    if (step->isVirtual()) {
      current = emitVirtualBaseAddress(loc, current, currentClass, baseClass);
    } else {
      current = baseSubobjectAddress(loc, current, currentClass, baseClass);
    }

    currentClass = baseClass;
  }

  return current;
}

auto Codegen::baseClassPathChangesAddress(ClassSymbol* derivedClass,
                                          ClassSymbol* baseClass) -> bool {
  derivedClass = classDefinition(derivedClass);
  baseClass = classDefinition(baseClass);
  if (derivedClass == baseClass) return false;

  std::vector<BaseClassSymbol*> path;
  if (!findBaseClassPath(derivedClass, baseClass, path)) return false;

  auto currentClass = derivedClass;
  for (auto step : path) {
    auto stepClass = classDefinition(symbol_cast<ClassSymbol>(step->symbol()));
    if (step->isVirtual()) return true;
    if (auto layout = currentClass->layout()) {
      auto baseInfo = layout->getBaseInfo(stepClass);
      if (baseInfo && baseInfo->offset != 0) return true;
    }
    currentClass = stepClass;
  }
  return false;
}

auto Codegen::emitNullPreservingClassAddress(SourceLocation loc,
                                             ir::ValueRef pointer,
                                             ClassSymbol* fromClass,
                                             ClassSymbol* targetClass,
                                             ClassPointerConversion conversion)
    -> ir::ValueRef {
  const auto isUpcast = conversion == ClassPointerConversion::kDerivedToBase;
  const auto derivedClass = isUpcast ? fromClass : targetClass;
  const auto baseClass = isUpcast ? targetClass : fromClass;

  if (!baseClassPathChangesAddress(derivedClass, baseClass)) {
    if (isUpcast)
      return emitBaseClassAddress(loc, pointer, fromClass, targetClass);
    return emitDerivedClassAddress(loc, pointer, fromClass, targetClass);
  }

  auto wordType = pointerSizedIntType();
  auto address = emitter_.pointerToInt(loc, wordType, pointer);
  auto isNull = emitter_.compareInt(loc, ir::IntPredicate::Equal, address,
                                    emitter_.constantInt(loc, wordType, 0));

  auto adjustBlock = newBlock();
  auto nullBlock = newBlock();
  auto resultBlock = newBlock();
  emitter_.condBranch(loc, isNull, nullBlock, adjustBlock);

  emitter_.setInsertionBlock(adjustBlock);
  auto adjusted =
      isUpcast ? emitBaseClassAddress(loc, pointer, fromClass, targetClass)
               : emitDerivedClassAddress(loc, pointer, fromClass, targetClass);
  auto resultType = emitter_.typeOf(adjusted);
  auto result = emitter_.addBlockParameter(resultBlock, resultType, loc);
  emitter_.branch(loc, resultBlock, {&adjusted, 1});

  emitter_.setInsertionBlock(nullBlock);
  auto nullPointer =
      emitter_.constant(loc, resultType, ir::Initializer::null());
  emitter_.branch(loc, resultBlock, {&nullPointer, 1});

  emitter_.setInsertionBlock(resultBlock);
  return result;
}

auto Codegen::emitDerivedClassAddress(SourceLocation loc,
                                      ir::ValueRef objectPtr,
                                      ClassSymbol* fromClass,
                                      ClassSymbol* targetClass)
    -> ir::ValueRef {
  if (!objectPtr || !fromClass || !targetClass) return objectPtr;
  if (!(emitter_.typeKind(emitter_.typeOf(objectPtr)) == ir::TypeKind::Pointer))
    return objectPtr;

  fromClass = classDefinition(fromClass);
  targetClass = classDefinition(targetClass);
  if (fromClass == targetClass) return objectPtr;

  std::vector<BaseClassSymbol*> path;
  if (!findBaseClassPath(targetClass, fromClass, path)) return objectPtr;

  std::int64_t byteOffset = 0;
  auto currentClass = targetClass;

  for (auto step : path) {
    auto baseClass = classDefinition(symbol_cast<ClassSymbol>(step->symbol()));
    if (step->isVirtual())
      cxx_runtime_error("base-to-derived conversion through a virtual base");

    if (auto layout = currentClass->layout()) {
      if (auto baseInfo = layout->getBaseInfo(baseClass))
        byteOffset += static_cast<std::int64_t>(baseInfo->offset);
    }

    currentClass = baseClass;
  }

  auto derivedPtrType = emitter_.rebindPointerType(
      emitter_.typeOf(objectPtr), convertType(targetClass->type()));
  return displacedAddress(loc, derivedPtrType, objectPtr, -byteOffset);
}

auto Codegen::makeMemberFunctionPointer(
    SourceLocation loc, const MemberFunctionPointerType* pointerType,
    ir::ValueRef pointerField, ir::ValueRef adjustmentField) -> ir::ValueRef {
  auto representation = convertType(pointerType);

  ir::ValueRef value = emitter_.zero(loc, representation);
  value = emitter_.insertValue(loc, representation, value, pointerField,
                               static_cast<std::int64_t>(0));
  return emitter_.insertValue(loc, representation, value, adjustmentField,
                              static_cast<std::int64_t>(1));
}

auto Codegen::memberFunctionPointerFields(
    SourceLocation loc, const MemberFunctionPointerType* pointerType,
    ir::ValueRef value) -> std::pair<ir::ValueRef, ir::ValueRef> {
  auto wordType = pointerSizedIntType();
  const auto alignment = static_cast<int>(pointerSize());

  auto address = value;
  if (!(emitter_.typeKind(emitter_.typeOf(address)) == ir::TypeKind::Pointer)) {
    auto ptrType = emitter_.pointerType(convertType(pointerType));
    auto temp = emitter_.allocate(loc, ptrType, alignment);
    emitter_.store(loc, value, temp, alignment);
    address = temp;
  }

  auto load = [&](std::uint32_t index) -> ir::ValueRef {
    auto fieldPtrType = emitter_.pointerType(wordType);
    auto fieldPtr = emitter_.memberAddress(loc, fieldPtrType, address, index);
    return emitter_.load(loc, wordType, fieldPtr, alignment);
  };

  return {load(0), load(1)};
}

auto Codegen::emitMemberFunctionPointerValue(
    SourceLocation loc, const MemberFunctionPointerType* pointerType,
    FunctionSymbol* function, std::int64_t adjustmentBytes) -> ir::ValueRef {
  auto wordType = pointerSizedIntType();

  auto constantWord = [&](std::int64_t word) -> ir::ValueRef {
    return emitter_.constantLiteral(
        loc, wordType, ir::Initializer::integerValue(wordType, word));
  };

  auto adjustmentField = adjustmentBytes * 2;
  ir::ValueRef pointerField;

  if (!function) {
    pointerField = constantWord(0);
    adjustmentField = 0;
  } else if (function->isVirtual()) {
    adjustmentField |= 1;
    pointerField = constantWord(vtableSlotIndex(function) * pointerSize());
  } else {
    auto funcOp = findOrCreateFunction(function);
    auto funcPtrType = convertType(control()->getPointerType(function->type()));
    auto funcAddress =
        emitter_.addressOfSymbol(loc, funcPtrType, this->functionName(funcOp));
    pointerField = emitter_.pointerToInt(loc, wordType, funcAddress);
  }

  return makeMemberFunctionPointer(loc, pointerType, pointerField,
                                   constantWord(adjustmentField));
}

auto Codegen::computeFunctionSignature(FunctionSymbol* functionSymbol)
    -> ir::TypeRef {
  const auto functionType = loweredFunctionType(functionSymbol);
  if (!functionType) return {};
  return computeFunctionSignature(functionType, functionSymbol);
}

auto Codegen::computeFunctionSignature(const FunctionType* functionType,
                                       FunctionSymbol* functionSymbol)
    -> ir::TypeRef {
  return computeFunctionAbi(functionType, functionSymbol).signature;
}

auto Codegen::variadicCalleeType(std::span<const ir::ValueRef> args,
                                 std::size_t ellipsisArgumentCount,
                                 std::span<const ir::TypeRef> results)
    -> ir::TypeRef {
  std::vector<ir::TypeRef> fixedParameters;
  const auto fixedCount = args.size() - ellipsisArgumentCount;
  for (std::size_t i = 0; i < fixedCount; ++i)
    fixedParameters.push_back(emitter_.typeOf(args[i]));
  return emitter_.functionType(fixedParameters, results, /*isVariadic=*/true);
}

auto Codegen::scalarExtensionAbi(const Type* type) const -> ir::ParameterAbi {
  if (!control()->memoryLayout()->extendsPromotableIntegersAtCalls()) return {};
  const auto integerType = traits.remove_cv(traits.underlying_type(type));
  if (!isPassedWidenedToInt(integerType)) return {};
  if (traits.integral_representation(integerType)->isSigned)
    return {.kind = ir::ParameterAbiKind::SignExtend};
  return {.kind = ir::ParameterAbiKind::ZeroExtend};
}

auto Codegen::isPassedWidenedToInt(const Type* integerType) const -> bool {
  if (!traits.is_integral(integerType)) return false;
  if (type_cast<BitIntType>(integerType) ||
      type_cast<UnsignedBitIntType>(integerType)) {
    const auto intWidth =
        traits.integral_representation(control()->getIntType());
    return traits.integral_representation(integerType)->bits < intWidth->bits;
  }
  return !traits.is_same(traits.promoted_integer_type(integerType),
                         integerType);
}

struct Codegen::ImplicitObjectArgumentType {
  Codegen& gen;

  template <typename T>
  [[nodiscard]] auto operator()(T*) -> ir::TypeRef {
    return {};
  }

  [[nodiscard]] auto operator()(FunctionSymbol* function) -> ir::TypeRef {
    if (!function->isImplicitObjectMemberFunction()) return {};
    return gen.emitter_.pointerType(
        gen.convertType(function->parent()->type()));
  }

  [[nodiscard]] auto operator()(BlockLiteralSymbol*) -> ir::TypeRef {
    return gen.emitter_.pointerType(gen.emitter_.integerType(8));
  }
};

auto Codegen::implicitObjectArgumentType(ScopeSymbol* definition)
    -> ir::TypeRef {
  if (!definition) return {};
  return visit(ImplicitObjectArgumentType{*this}, definition);
}

auto Codegen::loweredFunctionType(FunctionSymbol* function) const
    -> const FunctionType* {
  auto type = type_cast<FunctionType>(function->type());
  if (!type || !function->omitsInheritedConstructorInvocation()) return type;
  return control()->getFunctionType(type->returnType(), {},
                                    /*isVariadic=*/false, type->cvQualifiers(),
                                    type->refQualifier(),
                                    type->exceptionSpecification());
}

auto Codegen::computeFunctionAbi(const FunctionType* functionType,
                                 FunctionSymbol* functionSymbol)
    -> FunctionAbi {
  return computeFunctionAbi(functionType, functionSymbol,
                            implicitObjectArgumentType(functionSymbol));
}

auto Codegen::calleeAbi(const FunctionType* functionType,
                        FunctionSymbol* symbol,
                        const ExpressionResult& thisValue) -> FunctionAbi {
  if (symbol) return computeFunctionAbi(functionType, symbol);
  ir::TypeRef implicitObjectArgumentType;
  if (thisValue.value)
    implicitObjectArgumentType = emitter_.typeOf(thisValue.value);
  return computeFunctionAbi(functionType, nullptr, implicitObjectArgumentType);
}

auto Codegen::computeFunctionAbi(const FunctionType* functionType,
                                 FunctionSymbol* functionSymbol,
                                 ir::TypeRef implicitObjectArgumentType)
    -> FunctionAbi {
  FunctionAbi abi;

  const auto returnType = functionType->returnType();
  const auto returnAbi =
      classifyClassValueAbi(returnType, ClassValueAbiContext::Return);

  std::vector<ir::TypeRef> inputTypes;
  std::vector<ir::TypeRef> resultTypes;

  bool hasParameterAttribute = false;

  auto addInput = [&](ir::TypeRef type, ir::ParameterAbi parameter = {}) {
    inputTypes.push_back(type);
    hasParameterAttribute |= parameter.kind != ir::ParameterAbiKind::Default;
    abi.parameters.push_back(parameter);
  };

  const bool returnsThis =
      functionSymbol && structorReturnsThis(functionSymbol);

  if (returnAbi.kind == ClassValueAbi::Kind::Indirect) {
    auto returnIrType = convertType(returnType);
    addInput(emitter_.pointerType(returnIrType),
             returnsThis
                 ? ir::ParameterAbi{}
                 : ir::ParameterAbi{.kind = ir::ParameterAbiKind::StructReturn,
                                    .indirectType = returnIrType,
                                    .alignment = returnAbi.indirectAlignment});
  }

  if (implicitObjectArgumentType) {
    addInput(implicitObjectArgumentType);
    if (takesVTTParameter(functionSymbol)) {
      auto i8PtrType = emitter_.pointerType(emitter_.integerType(8));
      addInput(emitter_.pointerType(i8PtrType));
    }
  }

  abi.arguments =
      classifyFunctionParametersAbi(unit_, functionType, inputTypes.size());
  auto parameterIndex = std::size_t{0};
  for (auto paramTy : functionType->parameterTypes()) {
    const auto& paramAbi = abi.arguments[parameterIndex++];

    switch (paramAbi.kind) {
      case ClassValueAbi::Kind::Direct:
        addInput(convertType(paramTy), scalarExtensionAbi(paramTy));
        break;

      case ClassValueAbi::Kind::Empty:
        break;

      case ClassValueAbi::Kind::Coerce:
        for (const auto& slot : paramAbi.slots)
          addInput(convertType(slot.type));
        break;

      case ClassValueAbi::Kind::Indirect: {
        auto paramIrType = convertType(paramTy);
        addInput(emitter_.pointerType(paramIrType),
                 paramAbi.passedInMemory
                     ? ir::ParameterAbi{.kind = ir::ParameterAbiKind::ByValue,
                                        .indirectType = paramIrType,
                                        .alignment = paramAbi.indirectAlignment}
                     : ir::ParameterAbi{});
        break;
      }
    }
  }

  if (returnsThis) {
    resultTypes.push_back(inputTypes.front());
  } else if (!traits.is_void(returnType)) {
    switch (returnAbi.kind) {
      case ClassValueAbi::Kind::Direct:
        resultTypes.push_back(convertType(returnType));
        abi.resultAbi = scalarExtensionAbi(returnType);
        break;
      case ClassValueAbi::Kind::Coerce:
        for (const auto& slot : returnAbi.slots)
          resultTypes.push_back(convertType(slot.type));
        break;
      case ClassValueAbi::Kind::Indirect:
      case ClassValueAbi::Kind::Empty:
        break;
    }
  }

  if (!hasParameterAttribute) abi.parameters.clear();

  abi.signature = emitter_.functionType(inputTypes, resultTypes,
                                        functionType->isVariadic());

  return abi;
}

auto Codegen::implicitLocation(SourceLocation loc) const -> SourceLocation {
  if (loc) return loc;
  if (!currentFunctionSymbol_) return loc;
  return currentFunctionSymbol_->location();
}

auto Codegen::declareFunction(SourceLocation loc, const ir::FunctionInfo& info)
    -> ir::FunctionRef {
  auto function = emitter_.declareFunction(loc, info);
  if (function) {
    functionNames_[function] = info.name;
    functionTypes_[function] = info.type;
  }
  return function;
}

auto Codegen::findFunction(std::string_view name) -> ir::FunctionRef {
  auto function = emitter_.findFunction(name);
  if (function) functionNames_[function] = name;
  return function;
}

auto Codegen::functionName(ir::FunctionRef function) const -> std::string_view {
  auto it = functionNames_.find(function);
  return it == functionNames_.end() ? std::string_view{} : it->second;
}

auto Codegen::functionType(ir::FunctionRef function) const -> ir::TypeRef {
  auto it = functionTypes_.find(function);
  return it == functionTypes_.end() ? ir::TypeRef{} : it->second;
}

auto Codegen::declareGlobal(SourceLocation loc, const ir::GlobalInfo& info)
    -> ir::GlobalRef {
  auto global = emitter_.declareGlobal(loc, info);
  if (global) globalNames_[global] = info.name;
  return global;
}

auto Codegen::findGlobal(std::string_view name) -> ir::GlobalRef {
  auto global = emitter_.findGlobal(name);
  if (global) globalNames_[global] = name;
  return global;
}

auto Codegen::globalName(ir::GlobalRef global) const -> std::string_view {
  auto it = globalNames_.find(global);
  return it == globalNames_.end() ? std::string_view{} : it->second;
}

auto Codegen::emittedFunctionSymbol(FunctionSymbol* functionSymbol)
    -> FunctionSymbol* {
  if (functionSymbol->isSpecialization()) return functionSymbol;
  return functionSymbol->canonical();
}

void Codegen::emitGlobalStructors() {
  auto byDeclaration = [](const GlobalStructor& left,
                          const GlobalStructor& right) {
    return left.function->location().index() <
           right.function->location().index();
  };
  std::ranges::stable_sort(globalConstructors_, byDeclaration);
  std::ranges::stable_sort(globalDestructors_, byDeclaration);
  for (const auto& entry : globalConstructors_)
    emitter_.globalConstructor(entry.location, entry.ref, entry.priority);
  for (const auto& entry : globalDestructors_)
    emitter_.globalDestructor(entry.location, entry.ref, entry.priority);
  globalConstructors_.clear();
  globalDestructors_.clear();
}

auto Codegen::findOrCreateFunction(FunctionSymbol* functionSymbol)
    -> ir::FunctionRef {
  auto emittedSymbol = emittedFunctionSymbol(functionSymbol);

  if (auto it = funcOps_.find(emittedSymbol); it != funcOps_.end()) {
    return it->second;
  }

  const auto functionType = loweredFunctionType(emittedSymbol);
  if (!functionType) {
    return {};
  }

  auto functionAbi = computeFunctionAbi(functionType, emittedSymbol);

  const auto structorForm = completeObjectStructor(functionSymbol);

  ExternalNameEncoder encoder{unit_};
  if (structorForm == CompleteObjectStructor::kBase)
    encoder.setStructorVariant(ExternalNameEncoder::StructorVariant::Base);
  auto name = encoder.encode(emittedSymbol);

  std::string baseObjectAliasee;
  if (structorForm == CompleteObjectStructor::kAliasOfBase)
    baseObjectAliasee = *baseObjectStructorName(emittedSymbol);

  std::string_view aliasee = baseObjectAliasee;
  if (auto attribute =
          attributeArgument(emittedSymbol->attributes(), AttributeKind::kAlias))
    aliasee = attribute->name();

  auto visibility = emittedSymbol->hasHiddenVisibility()
                        ? ir::Visibility::Hidden
                        : ir::Visibility::Default;

  if (auto existingFunc = findFunction(name)) {
    if (emittedSymbol->resolvedDefinition()->isDefined()) {
      for (const auto& [previous, function] : funcOps_) {
        if (function != existingFunc ||
            !previous->resolvedDefinition()->isDefined())
          continue;
        if (traits.is_same(previous->type(), emittedSymbol->type())) continue;
        unit_->error(
            emittedSymbol->location(),
            std::format(
                "definition has the same mangled name '{}' as another function",
                name));
        unit_->note(previous->location(), "previous definition is here");
        return existingFunc;
      }
    }
    functionTypes_[existingFunc] = functionAbi.signature;
    funcOps_.insert_or_assign(emittedSymbol, existingFunc);
    if (!aliasee.empty()) emitter_.setFunctionAliasee(existingFunc, aliasee);
    if (auto aliasName = aliasNameOf(emittedSymbol)) {
      (void)findOrCreateSecondaryFunctionName(emittedSymbol, *aliasName, name);
    }
    enqueueFunctionBody(emittedSymbol);
    return existingFunc;
  }

  const auto loc = functionSymbol->location();

  auto guard = ir::InsertionGuard(emitter_);

  emitter_.setModuleInsertionPoint(true);

  auto inlineKind = functionInlineKind(emittedSymbol);

  auto linkage = symbolLinkage(emittedSymbol);

  auto identifierName = [](const Identifier* id) -> std::string_view {
    return id ? id->name() : std::string_view{};
  };

  std::optional<ir::KernelInfo> kernel;
  if (auto workgroup = emittedSymbol->kernelWorkgroupSize()) {
    kernel = ir::KernelInfo{workgroup->x, workgroup->y, workgroup->z, {}, {}};
    auto parameters = emittedSymbol->parameters();
    for (std::uint32_t index = 0; index < parameters.size(); ++index) {
      auto parameter = parameters[index];
      auto binding = parameter->kernelParameterBinding();
      if (!binding) continue;
      if (auto id = std::get_if<KernelInvocationId>(&*binding)) {
        kernel->invocationIds.push_back({
            .parameter = index,
            .kind = invocationIdKind(id->kind),
        });
        continue;
      }
      kernel->buffers.push_back(kernelBufferInfo(
          traits, parameter, index, std::get<KernelBufferBinding>(*binding)));
    }
  }

  auto func = this->declareFunction(
      loc, ir::FunctionInfo{
               .name = name,
               .type = functionAbi.signature,
               .linkage = linkage,
               .visibility = visibility,
               .inlineKind = inlineKind,
               .aliasee = aliasee,
               .importModule = identifierName(emittedSymbol->importModule()),
               .importName = identifierName(emittedSymbol->importName()),
               .exportName = identifierName(emittedSymbol->exportName()),
               .isUsed = emittedSymbol->isUsed(),
               .parameters = functionAbi.parameters,
               .resultAbi = functionAbi.resultAbi,
               .section = sectionNameOf(emittedSymbol),
               .kernel = std::move(kernel)});

  funcOps_.insert_or_assign(emittedSymbol, func);

  if (auto priority = emittedSymbol->constructorPriority())
    globalConstructors_.push_back({emittedSymbol, func, loc, *priority});

  if (auto priority = emittedSymbol->destructorPriority())
    globalDestructors_.push_back({emittedSymbol, func, loc, *priority});

  if (auto aliasName = aliasNameOf(emittedSymbol)) {
    (void)findOrCreateSecondaryFunctionName(emittedSymbol, *aliasName, name);
  }

  enqueueFunctionBody(emittedSymbol);

  return func;
}

auto Codegen::baseObjectStructorName(FunctionSymbol* functionSymbol)
    -> std::optional<std::string> {
  auto emittedSymbol = emittedFunctionSymbol(functionSymbol);

  if (!emittedSymbol->hasBaseObjectVariant()) return std::nullopt;

  ExternalNameEncoder encoder{unit_};
  encoder.setStructorVariant(ExternalNameEncoder::StructorVariant::Base);
  return encoder.encode(emittedSymbol);
}

auto Codegen::aliasNameOf(FunctionSymbol* emittedSymbol)
    -> std::optional<std::string> {
  if (auto alias = emittedSymbol->aliasName()) {
    return std::string{alias->name()};
  }

  return std::nullopt;
}

auto Codegen::findOrCreateSecondaryFunctionName(FunctionSymbol* functionSymbol,
                                                std::string_view name,
                                                std::string_view aliaseeName,
                                                std::string_view comdat)
    -> ir::FunctionRef {
  auto emittedSymbol = emittedFunctionSymbol(functionSymbol);

  if (auto existingFunc = findFunction(name)) {
    if (!aliaseeName.empty() && !emitter_.functionHasBody(existingFunc)) {
      emitter_.setFunctionAliasee(existingFunc, aliaseeName);
    }
    return existingFunc;
  }

  const auto functionType = loweredFunctionType(emittedSymbol);
  if (!functionType) return {};

  auto functionAbi = computeFunctionAbi(functionType, emittedSymbol);

  auto visibility = ir::Visibility::Default;
  if (emittedSymbol->hasHiddenVisibility()) visibility = ir::Visibility::Hidden;

  auto inlineKind = functionInlineKind(emittedSymbol);

  auto guard = ir::InsertionGuard(emitter_);
  emitter_.setModuleInsertionPoint(true);

  return this->declareFunction(
      emittedSymbol->location(),
      ir::FunctionInfo{.name = name,
                       .type = functionAbi.signature,
                       .linkage = symbolLinkage(emittedSymbol),
                       .visibility = visibility,
                       .inlineKind = inlineKind,
                       .aliasee = aliaseeName,
                       .isUsed = emittedSymbol->isUsed(),
                       .parameters = functionAbi.parameters,
                       .resultAbi = functionAbi.resultAbi,
                       .comdat = comdat});
}

auto Codegen::completeObjectStructor(FunctionSymbol* functionSymbol)
    -> CompleteObjectStructor {
  auto emittedSymbol = emittedFunctionSymbol(functionSymbol);
  if (!emittedSymbol->hasBaseObjectVariant())
    return CompleteObjectStructor::kSeparateBody;
  if (!control()->memoryLayout()->aliasesStructorVariants() ||
      !emitsFunctionBody(emittedSymbol)) {
    if (type_cast<FunctionType>(emittedSymbol->type())->isVariadic())
      return CompleteObjectStructor::kDuplicatedBody;
    return CompleteObjectStructor::kSeparateBody;
  }
  switch (symbolLinkage(emittedSymbol)) {
    case ir::Linkage::Internal:
    case ir::Linkage::LinkOnceODR:
    case ir::Linkage::AvailableExternally:
      return CompleteObjectStructor::kBase;
    default:
      return CompleteObjectStructor::kAliasOfBase;
  }
}

auto Codegen::findOrCreateFunctionBody(FunctionSymbol* functionSymbol)
    -> ir::FunctionRef {
  if (completeObjectStructor(functionSymbol) ==
      CompleteObjectStructor::kAliasOfBase)
    return findOrCreateBaseObjectStructor(functionSymbol);
  return findOrCreateFunction(functionSymbol);
}

auto Codegen::findOrCreateBaseObjectStructor(FunctionSymbol* functionSymbol)
    -> ir::FunctionRef {
  auto func = findOrCreateFunction(functionSymbol);
  if (!func) return func;

  auto name = baseObjectStructorName(functionSymbol);
  if (!name) return func;

  if (!findFunction(*name))
    referencedBaseObjectStructors_.push_back(functionSymbol);

  return findOrCreateSecondaryFunctionName(functionSymbol, *name, {},
                                           structorComdatName(functionSymbol));
}

auto Codegen::structorComdatName(FunctionSymbol* functionSymbol)
    -> std::string {
  if (completeObjectStructor(functionSymbol) !=
      CompleteObjectStructor::kAliasOfBase)
    return {};
  auto emittedSymbol = emittedFunctionSymbol(functionSymbol);
  auto linkage = symbolLinkage(emittedSymbol);
  if (linkage != ir::Linkage::Weak && linkage != ir::Linkage::WeakODR)
    return {};
  ExternalNameEncoder encoder{unit_};
  encoder.setStructorVariant(ExternalNameEncoder::StructorVariant::Comdat);
  return encoder.encode(emittedSymbol);
}

void Codegen::emitBaseObjectStructor(FunctionSymbol* functionSymbol,
                                     ir::FunctionRef completeObjectFunc) {
  if (completeObjectStructor(functionSymbol) !=
      CompleteObjectStructor::kSeparateBody)
    return;

  auto name = baseObjectStructorName(functionSymbol);
  if (!name) return;

  auto baseObjectFunc =
      findOrCreateSecondaryFunctionName(functionSymbol, *name, {});
  if (!baseObjectFunc) return;
  if (emitter_.functionHasBody(baseObjectFunc)) return;

  auto emittedSymbol = emittedFunctionSymbol(functionSymbol);

  auto guard = ir::InsertionGuard(emitter_);
  emitter_.setModuleInsertionPoint(true);

  emitForwardingBody(baseObjectFunc, emittedSymbol, completeObjectFunc, {}, {});
}

namespace {

[[nodiscard]] auto instantiatesExplicitlySpecializedMember(
    FunctionSymbol* definition) -> bool {
  if (!definition->isExplicitlySpecialized()) return false;
  return !definition->isExplicitSpecialization();
}

}  // namespace

auto Codegen::emitsFunctionBody(FunctionSymbol* symbol) -> bool {
  auto target = emittedFunctionSymbol(symbol)->resolvedDefinition();
  if (!target->declaration()) return false;
  if (instantiatesExplicitlySpecializedMember(target)) return false;
  if (target->isStructorVariant() && !definesFunctionBody(target)) return false;
  if (target->isAlwaysInline()) return true;
  return !is_explicit_instantiation_declaration_only(
      unit_, structorPrincipalOrSelf(target));
}

auto Codegen::completeObjectVariantToEmit(FunctionSymbol* structor)
    -> FunctionSymbol* {
  auto variant = structor->canonical()->completeObjectVariant();
  if (!variant || hasDiscardableLinkage(structor)) return nullptr;
  return variant;
}

void Codegen::enqueueFunctionBody(FunctionSymbol* symbol) {
  if (!emitsFunctionBody(symbol)) return;
  auto target = emittedFunctionSymbol(symbol)->resolvedDefinition();
  if (!enqueuedFunctions_.insert(target).second) return;
  pendingFunctions_.push_back(target);
}

void Codegen::processPendingFunctions() {
  while (!pendingFunctions_.empty()) {
    auto sym = pendingFunctions_.back();
    pendingFunctions_.pop_back();

    auto target = sym->resolvedDefinition();

    if (auto funcDecl = target->declaration()) {
      (void)declaration(funcDecl);
    }

    emitAdjustingEntryPoints(sym);

    if (auto deletingDtor = sym->deletingDtorVariant())
      (void)findOrCreateFunction(deletingDtor);

    if (auto completeObject = completeObjectVariantToEmit(sym))
      (void)findOrCreateFunction(completeObject);

    if (auto classSymbol = classRequiringVTable(sym))
      generateVTable(classSymbol);
  }

  for (std::size_t i = 0; i < referencedBaseObjectStructors_.size(); ++i) {
    auto structor = referencedBaseObjectStructors_[i];
    auto target = emittedFunctionSymbol(structor)->resolvedDefinition();
    if (!enqueuedFunctions_.contains(target)) continue;
    emitBaseObjectStructor(structor, findOrCreateFunction(structor));
  }
}

auto Codegen::isMaterializedTemporary(Symbol* symbol) -> bool {
  auto variable = symbol_cast<VariableSymbol>(symbol);
  if (!variable) return false;
  if (variable->isTemplateParameterObject()) return false;
  return variable->lifetimeExtendingDeclaration() || !variable->parent();
}

void Codegen::assignReferenceTemporaries(const ReferenceTemporary& owner,
                                         const ConstValue& value,
                                         std::size_t& count) {
  if (auto list = std::get_if<std::shared_ptr<InitializerList>>(&value)) {
    for (const auto& [element, type] : (*list)->initializedElements())
      assignReferenceTemporaries(owner, element, count);
    if ((*list)->hasFiller())
      assignReferenceTemporaries(owner, std::get<0>((*list)->filler()), count);
    return;
  }

  if (auto object = std::get_if<std::shared_ptr<ConstObject>>(&value)) {
    for (const auto& member : (*object)->members())
      assignReferenceTemporaries(owner, member.value, count);
    return;
  }

  auto address = std::get_if<std::shared_ptr<ConstAddress>>(&value);
  if (!address) return;
  auto temporary = symbol_cast<VariableSymbol>((*address)->symbol());
  if (!isMaterializedTemporary(temporary)) return;
  auto temporaryName = owner;
  temporaryName.index = count;
  if (!referenceTemporaries_.try_emplace(temporary, std::move(temporaryName))
           .second)
    return;
  ++count;
  if (auto nested = temporary->constValue())
    assignReferenceTemporaries(owner, *nested, count);
}

void Codegen::assignReferenceTemporaries(
    Symbol* owner, ir::Linkage linkage,
    const std::optional<ConstValue>& value) {
  if (!value || isMaterializedTemporary(owner)) return;
  std::size_t count = 0;
  assignReferenceTemporaries(
      ReferenceTemporary{.owner = owner,
                         .linkage = referenceTemporaryLinkage(linkage)},
      *value, count);
}

auto Codegen::referenceTemporaryLinkage(ir::Linkage ownerLinkage)
    -> ir::Linkage {
  if (ownerLinkage == ir::Linkage::External) return ir::Linkage::Internal;
  return ownerLinkage;
}

auto Codegen::globalSymbolName(VariableSymbol* variable) -> std::string {
  ExternalNameEncoder encoder{unit_};
  if (auto it = referenceTemporaries_.find(variable);
      it != referenceTemporaries_.end())
    return encoder.encodeReferenceTemporary(it->second.owner, it->second.index);
  return encoder.encode(variable);
}

auto Codegen::globalLinkage(VariableSymbol* variable) const -> ir::Linkage {
  if (auto it = referenceTemporaries_.find(variable);
      it != referenceTemporaries_.end())
    return it->second.linkage;
  return symbolLinkage(variable);
}

auto Codegen::findOrCreateGlobal(Symbol* symbol)
    -> std::optional<ir::GlobalRef> {
  auto variableSymbol = symbol_cast<VariableSymbol>(symbol);
  if (!variableSymbol) return {};
  if (variableSymbol->isStructuredBindingAlias()) return {};

  auto canonicalVar = variableSymbol->canonical();

  if (auto it = globalOps_.find(canonicalVar); it != globalOps_.end()) {
    return it->second;
  }

  if (!variableSymbol->isStatic() && !variableSymbol->isThreadLocal() &&
      !variableSymbol->parent()->isNamespace()) {
    return {};
  }

  VariableSymbol* defVar = canonicalVar;
  if (!defVar->constValue().has_value()) {
    for (auto redecl : canonicalVar->redeclarations()) {
      if (redecl->constValue().has_value()) {
        defVar = redecl;
        break;
      }
    }
  }
  if (!defVar->constValue().has_value()) {
    defVar = canonicalVar->resolvedDefinition();
  }

  auto varType =
      defVar->constValue()
          ? constantStorageType(*defVar->constValue(), defVar->type())
          : convertType(defVar->type());

  const auto loc = variableSymbol->location();

  auto guard = ir::InsertionGuard(emitter_);

  emitter_.setModuleInsertionPoint(true);

  ir::Linkage linkageKind = globalLinkage(variableSymbol);

  auto linkageAttr = linkageKind;

  std::string name;

  if (!variableSymbol->name() && !variableSymbol->isTemplateParameterObject() &&
      !anonymous_member_class(variableSymbol)) {
    name = newUniqueSymbolName(".compoundliteral");
  } else {
    name = globalSymbolName(variableSymbol);
  }

  assignReferenceTemporaries(canonicalVar, linkageKind, defVar->constValue());

  std::vector<ir::TypeRef> resultTypes;
  resultTypes.push_back(varType);

  const auto isExternalOnly =
      declaresExternalVariable(variableSymbol, linkageKind);

  ir::Initializer initializer;
  bool needsRegionInit = false;

  auto value = defVar->constValue();
  if (value.has_value() && !isExternalOnly) {
    if (auto attr = constValueToInitializer(*value, defVar->type(), varType))
      initializer = *attr;
    else
      needsRegionInit = true;
  }

  if (isExternalOnly) {
    linkageAttr = linkageAttr == ir::Linkage::Weak ? ir::Linkage::ExternalWeak
                                                   : ir::Linkage::External;
  }

  if (!initializer && !isExternalOnly && !needsRegionInit) {
    if (type_cast<MemberObjectPointerType>(defVar->type()))
      initializer = ir::Initializer::integerValue(emitter_.integerType(64),
                                                  nullMemberObjectPointer());
    else
      initializer = ir::Initializer::zero();
  }

  const auto isConstant = isReadOnlyStorage(
      traits, defVar->type(), value.has_value() || isExternalOnly);

  auto var =
      this->declareGlobal(loc, {.name = std::string_view(name),
                                .type = varType,
                                .linkage = linkageAttr,
                                .isConstant = isConstant,
                                .alignment = getAlignment(defVar),
                                .initializer = initializer,
                                .unknownLocation = false,
                                .isUsed = defVar->isUsed(),
                                .isThreadLocal = defVar->isThreadLocal(),
                                .section = sectionNameOf(defVar),
                                .addressSpace = address_space(defVar->type())});

  globalOps_.insert_or_assign(canonicalVar, var);

  if (!isExternalOnly && defVar->initializer() &&
      !is_block_variable(variableSymbol))
    initializedGlobal_ = canonicalVar;

  if (needsRegionInit && value.has_value()) {
    auto initGuard = ir::InsertionGuard(emitter_);
    emitter_.beginGlobalInitializer(var);
    const auto initLoc = loc;
    auto result = emitConstInitValue(initLoc, defVar->type(), *value, varType);
    emitter_.ret(initLoc, {&result, 1});
  }

  if (initializesWhenEmitted(variableSymbol))
    emitGlobalVarInit(variableSymbol, var);

  return var;
}

auto Codegen::initializesWhenEmitted(VariableSymbol* variable) const -> bool {
  if (!variable->instantiationPattern()) return false;
  return !is_block_variable(variable);
}

auto Codegen::isNonLocalThreadLocal(Symbol* symbol) const -> bool {
  if (unit_->language() != LanguageKind::kCXX) return false;
  if (is_block_variable(symbol)) return false;
  if (auto variable = symbol_cast<VariableSymbol>(symbol))
    return variable->threadLocalKind() == ThreadLocalKind::Cxx;
  auto field = symbol_cast<FieldSymbol>(symbol);
  return field && field->threadLocalKind() == ThreadLocalKind::Cxx;
}

auto Codegen::threadLocalCallingConvention() const -> ir::CallingConvention {
  if (control()->memoryLayout()->isDarwin())
    return ir::CallingConvention::CxxFastTls;
  return ir::CallingConvention::C;
}

auto Codegen::findOrCreateThreadLocalInitializer() -> ir::FunctionRef {
  if (threadLocalInitializer_) return threadLocalInitializer_;
  auto guard = ir::InsertionGuard{emitter_};
  emitter_.setModuleInsertionPoint(false);
  threadLocalInitializer_ = declareFunction(
      {}, {.name = "__tls_init",
           .type = emitter_.functionType({}, {}, false),
           .linkage = ir::Linkage::Internal,
           .callingConvention = threadLocalCallingConvention()});
  return threadLocalInitializer_;
}

void Codegen::emitThreadLocalInitializers() {
  if (!threadLocalInitializer_) return;
  auto insertion = ir::InsertionGuard{emitter_};
  emitter_.setModuleInsertionPoint(false);
  auto byteType = emitter_.integerType(8);
  auto guard = declareGlobal({}, {.name = "__tls_guard",
                                  .type = byteType,
                                  .linkage = ir::Linkage::Internal,
                                  .alignment = 1,
                                  .initializer = ir::Initializer::zero(),
                                  .isThreadLocal = true});
  auto body = ir::FunctionBodyGuard{emitter_, threadLocalInitializer_};
  auto entry = emitter_.createBlock(threadLocalInitializer_);
  auto initialize = emitter_.createBlock(threadLocalInitializer_);
  auto end = emitter_.createBlock(threadLocalInitializer_);
  emitter_.setInsertionBlock(entry);
  auto address = emitter_.addressOfSymbol({}, emitter_.pointerType(byteType),
                                          globalName(guard));
  auto initialized = emitter_.load({}, byteType, address, 1);
  auto zero = emitter_.constantInt({}, byteType, 0);
  auto needsInitialization =
      emitter_.compareInt({}, ir::IntPredicate::Equal, initialized, zero);
  emitter_.condBranch({}, needsInitialization, initialize, end);
  emitter_.setInsertionBlock(initialize);
  emitter_.store({}, emitter_.constantInt({}, byteType, 1), address, 1);
  for (auto initializer : threadLocalInitializers_)
    (void)emitter_.call({}, {.callee = functionName(initializer)});
  emitter_.branch({}, end);
  emitter_.setInsertionBlock(end);
  emitter_.ret({}, {});
}

auto Codegen::findOrCreateThreadLocalWrapper(Symbol* symbol,
                                             ir::GlobalRef global)
    -> ir::FunctionRef {
  if (auto variable = symbol_cast<VariableSymbol>(symbol))
    symbol = variable->canonical();
  auto [entry, inserted] = threadLocalWrappers_.try_emplace(symbol);
  if (!inserted) return entry->second;

  auto loc = symbol->location();
  auto linkage = emitter_.globalLinkage(global);
  auto variable = symbol_cast<VariableSymbol>(symbol);
  auto definition = variable ? variable->resolvedDefinition() : nullptr;
  auto external = definition && !Binder::declaresVariableDefinition(definition);
  if (auto field = symbol_cast<FieldSymbol>(symbol))
    external = !Binder::declaresVariableDefinition(field);
  const bool darwin = control()->memoryLayout()->isDarwin();
  auto convention = threadLocalCallingConvention();
  auto insertion = ir::InsertionGuard{emitter_};
  emitter_.setModuleInsertionPoint(false);
  ExternalNameEncoder encoder{unit_};
  auto name = encoder.encodeThreadLocalWrapper(symbol);
  auto resultType =
      convertType(traits.add_pointer(traits.remove_reference(symbol->type())));
  std::array results{resultType};
  auto wrapperLinkage = linkage;
  if (!darwin && linkage != ir::Linkage::Internal)
    wrapperLinkage = ir::Linkage::LinkOnceODR;
  auto wrapper = declareFunction(
      loc,
      {.name = name,
       .type = emitter_.functionType({}, results, false),
       .linkage = wrapperLinkage,
       .visibility = darwin ? ir::Visibility::Default : ir::Visibility::Hidden,
       .callingConvention = convention});
  entry->second = wrapper;
  if (external && darwin) return wrapper;

  auto initializerName = encoder.encodeThreadLocalInitializer(symbol);
  ir::FunctionRef initializer;
  if (auto found = threadLocalInitFunctions_.find(symbol);
      found != threadLocalInitFunctions_.end()) {
    initializer = found->second;
  } else {
    std::string_view aliasee;
    if (!external) aliasee = functionName(findOrCreateThreadLocalInitializer());
    initializer = declareFunction(
        loc, {.name = initializerName,
              .type = emitter_.functionType({}, {}, false),
              .linkage = external ? ir::Linkage::ExternalWeak : linkage,
              .aliasee = aliasee,
              .callingConvention = convention});
    threadLocalInitFunctions_.insert_or_assign(symbol, initializer);
  }
  auto body = ir::FunctionBodyGuard{emitter_, wrapper};
  auto start = emitter_.createBlock(wrapper);
  emitter_.setInsertionBlock(start);
  ir::BlockRef merge;
  if (external) {
    auto pointerType = emitter_.pointerType(emitter_.integerType(8));
    auto functionAddress =
        emitter_.addressOfSymbol(loc, pointerType, functionName(initializer));
    auto wordType = pointerSizedIntType();
    auto address = emitter_.pointerToInt(loc, wordType, functionAddress);
    auto present = emitter_.compareInt(loc, ir::IntPredicate::NotEqual, address,
                                       emitter_.constantInt(loc, wordType, 0));
    auto initialize = emitter_.createBlock(wrapper);
    merge = emitter_.createBlock(wrapper);
    emitter_.condBranch(loc, present, initialize, merge);
    emitter_.setInsertionBlock(initialize);
  }
  (void)emitter_.call(loc, {.callee = functionName(initializer),
                            .callingConvention = convention});
  if (merge) {
    emitter_.branch(loc, merge);
    emitter_.setInsertionBlock(merge);
  }
  auto storageType = emitter_.pointerType(convertType(symbol->type()),
                                          address_space(symbol->type()));
  auto address = emitter_.addressOfSymbol(loc, storageType, globalName(global));
  auto object = loadReferenceBinding(loc, symbol->type(), address);
  emitter_.ret(loc, {&object, 1});
  return wrapper;
}

auto Codegen::globalObjectAddress(SourceLocation loc, Symbol* symbol,
                                  ir::GlobalRef global) -> ir::ValueRef {
  auto requiresInitialization = isNonLocalThreadLocal(symbol);
  if (auto variable = symbol_cast<VariableSymbol>(symbol)) {
    auto definition = variable->canonical()->resolvedDefinition();
    if ((definition->isConstinit() || definition->constValue()) &&
        traits.has_trivial_destructor(definition->type()))
      requiresInitialization = false;
  }
  if (requiresInitialization) {
    auto wrapper = findOrCreateThreadLocalWrapper(symbol, global);
    auto results = emitter_.functionResultTypes(wrapper);
    auto values = emitter_.call(
        loc, {.callee = functionName(wrapper),
              .results = results,
              .callingConvention = threadLocalCallingConvention()});
    return values.front();
  }
  auto pointerType = emitter_.pointerType(convertType(symbol->type()),
                                          address_space(symbol->type()));
  auto address = emitter_.addressOfSymbol(loc, pointerType, globalName(global));
  return loadReferenceBinding(loc, symbol->type(), address);
}

auto Codegen::constantReferent(SourceLocation loc, Symbol* reference)
    -> ir::ValueRef {
  if (!traits.is_reference(reference->type())) return {};
  if (!isDeclaredConstant(reference)) return {};
  auto value = traits.constant_initialized_value(reference);
  if (!value) return {};
  return emitConstInitValue(loc, reference->type(), *value);
}

auto Codegen::staticStorageAddress(SourceLocation loc, Symbol* symbol)
    -> ir::ValueRef {
  if (auto field = symbol_cast<FieldSymbol>(symbol)) {
    if (!field->isStatic()) return {};
    if (auto referent = constantReferent(loc, field)) return referent;
    if (auto definition = field->definition())
      return staticStorageAddress(loc, definition);
    auto global = findOrCreateStaticField(field);
    return globalObjectAddress(loc, field, global);
  }

  auto variable = symbol_cast<VariableSymbol>(symbol);
  if (!variable) return {};
  auto global = findOrCreateGlobal(variable);
  if (!global) return {};
  return globalObjectAddress(loc, variable, *global);
}

auto Codegen::findOrCreateStaticField(FieldSymbol* field) -> ir::GlobalRef {
  if (auto it = staticFieldGlobalOps_.find(field);
      it != staticFieldGlobalOps_.end()) {
    return it->second;
  }

  auto varType = field->constValue()
                     ? constantStorageType(*field->constValue(), field->type())
                     : convertType(field->type());
  const auto loc = field->location();

  auto guard = ir::InsertionGuard(emitter_);
  emitter_.setModuleInsertionPoint(true);

  auto linkage = Binder::declaresVariableDefinition(field)
                     ? symbolLinkage(field)
                     : ir::Linkage::External;
  auto linkageAttr = linkage;
  const bool isDefinition = linkage != ir::Linkage::External;

  ExternalNameEncoder encoder{unit_};
  auto name = encoder.encode(field);

  std::optional<ConstValue> value;
  ir::Initializer initializer;
  bool needsRegionInit = false;
  bool needsDynamicInit = false;
  if (isDefinition) {
    value = field->constValue();
    assignReferenceTemporaries(field, linkage, value);
    if (!value && field->initializer()) {
      if (field->isConstexpr() || field->isConstinit()) {
        cxx_runtime_error(std::format(
            "cannot emit constant initializer for static data member '{}'",
            to_string(field->name())));
      }
      needsDynamicInit = true;
    } else if (value) {
      if (auto attr = constValueToInitializer(*value, field->type(), varType)) {
        initializer = *attr;
      } else {
        needsRegionInit = true;
      }
    }
    if (!value && initializingConstructor(traits, field->initializer(),
                                          field->constructor()))
      needsDynamicInit = true;
    if (!initializer && !needsRegionInit) initializer = ir::Initializer::zero();
  }

  const auto isConstant =
      isReadOnlyStorage(traits, field->type(), !needsDynamicInit);

  auto var =
      this->declareGlobal(loc, {.name = std::string_view(name),
                                .type = varType,
                                .linkage = linkageAttr,
                                .isConstant = isConstant,
                                .alignment = getAlignment(field),
                                .initializer = initializer,
                                .unknownLocation = false,
                                .isUsed = field->isUsed(),
                                .isThreadLocal = field->isThreadLocal(),
                                .section = sectionNameOf(field),
                                .addressSpace = address_space(field->type())});

  staticFieldGlobalOps_.insert_or_assign(field, var);
  if (!isDefinition) return var;

  if (needsRegionInit) {
    auto initGuard = ir::InsertionGuard(emitter_);
    emitter_.beginGlobalInitializer(var);
    const auto initLoc = loc;
    auto result = emitConstInitValue(initLoc, field->type(), *value, varType);
    emitter_.ret(initLoc, {&result, 1});
  }

  if (linkage == ir::Linkage::AvailableExternally) return var;

  auto destructor = objectDestructor(field->type());
  const auto needsDestruction =
      destructor && !traits.has_trivial_destructor(field->type());
  if (needsDynamicInit || needsDestruction) {
    ExpressionAST* initializer = nullptr;
    FunctionSymbol* constructor = nullptr;
    if (needsDynamicInit) {
      initializer = field->initializer();
      constructor =
          initializingConstructor(traits, initializer, field->constructor());
    }
    FunctionSymbol* cleanup = nullptr;
    if (needsDestruction) cleanup = completeObjectDtor(destructor);
    emitGlobalInit(field, field->type(), initializer, constructor, cleanup, var,
                   isVagueLinkage(linkage));
  }

  return var;
}

struct Codegen::ConstructorArgumentsVisitor {
  Codegen& gen;

  auto operator()(EqualInitializerAST* ast) -> std::vector<ExpressionResult> {
    if (auto braced = ast_cast<BracedInitListAST>(ast->expression))
      return (*this)(braced);
    return {gen.expression(ast->expression)};
  }

  auto operator()(ParenInitializerAST* ast) -> std::vector<ExpressionResult> {
    std::vector<ExpressionResult> result;
    for (auto it = Initializer{ast}.expressionList(); it; it = it->next)
      result.push_back(gen.expression(it->value));
    return result;
  }

  auto operator()(BracedInitListAST* ast) -> std::vector<ExpressionResult> {
    if (gen.traits.initializer_list_element_type(ast->type))
      return {gen.expression(ast)};
    std::vector<ExpressionResult> result;
    for (auto it = Initializer{ast}.expressionList(); it; it = it->next)
      result.push_back(gen.expression(it->value));
    return result;
  }

  auto operator()(ExpressionAST* ast) -> std::vector<ExpressionResult> {
    return {gen.expression(ast)};
  }
};

struct Codegen::InitializerExpressionVisitor {
  auto operator()(EqualInitializerAST* ast) -> ExpressionAST* {
    return ast->expression;
  }

  auto operator()(ParenInitializerAST* ast) -> ExpressionAST* {
    if (Initializer{ast}.expressionList() &&
        !Initializer{ast}.expressionList()->next)
      return Initializer{ast}.expressionList()->value;
    return nullptr;
  }

  auto operator()(ExpressionAST* ast) -> ExpressionAST* { return ast; }
};

auto Codegen::constructorArguments(ExpressionAST* initializer)
    -> std::vector<ExpressionResult> {
  if (!initializer) return {};
  return visit(ConstructorArgumentsVisitor{*this}, initializer);
}

auto Codegen::constructorArgumentList(BracedInitListAST* bracedInitList)
    -> List<ExpressionAST*>* {
  if (!bracedInitList) return nullptr;
  if (traits.initializer_list_element_type(bracedInitList->type))
    return make_list_node<ExpressionAST>(unit_->arena(), bracedInitList);
  return Initializer{bracedInitList}.expressionList();
}

auto Codegen::initializerExpression(ExpressionAST* initializer)
    -> ExpressionAST* {
  if (!initializer) return nullptr;
  return visit(InitializerExpressionVisitor{}, initializer);
}

void Codegen::emitGlobalVarInit(VariableSymbol* var, ir::GlobalRef global) {
  if (unit_->language() != LanguageKind::kCXX) return;
  const auto linkage = emitter_.globalLinkage(global);
  if (declaresExternalVariable(var, linkage)) return;
  if (linkage == ir::Linkage::AvailableExternally) return;
  auto canonicalVar = var->canonical();
  auto defVar = canonicalVar->resolvedDefinition();

  auto destructor = objectDestructor(defVar->type());

  const auto isConstantInitialized = defVar->constValue().has_value();
  const auto needsDestruction =
      destructor && !traits.has_trivial_destructor(defVar->type());
  ExpressionAST* initializer = nullptr;
  FunctionSymbol* constructor = nullptr;
  if (!isConstantInitialized) {
    initializer = defVar->initializer();
    constructor =
        initializingConstructor(traits, initializer, defVar->constructor());
  }
  FunctionSymbol* cleanup = nullptr;
  if (needsDestruction) cleanup = completeObjectDtor(destructor);
  emitGlobalInit(canonicalVar, defVar->type(), initializer, constructor,
                 cleanup, global, isVagueLinkage(linkage));
}

auto Codegen::findOrCreateGuardVariable(Symbol* symbol, ir::Linkage linkage,
                                        SourceLocation loc) -> ir::GlobalRef {
  auto guardName = ExternalNameEncoder{unit_}.encodeGuardVariable(symbol);

  if (auto existing = this->findGlobal(guardName)) return existing;

  auto insertionGuard = ir::InsertionGuard(emitter_);
  emitter_.setModuleInsertionPoint(true);

  const bool threadLocal =
      unit_->typeTraits().has_thread_storage_duration(symbol);
  const bool inlineVariable = [&] {
    if (auto var = symbol_cast<VariableSymbol>(symbol)) return var->isInline();
    if (auto field = symbol_cast<FieldSymbol>(symbol)) return field->isInline();
    return false;
  }();
  const bool threadSafe = !isWasmTarget_ && !threadLocal &&
                          (symbol->enclosingFunction() || inlineVariable);
  const bool byteGuard = linkage == ir::Linkage::Internal && !threadSafe;
  auto alignment = isWasmTarget_ ? pointerSize() : std::size_t(8);
  if (byteGuard) alignment = 1;
  auto guardType = emitter_.integerType(alignment * 8);

  return this->declareGlobal(
      loc, {.name = guardName,
            .type = guardType,
            .linkage = linkage,
            .isConstant = false,
            .alignment = static_cast<std::uint64_t>(alignment),
            .initializer = ir::Initializer::integerValue(guardType, 0),
            .unknownLocation = false,
            .isThreadLocal = threadLocal});
}

void Codegen::emitStaticLocalVarInit(VariableSymbol* var, ir::GlobalRef global,
                                     ExpressionAST* initializer) {
  if (unit_->language() != LanguageKind::kCXX) return;
  auto canonicalVar = var->canonical();
  auto defVar = canonicalVar->resolvedDefinition();
  if (!Binder::declaresVariableDefinition(defVar)) return;
  const auto isConstantInitialized = defVar->constValue().has_value();

  FunctionSymbol* constructor = nullptr;
  if (isConstantInitialized) {
    initializer = nullptr;
  } else {
    if (!initializer) initializer = defVar->initializer();
    constructor =
        initializingConstructor(traits, initializer, defVar->constructor());
  }

  auto destructor = objectDestructor(defVar->type());

  const bool needsDestruction =
      destructor && !traits.has_trivial_destructor(defVar->type());

  if (!constructor && !initializer && !needsDestruction) return;

  const auto loc = var->location();
  const auto initLoc =
      initializer ? initializer->firstSourceLocation() : var->location();

  auto initGuard = findOrCreateGuardVariable(
      canonicalVar, emitter_.globalLinkage(global), loc);

  auto guardByteType = emitter_.integerType(8);
  auto guardBytePtrType = emitter_.pointerType(guardByteType);
  auto guardAddress = emitter_.addressOfSymbol(loc, guardBytePtrType,
                                               this->globalName(initGuard));
  const bool threadSafe = !isWasmTarget_ && !defVar->isThreadLocal();
  auto guardValue =
      threadSafe ? emitter_.atomicLoad(loc, guardByteType, guardAddress,
                                       {.order = ir::MemoryOrder::Acquire})
                 : emitter_.load(loc, guardByteType, guardAddress, 1);
  if (threadSafe && control()->memoryLayout()->isAArch64()) {
    auto one = emitter_.constantInt(loc, guardByteType, 1);
    guardValue = emitter_.binaryOp(loc, ir::BinaryOp::AndInt, guardValue, one);
  }
  auto zero = emitter_.constantInt(loc, guardByteType, 0);
  auto needsInitialization =
      emitter_.compareInt(loc, ir::IntPredicate::Equal, guardValue, zero);

  auto initBlock = newBlock();
  auto continueBlock = newBlock();
  emitter_.condBranch(loc, needsInitialization, initBlock, continueBlock);

  emitter_.setInsertionBlock(initBlock);

  if (threadSafe) {
    auto acquire = findOrCreateCxaGuardFunction(loc, true);
    const ir::ValueRef arguments[] = {guardAddress};
    const ir::TypeRef results[] = {emitter_.integerType(32)};
    auto acquired = emitter_.call(loc, {.callee = functionName(acquire),
                                        .arguments = arguments,
                                        .results = results});
    auto zero = emitter_.constantInt(loc, emitter_.integerType(32), 0);
    auto ownsInitialization = emitter_.compareInt(
        loc, ir::IntPredicate::NotEqual, acquired.front(), zero);
    auto initializeBlock = newBlock();
    emitter_.condBranch(loc, ownsInitialization, initializeBlock,
                        continueBlock);
    emitter_.setInsertionBlock(initializeBlock);
  }

  pushCleanup();
  if (threadSafe && unit_->config().exceptionsEnabled) {
    auto abort = findOrCreateRuntimeFunction(
        loc, "__cxa_guard_abort",
        {emitter_.pointerType(emitter_.integerType(64))}, {});
    pushCleanupEntry(cleanupStack_.back(),
                     {.address = guardAddress,
                      .destructor = {.runtimeFunction = abort},
                      .exceptionalOnly = true});
  }

  auto ptrType = emitter_.pointerType(convertType(defVar->type()));
  auto addr = emitter_.addressOfSymbol(loc, ptrType, this->globalName(global));

  emitStaticStorageInitializer(canonicalVar, defVar->type(), initializer,
                               constructor, global, addr, initLoc);

  if (needsDestruction) {
    emitGlobalVarDtorRegistration(canonicalVar, defVar->type(),
                                  completeObjectDtor(destructor), global, loc);
  }

  if (threadSafe) {
    auto release = findOrCreateCxaGuardFunction(loc, false);
    const ir::ValueRef arguments[] = {guardAddress};
    (void)emitter_.call(
        loc, {.callee = functionName(release), .arguments = arguments});
  } else {
    auto one = emitter_.constantInt(loc, guardByteType, 1);
    emitter_.store(loc, one, guardAddress, 1);
  }

  cancelCleanup(guardAddress);
  popCleanup(initLoc);
  branch(initLoc, continueBlock);

  emitter_.setInsertionBlock(continueBlock);
}

void Codegen::emitStaticStorageInitializer(Symbol* symbol, const Type* type,
                                           ExpressionAST* initializer,
                                           FunctionSymbol* constructor,
                                           ir::GlobalRef global,
                                           ir::ValueRef address,
                                           SourceLocation initLoc) {
  auto fullExpression = FullExpression{*this, initLoc};
  auto extension = LifetimeExtension{
      *this, lifetimeExtendedObjects(traits, initializer), symbol, global};

  if (traits.is_array(type)) {
    emitArrayInitialization(initLoc, address, type, constructor, initializer);
    return;
  }
  if (constructor) {
    emitConstructorInitialization(initLoc, address, type, constructor,
                                  initializer);
    return;
  }
  auto expression = initializerExpression(initializer);
  if (!expression) return;
  if (traits.is_reference(type)) {
    emitReferenceInit(symbol, address, expression, initLoc, global);
    return;
  }
  (void)emitPrvalueInto(address, type, expression, initLoc);
}

void Codegen::emitGlobalObjectInitialization(Symbol* symbol, const Type* type,
                                             ExpressionAST* initializer,
                                             FunctionSymbol* constructor,
                                             FunctionSymbol* destructor,
                                             ir::GlobalRef global,
                                             SourceLocation loc) {
  auto initLoc = initializer ? initializer->firstSourceLocation() : loc;
  auto ptrType = emitter_.pointerType(convertType(type));
  auto addr = emitter_.addressOfSymbol(loc, ptrType, this->globalName(global));

  emitStaticStorageInitializer(symbol, type, initializer, constructor, global,
                               addr, initLoc);

  if (destructor && !traits.has_trivial_destructor(type))
    emitGlobalVarDtorRegistration(symbol, type, destructor, global, loc);
}

void Codegen::emitGlobalInit(Symbol* symbol, const Type* type,
                             ExpressionAST* initializer,
                             FunctionSymbol* constructor,
                             FunctionSymbol* destructor, ir::GlobalRef global,
                             bool guarded) {
  if (!constructor && !initializer && !destructor) return;
  if (!emittedGlobalInits_.insert(symbol).second) return;

  auto guard = ir::InsertionGuard(emitter_);
  emitter_.setModuleInsertionPoint(false);

  const auto loc = symbol->location();

  ir::GlobalRef initGuard;
  if (guarded)
    initGuard =
        findOrCreateGuardVariable(symbol, emitter_.globalLinkage(global), loc);

  std::string name = "__cxx_global_var_init";
  if (globalVarInitCount_ > 0) {
    name = std::format("__cxx_global_var_init.{}", globalVarInitCount_);
  }
  ++globalVarInitCount_;

  auto funcType =
      emitter_.functionType(std::vector<ir::TypeRef>{},
                            std::vector<ir::TypeRef>{}, /*isVariadic=*/false);

  auto linkageAttr = ir::Linkage::Internal;

  auto func = this->declareFunction(
      loc,
      ir::FunctionInfo{
          .name = name, .type = funcType, .linkage = ir::Linkage::Internal});

  if (isNonLocalThreadLocal(symbol)) {
    threadLocalInitializers_.push_back(func);
    auto initializer = findOrCreateThreadLocalInitializer();
    ExternalNameEncoder encoder{unit_};
    auto name = encoder.encodeThreadLocalInitializer(symbol);
    auto exported = findFunction(name);
    if (exported) {
      emitter_.setFunctionAliasee(exported, functionName(initializer));
    } else {
      exported = declareFunction(
          loc, {.name = name,
                .type = funcType,
                .linkage = symbolLinkage(symbol),
                .aliasee = functionName(initializer),
                .callingConvention = threadLocalCallingConvention()});
    }
    threadLocalInitFunctions_.insert_or_assign(symbol, exported);
  } else {
    emitter_.globalConstructor(loc, func);
  }

  auto naming = BlockNamingContext{*this, std::nullopt};
  auto scope = FunctionEmissionScope{*this, func};

  auto guardBlock = emitter_.createBlock(func);
  entryBlock_ = guarded ? emitter_.createBlock(func) : guardBlock;
  exitBlock_ = emitter_.createBlock(func);

  if (guarded) {
    emitter_.setInsertionBlock(guardBlock);
    auto guardType = pointerSizedIntType();
    auto guardPtrType = emitter_.pointerType(guardType);
    auto guardStorage = emitter_.addressOfSymbol(loc, guardPtrType,
                                                 this->globalName(initGuard));
    auto guardByteType = emitter_.integerType(8);
    auto guardBytePtrType = emitter_.pointerType(guardByteType);
    auto guardAddress = emitter_.bitcast(loc, guardBytePtrType, guardStorage);
    auto guardValue = emitter_.load(loc, guardByteType, guardAddress, 1);
    auto one = emitter_.constantInt(loc, guardByteType, 1);
    auto initializedBit =
        emitter_.binaryOp(loc, ir::BinaryOp::AndInt, guardValue, one);
    auto zero = emitter_.constantInt(loc, guardByteType, 0);
    auto needsInitialization =
        emitter_.compareInt(loc, ir::IntPredicate::Equal, initializedBit, zero);
    emitter_.condBranch(loc, needsInitialization, entryBlock_, exitBlock_);

    emitter_.setInsertionBlock(entryBlock_);
    emitter_.store(loc, one, guardAddress, 1);
  } else {
    emitter_.setInsertionBlock(entryBlock_);
  }

  const auto initLoc =
      initializer ? initializer->firstSourceLocation() : symbol->location();
  if (isNonLocalThreadLocal(symbol)) {
    emitTerminateOnException(
        [&] {
          emitGlobalObjectInitialization(symbol, type, initializer, constructor,
                                         destructor, global, loc);
        },
        initLoc);
  } else {
    emitGlobalObjectInitialization(symbol, type, initializer, constructor,
                                   destructor, global, loc);
  }

  emitBranchWithCleanups(initLoc, exitBlock_, 0);

  emitter_.setInsertionBlock(exitBlock_);
  emitter_.ret(loc, {});

  resolveCleanupGotos();
  emitter_.resolveFunctionControlFlow(function_);
}

auto Codegen::emitTodoStmt(SourceLocation location, std::string_view message)
    -> ir::ValueRef {
  unit_->error(
      location,
      std::format("unable to generate code for this statement ({})", message));
  const auto loc = location;
  auto op = emitter_.todoStatement(loc, message);
  return op;
}

auto Codegen::emitTodoExpr(SourceLocation location, std::string_view message)
    -> ir::ValueRef {
  unit_->error(
      location,
      std::format("unable to generate code for this expression ({})", message));
  const auto loc = location;
  auto op = emitter_.todoExpression(loc, message);
  return op;
}

auto Codegen::vtableSlotIndex(FunctionSymbol* function) -> int {
  if (function->vtableSlotIndex() >= 0) return function->vtableSlotIndex();
  if (auto canonical = function->canonical();
      canonical && canonical->vtableSlotIndex() >= 0)
    return canonical->vtableSlotIndex();
  if (auto definition = function->definition();
      definition && definition->vtableSlotIndex() >= 0)
    return definition->vtableSlotIndex();
  cxx_runtime_error(std::format("missing vtable slot for '{}'",
                                to_diag_string(function->name())));
}

void Codegen::emitVTableOp(SourceLocation loc, std::string_view name,
                           ClassSymbol* classSymbol,
                           const VTableLayout::Group& group,
                           ir::Linkage linkage) {
  std::string typeInfoAttr;
  if (unit_->config().rttiEnabled)
    typeInfoAttr = findOrCreateTypeInfo(classSymbol->type());

  std::vector<std::vector<std::int64_t>> offsets(group.tables.size());
  std::vector<std::vector<ir::FunctionRef>> slots(group.tables.size());
  std::vector<ir::VTableTableInfo> tableInfos;

  for (std::size_t index = 0; index < group.tables.size(); ++index) {
    const auto& table = group.tables[index];
    for (const auto& offset : table.offsets)
      offsets[index].push_back(offset.value);
    for (const auto& slot : table.slots)
      slots[index].push_back(vtableEntry(loc, slot));
    tableInfos.push_back({.offsets = offsets[index],
                          .offsetToTop = table.offsetToTop,
                          .slots = slots[index]});
  }

  auto guard = ir::InsertionGuard(emitter_);
  emitter_.setModuleInsertionPoint(true);

  emitter_.defineVTable(loc, {.name = name,
                              .typeInfo = typeInfoAttr,
                              .tables = tableInfos,
                              .linkage = linkage});
}

void Codegen::emitVTableGroup(SourceLocation loc, std::string_view name,
                              ClassSymbol* classSymbol,
                              const VTableLayout::Group& group,
                              const VTableEmission& emission) {
  if (emitter_.symbolExists(name)) return;

  if (emission.emitDefinition)
    emitVTableOp(loc, name, classSymbol, group, emission.linkage);
  else
    declareExternalVTable(loc, name, group.wordCount());
}

void Codegen::declareExternalVTable(SourceLocation loc, std::string_view name,
                                    std::size_t wordCount) {
  if (emitter_.symbolExists(name)) return;

  auto i8Type = emitter_.integerType(8);
  auto i8PtrType = emitter_.pointerType(i8Type);
  auto arrayType = this->arrayType(i8PtrType, wordCount);
  auto linkageAttr = ir::Linkage::External;

  auto guard = ir::InsertionGuard(emitter_);
  emitter_.setModuleInsertionPoint(true);
  (void)this->declareGlobal(loc, {.name = name,
                                  .type = arrayType,
                                  .linkage = linkageAttr,
                                  .isConstant = true,
                                  .alignment = static_cast<std::uint64_t>(0),
                                  .initializer = ir::Initializer(),
                                  .unknownLocation = false});
}

auto Codegen::vtableEntryTarget(const VTableLayout::Slot& slot)
    -> FunctionSymbol* {
  if (slot.kind == VTableLayout::SlotKind::kDeletingDtor) {
    if (auto deletingDtor = slot.function->deletingDtorVariant())
      return deletingDtor;
    return completeObjectDtor(slot.function);
  }
  if (slot.kind == VTableLayout::SlotKind::kCompleteDtor)
    return completeObjectDtor(slot.function);
  return slot.function;
}

auto Codegen::vtableEntry(SourceLocation loc, const VTableLayout::Slot& slot)
    -> ir::FunctionRef {
  if (!slot.function) return {};

  if (slot.function->isPure())
    return findOrCreateUnimplementedVirtual(loc, "__cxa_pure_virtual");

  if (unit_->typeTraits().is_deleted_function(slot.function))
    return findOrCreateUnimplementedVirtual(loc, "__cxa_deleted_virtual");

  auto target = vtableEntryTarget(slot);
  if (slot.thisAdjustment.isEmpty() && slot.returnAdjustment.isEmpty())
    return findOrCreateFunction(target);

  return findOrCreateThunk(target, slot.thisAdjustment, slot.returnAdjustment);
}

auto Codegen::definesFunctionBody(FunctionSymbol* function) -> bool {
  auto principal = function->structorPrincipal();
  if (!principal) principal = function;
  auto definition = emittedFunctionSymbol(principal)->resolvedDefinition();
  return definition->declaration() != nullptr;
}

auto Codegen::applyCallOffset(SourceLocation loc, ir::ValueRef pointerI8,
                              const VTableLayout::CallOffset& callOffset,
                              bool virtualFirst) -> ir::ValueRef {
  auto i8PtrType = emitter_.pointerType(emitter_.integerType(8));
  auto wordType = pointerSizedIntType();

  auto addNonVirtual = [&](ir::ValueRef pointer) {
    if (!callOffset.nonVirtual) return pointer;
    auto offset = emitter_.constantInt(loc, wordType, callOffset.nonVirtual);
    return emitter_.pointerAdd(loc, i8PtrType, pointer, offset);
  };

  if (!callOffset.virtualOffset) return addNonVirtual(pointerI8);

  if (virtualFirst) {
    auto adjusted =
        adjustByVtableWord(loc, pointerI8, callOffset.virtualOffset);
    return addNonVirtual(adjusted);
  }

  return adjustByVtableWord(loc, addNonVirtual(pointerI8),
                            callOffset.virtualOffset);
}

void Codegen::emitForwardingBody(
    ir::FunctionRef function, FunctionSymbol* target,
    ir::FunctionRef targetFuncOp,
    const VTableLayout::CallOffset& thisAdjustment,
    const VTableLayout::CallOffset& returnAdjustment) {
  auto functionBodyGuard = ir::FunctionBodyGuard{emitter_, function};
  auto loc = target->location();

  auto entryBlock = emitter_.createBlock(function);
  std::vector<ir::ValueRef> callArgs;
  for (auto inputType : emitter_.functionParameterTypes(targetFuncOp))
    callArgs.push_back(emitter_.addBlockParameter(entryBlock, inputType, loc));
  emitter_.setInsertionBlock(entryBlock);

  auto functionType = type_cast<FunctionType>(target->type());
  const auto returnAbi = classifyClassValueAbi(functionType->returnType(),
                                               ClassValueAbiContext::Return);
  const std::size_t thisIndex =
      returnAbi.kind == ClassValueAbi::Kind::Indirect ? 1 : 0;

  auto i8PtrType = emitter_.pointerType(emitter_.integerType(8));
  auto rawThis = callArgs[thisIndex];
  auto adjustedThis = applyCallOffset(
      loc, emitter_.bitcast(loc, i8PtrType, rawThis), thisAdjustment,
      /*virtualFirst=*/false);
  callArgs[thisIndex] =
      emitter_.bitcast(loc, emitter_.typeOf(rawThis), adjustedThis);

  const auto targetAbi = computeFunctionAbi(functionType, target);
  auto results =
      emitter_.call(loc, {.callee = this->functionName(targetFuncOp),
                          .arguments = callArgs,
                          .results = emitter_.functionResultTypes(targetFuncOp),
                          .parameters = targetAbi.parameters,
                          .resultAbi = targetAbi.resultAbi});

  if (returnAdjustment.isEmpty() || results.empty()) {
    emitter_.ret(loc, results);
    return;
  }

  auto result = results.front();
  auto resultType = emitter_.typeOf(result);

  auto adjustResult = [&] {
    auto adjusted =
        applyCallOffset(loc, emitter_.bitcast(loc, i8PtrType, result),
                        returnAdjustment, /*virtualFirst=*/true);
    return emitter_.bitcast(loc, resultType, adjusted);
  };

  if (!traits.is_pointer(functionType->returnType())) {
    auto adjusted = adjustResult();
    emitter_.ret(loc, {&adjusted, 1});
    return;
  }

  auto wordType = pointerSizedIntType();
  auto isNull =
      emitter_.compareInt(loc, ir::IntPredicate::Equal,
                          emitter_.pointerToInt(loc, wordType, result),
                          emitter_.constantInt(loc, wordType, 0));

  auto adjustBlock = emitter_.createBlock(function);
  auto nullBlock = emitter_.createBlock(function);
  auto returnBlock = emitter_.createBlock(function);
  auto returnValue = emitter_.addBlockParameter(returnBlock, resultType, loc);
  emitter_.condBranch(loc, isNull, nullBlock, adjustBlock);

  emitter_.setInsertionBlock(nullBlock);
  emitter_.branch(loc, returnBlock, {&result, 1});

  emitter_.setInsertionBlock(adjustBlock);
  auto adjusted = adjustResult();
  emitter_.branch(loc, returnBlock, {&adjusted, 1});

  emitter_.setInsertionBlock(returnBlock);
  emitter_.ret(loc, {&returnValue, 1});
}

auto Codegen::findOrCreateThunk(
    FunctionSymbol* target, const VTableLayout::CallOffset& thisAdjustment,
    const VTableLayout::CallOffset& returnAdjustment) -> ir::FunctionRef {
  auto targetFuncOp = findOrCreateFunction(target);
  if (!targetFuncOp) return {};

  ExternalNameEncoder encoder{unit_};
  auto thunkName = encoder.encodeThunk(emittedFunctionSymbol(target),
                                       thisAdjustment, returnAdjustment);

  auto linkage = symbolLinkage(emittedFunctionSymbol(target));
  const auto definesBody =
      linkage != ir::Linkage::External || definesFunctionBody(target);

  if (auto existing = this->findFunction(thunkName)) {
    if (definesBody && !emitter_.functionHasBody(existing))
      emitForwardingBody(existing, target, targetFuncOp, thisAdjustment,
                         returnAdjustment);
    return existing;
  }

  auto guard = ir::InsertionGuard(emitter_);
  emitter_.setModuleInsertionPoint(true);

  const auto targetAbi =
      computeFunctionAbi(type_cast<FunctionType>(target->type()), target);
  auto thunk = this->declareFunction(
      target->location(), ir::FunctionInfo{.name = thunkName,
                                           .type = targetAbi.signature,
                                           .linkage = linkage,
                                           .parameters = targetAbi.parameters,
                                           .resultAbi = targetAbi.resultAbi});

  if (definesBody)
    emitForwardingBody(thunk, target, targetFuncOp, thisAdjustment,
                       returnAdjustment);

  return thunk;
}

void Codegen::emitAdjustingEntryPoints(FunctionSymbol* function) {
  auto principal = function->structorPrincipal();
  if (!principal) principal = function;
  if (!principal->isVirtual()) return;
  if (symbolLinkage(emittedFunctionSymbol(function)) != ir::Linkage::External)
    return;

  auto classSymbol = symbol_cast<ClassSymbol>(principal->parent());
  if (!classSymbol) return;
  auto vtableLayout = classSymbol->resolvedDefinition()->vtableLayout();
  if (!vtableLayout) return;

  auto emitted = emittedFunctionSymbol(principal);
  for (const auto& entryPoint : vtableLayout->adjustingEntryPoints) {
    if (emittedFunctionSymbol(entryPoint.function) != emitted) continue;
    auto target = vtableEntryTarget(
        {.function = entryPoint.function, .kind = entryPoint.kind});
    (void)findOrCreateThunk(target, entryPoint.thisAdjustment,
                            entryPoint.returnAdjustment);
  }
}

auto Codegen::classRequiringVTable(FunctionSymbol* function) -> ClassSymbol* {
  auto principal = function->structorPrincipal();
  if (!principal) principal = function;
  auto classSymbol = symbol_cast<ClassSymbol>(principal->parent());
  if (!classSymbol) return nullptr;
  classSymbol = classSymbol->resolvedDefinition();

  if (unit_->isExplicitInstantiationDefinition(principal)) return classSymbol;

  auto vtableLayout = classSymbol->vtableLayout();
  if (!vtableLayout || !vtableLayout->keyFunction) return nullptr;
  if (vtableLayout->keyFunction->canonical() != principal->canonical())
    return nullptr;
  return classSymbol;
}

void Codegen::emitCtorVtableInit(FunctionSymbol* functionSymbol,
                                 SourceLocation loc) {
  if ((!functionSymbol->isConstructor() && !functionSymbol->isDestructor()) ||
      !thisValue_)
    return;

  if (structorPrincipalOrSelf(functionSymbol)->delegatingConstructor()) return;

  auto classSymbol = symbol_cast<ClassSymbol>(functionSymbol->parent());
  if (!classSymbol) return;

  auto layout = classSymbol->layout();
  if (!layout || !layout->hasVtable()) return;

  auto vtableLayout = classSymbol->vtableLayout();
  if (!vtableLayout) return;

  ExternalNameEncoder encoder{unit_};
  auto vtableName = encoder.encodeVTable(classSymbol);

  auto i8Type = emitter_.integerType(8);
  auto i8PtrType = emitter_.pointerType(i8Type);
  auto addressPointType = emitter_.pointerType(i8PtrType);
  auto activeVTT = vttParameter(functionSymbol);
  const auto usesVTT = activeVTT && requiresVTT(classSymbol) &&
                       !functionSymbol->isStructorVariant();

  auto intTy = convertType(control()->getIntType());

  auto loadVTTEntry = [&](std::size_t index) -> ir::ValueRef {
    auto offset = emitter_.constantInt(loc, intTy, index);
    auto entry =
        emitter_.pointerAdd(loc, emitter_.typeOf(activeVTT), activeVTT, offset);
    auto address = emitter_.load(loc, i8PtrType, entry, pointerSize());
    return emitter_.bitcast(loc, addressPointType, address);
  };

  const auto& group = vtableLayout->main;
  auto vtableArrayType = this->arrayType(i8PtrType, group.wordCount());

  auto addressPointOf = [&](std::size_t index) {
    generateVTable(classSymbol);
    auto vtableAddr = emitter_.addressOfSymbol(
        loc, emitter_.pointerType(vtableArrayType), vtableName);
    auto offset = emitter_.constantInt(
        loc, intTy, static_cast<int64_t>(group.addressPointIndex(index)));
    return emitter_.pointerAdd(loc, addressPointType, vtableAddr, offset);
  };

  auto thisPtr = loadThisPointer(loc, classSymbol);

  for (std::size_t index = 0; index < group.tables.size(); ++index) {
    const auto& table = group.tables[index];

    ir::ValueRef tableAddress;
    const auto vttIndex = vtableLayout->tableVTTIndices[index];
    if (usesVTT && vttIndex >= 0)
      tableAddress = loadVTTEntry(static_cast<std::size_t>(vttIndex));
    else
      tableAddress = addressPointOf(index);

    ir::ValueRef subobjectPtr = thisPtr;
    if (index != 0)
      subobjectPtr =
          tableSubobjectAddress(loc, thisPtr, classSymbol, table, usesVTT);

    emitter_.store(loc, tableAddress, vptrAddress(loc, subobjectPtr),
                   tableVPtrAlignment(classSymbol, table, usesVTT));
  }
}

auto Codegen::tableSubobjectAddress(SourceLocation loc, ir::ValueRef thisPtr,
                                    ClassSymbol* classSymbol,
                                    const VTableLayout::Table& table,
                                    bool usesVTT) -> ir::ValueRef {
  auto virtualBase = table.enclosingVirtualBase;
  if (!usesVTT || !virtualBase)
    return subobjectAddress(loc, thisPtr, table.base, table.offset);

  auto virtualBaseAddress =
      emitVirtualBaseAddress(loc, thisPtr, classSymbol, virtualBase);
  return subobjectAddress(loc, virtualBaseAddress, table.base,
                          offsetInVirtualBase(classSymbol, table));
}

auto Codegen::offsetInVirtualBase(ClassSymbol* classSymbol,
                                  const VTableLayout::Table& table)
    -> std::uint64_t {
  auto info =
      classSymbol->layout()->getVirtualBaseInfo(table.enclosingVirtualBase);
  return info ? table.offset - info->offset : 0;
}

auto Codegen::tableVPtrAlignment(ClassSymbol* classSymbol,
                                 const VTableLayout::Table& table, bool usesVTT)
    -> std::uint64_t {
  auto alignment = getAlignment(classSymbol->type());
  auto virtualBase = table.enclosingVirtualBase;
  if (!usesVTT || !virtualBase)
    return alignmentAtOffset(alignment, table.offset);
  alignment = std::min(alignment, getAlignment(virtualBase->type()));
  return alignmentAtOffset(alignment, offsetInVirtualBase(classSymbol, table));
}

auto Codegen::subobjectAddress(SourceLocation loc, ir::ValueRef objectPtr,
                               ClassSymbol* subobjectClass,
                               std::uint64_t byteOffset) -> ir::ValueRef {
  auto subobjectPtrType = emitter_.rebindPointerType(
      emitter_.typeOf(objectPtr), convertType(subobjectClass->type()));
  return displacedAddress(loc, subobjectPtrType, objectPtr,
                          static_cast<std::intmax_t>(byteOffset));
}

auto Codegen::classBodyElement(ClassSymbol* classSymbol, std::uint32_t index)
    -> ir::TypeRef {
  auto found = classTypes_.find(convertType(classSymbol->type()));
  if (found == classTypes_.end()) return {};
  const auto& members = found->second.members;
  return index < members.size() ? members[index] : ir::TypeRef{};
}

auto Codegen::baseSubobjectAddress(SourceLocation loc, ir::ValueRef objectPtr,
                                   ClassSymbol* derivedClass,
                                   ClassSymbol* baseClass) -> ir::ValueRef {
  auto layout = derivedClass->layout();
  auto info = layout ? layout->getBaseInfo(baseClass) : std::nullopt;
  if (!info)
    return subobjectAddress(loc, objectPtr, baseClass, std::uint64_t{0});
  auto baseType = convertType(baseClass->type());
  auto objectType = emitter_.elementType(emitter_.typeOf(objectPtr));
  if (objectType == convertType(derivedClass->type()) &&
      classBodyElement(derivedClass, info->index) == baseType)
    return memberAddress(loc, objectPtr, baseType, info->index);
  return subobjectAddress(loc, objectPtr, baseClass, info->offset);
}

auto Codegen::memberAddress(SourceLocation loc, ir::ValueRef objectPtr,
                            const Type* memberType, std::uint32_t index)
    -> ir::ValueRef {
  return memberAddress(loc, objectPtr, convertType(memberType), index);
}

auto Codegen::vtableEmission(ClassSymbol* classSymbol) -> VTableEmission {
  if (unit_->isExplicitInstantiationDefinition(classSymbol))
    return {.emitDefinition = true, .linkage = ir::Linkage::WeakODR};

  if (is_explicit_instantiation_declared_class(unit_, classSymbol))
    return {.emitDefinition = false, .linkage = ir::Linkage::External};

  if (hasInternalLinkage(classSymbol))
    return {.emitDefinition = true, .linkage = ir::Linkage::Internal};

  if (is_templated_class(classSymbol)) return {};

  auto vtableLayout = classSymbol->vtableLayout();
  auto keyFunction = vtableLayout ? vtableLayout->keyFunction : nullptr;
  if (!keyFunction) return {};

  auto definition = keyFunction->resolvedDefinition();
  if (!definition || !definition->isDefined())
    return {.emitDefinition = false, .linkage = ir::Linkage::External};

  if (keyFunction->isInline() || definition->isInline()) return {};

  return {.emitDefinition = true, .linkage = ir::Linkage::External};
}

auto Codegen::fieldAddress(SourceLocation loc, ir::ValueRef objectPtr,
                           FieldSymbol* field,
                           const ClassLayout::MemberInfo& info)
    -> ir::ValueRef {
  ir::ValueRef address;
  if (is_potentially_overlapping_subobject(field)) {
    auto fieldPointerType = emitter_.rebindPointerType(
        emitter_.typeOf(objectPtr), convertType(field->type()));
    address = displacedAddress(loc, fieldPointerType, objectPtr,
                               static_cast<std::intmax_t>(info.offset));
  } else {
    address = memberAddress(loc, objectPtr, field->type(), info.index);
  }
  recordSubobjectAddress(address, field->type(), objectPtr,
                         symbol_cast<ClassSymbol>(field->parent())->type(),
                         info.offset);
  return address;
}

auto Codegen::memberAddress(SourceLocation loc, ir::ValueRef objectPtr,
                            ir::TypeRef memberType, std::uint32_t index)
    -> ir::ValueRef {
  auto ptrType =
      emitter_.rebindPointerType(emitter_.typeOf(objectPtr), memberType);
  return emitter_.memberAddress(loc, ptrType, objectPtr, index);
}

auto Codegen::vptrAddress(SourceLocation loc, ir::ValueRef objectPtr)
    -> ir::ValueRef {
  auto i8PtrType = emitter_.pointerType(emitter_.integerType(8));
  auto addressType =
      emitter_.rebindPointerType(emitter_.typeOf(objectPtr), i8PtrType);
  return emitter_.bitcast(loc, addressType, objectPtr);
}

auto Codegen::requiresVTT(ClassSymbol* classSymbol) const -> bool {
  if (!classSymbol) return false;
  return classSymbol->hasVirtualBaseSubobjects();
}

auto Codegen::takesVTTParameter(FunctionSymbol* function) const -> bool {
  if (!function || function->isStructorVariant()) return false;
  if (!function->isConstructor() && !function->isDestructor()) return false;
  return requiresVTT(symbol_cast<ClassSymbol>(function->parent()));
}

auto Codegen::vttParameter(FunctionSymbol* function) -> ir::ValueRef {
  constexpr unsigned kVTTParameterIndex = 1;
  if (!entryBlock_ || !takesVTTParameter(function)) return {};
  if (inlinedConstructor_) return inlinedConstructor_->vtt;
  return emitter_.blockParameter(entryBlock_, kVTTParameterIndex);
}

auto Codegen::constructionVTableName(ClassSymbol* completeClass,
                                     const VTableLayout::Group& group)
    -> std::string {
  ExternalNameEncoder encoder{unit_};
  return encoder.encodeConstructionVTable(
      completeClass, static_cast<std::int64_t>(group.offset), group.base);
}

void Codegen::generateVTT(ClassSymbol* completeClass,
                          const VTableEmission& emission) {
  if (!requiresVTT(completeClass)) return;

  auto vtableLayout = completeClass->vtableLayout();
  if (!vtableLayout || vtableLayout->vtt.empty()) return;

  ExternalNameEncoder encoder{unit_};
  auto name = encoder.encodeVTT(completeClass);
  if (emitter_.symbolExists(name)) return;

  auto loc = completeClass->location();

  std::vector<std::string> groupNames;
  for (const auto& group : vtableLayout->constructionGroups) {
    groupNames.push_back(constructionVTableName(completeClass, group));
    emitVTableGroup(loc, groupNames.back(), group.base, group, emission);
  }

  auto i8PtrType = emitter_.pointerType(emitter_.integerType(8));
  auto arrayType = this->arrayType(i8PtrType, vtableLayout->vtt.size());

  auto guard = ir::InsertionGuard(emitter_);
  emitter_.setModuleInsertionPoint(true);
  auto global =
      this->declareGlobal(loc, {.name = name,
                                .type = arrayType,
                                .linkage = emission.linkage,
                                .isConstant = true,
                                .alignment = static_cast<std::uint64_t>(0),
                                .initializer = ir::Initializer(),
                                .unknownLocation = false});
  if (!emission.emitDefinition) return;

  auto mainName = ExternalNameEncoder{unit_}.encodeVTable(completeClass);

  emitter_.beginGlobalInitializer(global);
  auto value = emitter_.undef(loc, arrayType);
  auto indexType = convertType(control()->getIntType());

  for (std::size_t index = 0; index < vtableLayout->vtt.size(); ++index) {
    const auto& entry = vtableLayout->vtt[index];
    const auto& group =
        entry.group < 0
            ? vtableLayout->main
            : vtableLayout
                  ->constructionGroups[static_cast<std::size_t>(entry.group)];
    const auto& tableName =
        entry.group < 0 ? mainName
                        : groupNames[static_cast<std::size_t>(entry.group)];
    auto tableType = this->arrayType(i8PtrType, group.wordCount());
    auto table = emitter_.addressOfSymbol(loc, emitter_.pointerType(tableType),
                                          tableName);
    auto addressPointIndex = emitter_.constantInt(
        loc, indexType, group.addressPointIndex(entry.table));
    auto addressPoint = emitter_.pointerAdd(
        loc, emitter_.pointerType(i8PtrType), table, addressPointIndex);
    auto address = emitter_.bitcast(loc, i8PtrType, addressPoint);
    value = emitter_.insertValue(loc, arrayType, value, address,
                                 static_cast<std::int64_t>(index));
  }
  emitter_.ret(loc, {&value, 1});
}

auto Codegen::vttAddress(SourceLocation loc, ClassSymbol* completeClass,
                         std::size_t index) -> ir::ValueRef {
  generateVTable(completeClass);
  auto vtableLayout = completeClass->vtableLayout();
  ExternalNameEncoder encoder{unit_};
  auto name = encoder.encodeVTT(completeClass);
  auto i8PtrType = emitter_.pointerType(emitter_.integerType(8));
  auto arrayType = this->arrayType(i8PtrType, vtableLayout->vtt.size());
  auto arrayPtrType = emitter_.pointerType(arrayType);
  auto address = emitter_.addressOfSymbol(loc, arrayPtrType, name);
  auto indexType = convertType(control()->getIntType());
  auto offset = emitter_.constantInt(loc, indexType, index);
  return emitter_.pointerAdd(loc, emitter_.pointerType(i8PtrType), address,
                             offset);
}

void Codegen::generateVTable(ClassSymbol* classSymbol) {
  auto layout = classSymbol->layout();
  if (!layout || !layout->hasVtable()) return;

  if (!emittedVTables_.insert(classSymbol).second) return;

  auto vtableLayout = classSymbol->vtableLayout();
  if (!vtableLayout) return;

  ExternalNameEncoder encoder{unit_};
  auto vtableName = encoder.encodeVTable(classSymbol);

  auto emission = vtableEmission(classSymbol);
  emitVTableGroup(classSymbol->location(), vtableName, classSymbol,
                  vtableLayout->main, emission);

  generateVTT(classSymbol, emission);
}

auto Codegen::findOrCreateUnimplementedVirtual(SourceLocation loc,
                                               std::string_view name)
    -> ir::FunctionRef {
  if (auto existingFunc = this->findFunction(name)) {
    return existingFunc;
  }

  auto guard = ir::InsertionGuard(emitter_);
  emitter_.setModuleInsertionPoint(true);

  auto funcType = emitter_.functionType({}, {}, /*isVariadic=*/false);

  return this->declareFunction(
      loc, {.name = name, .type = funcType, .linkage = ir::Linkage::External});
}

auto Codegen::findOrCreateCxaGuardFunction(SourceLocation loc, bool acquire)
    -> ir::FunctionRef {
  const std::string_view name =
      acquire ? "__cxa_guard_acquire" : "__cxa_guard_release";
  if (auto existing = findFunction(name)) return existing;
  auto guard = ir::InsertionGuard(emitter_);
  emitter_.setModuleInsertionPoint(true);
  const ir::TypeRef parameters[] = {
      emitter_.pointerType(emitter_.integerType(64))};
  std::vector<ir::TypeRef> results;
  if (acquire) results.push_back(emitter_.integerType(32));
  auto type = emitter_.functionType(parameters, results, false);
  return declareFunction(
      loc, {.name = name, .type = type, .linkage = ir::Linkage::External});
}

auto Codegen::findOrCreateCxaAtexit(SourceLocation loc, bool threadLocal)
    -> ir::FunctionRef {
  std::string_view name;
  if (!threadLocal) {
    name = "__cxa_atexit";
  } else if (control()->memoryLayout()->isDarwin()) {
    name = "_tlv_atexit";
  } else {
    name = "__cxa_thread_atexit";
  }

  if (auto existingFunc = this->findFunction(name)) {
    return existingFunc;
  }

  auto guard = ir::InsertionGuard(emitter_);
  emitter_.setModuleInsertionPoint(true);

  auto i8Type = emitter_.integerType(8);
  auto i8PtrType = emitter_.pointerType(i8Type);
  std::vector<ir::TypeRef> paramTypes{i8PtrType, i8PtrType};
  std::vector<ir::TypeRef> resultTypes;
  if (!threadLocal || !control()->memoryLayout()->isDarwin()) {
    paramTypes.push_back(i8PtrType);
    resultTypes.push_back(emitter_.integerType(32));
  }
  auto funcType = emitter_.functionType(paramTypes, resultTypes, /*isVariadic=*/
                                        false);
  auto linkageAttr = ir::Linkage::External;

  return this->declareFunction(
      loc, {.name = name, .type = funcType, .linkage = linkageAttr});
}

auto Codegen::findOrCreateDsoHandle(SourceLocation loc) -> ir::GlobalRef {
  const std::string_view name = "__dso_handle";

  if (auto existing = this->findGlobal(name)) {
    return existing;
  }

  auto guard = ir::InsertionGuard(emitter_);
  emitter_.setModuleInsertionPoint(true);

  auto i8Type = emitter_.integerType(8);
  auto linkageAttr = ir::Linkage::External;

  ir::Initializer alignmentAttr;

  return this->declareGlobal(
      loc, {.name = name,
            .type = i8Type,
            .linkage = linkageAttr,
            .visibility = ir::Visibility::Hidden,
            .isConstant = /*isConstant=*/false,
            .alignment =
                static_cast<std::uint64_t>(alignmentAttr.integer.toUIntMax()),
            .initializer = /*initializer=*/ir::Initializer(),
            .unknownLocation = false});
}

void Codegen::emitGlobalVarDtorRegistration(Symbol* symbol, const Type* type,
                                            FunctionSymbol* dtor,
                                            ir::GlobalRef global,
                                            SourceLocation loc) {
  auto savedInsertionPoint = emitter_.saveInsertionPoint();

  const bool threadLocal =
      unit_->typeTraits().has_thread_storage_duration(symbol);

  auto i8Type = emitter_.integerType(8);
  auto i8PtrType = emitter_.pointerType(i8Type);

  std::string thunkName = "__cxx_global_array_dtor";
  if (globalVarDtorCount_ > 0) {
    thunkName = std::format("__cxx_global_array_dtor.{}", globalVarDtorCount_);
  }
  ++globalVarDtorCount_;

  std::vector<ir::TypeRef> paramTypes{i8PtrType};
  std::vector<ir::TypeRef> resultTypes;
  auto funcType =
      emitter_.functionType(paramTypes, resultTypes, /*isVariadic=*/false);
  emitter_.setModuleInsertionPoint(false);

  auto thunkFunc = this->declareFunction(
      loc, ir::FunctionInfo{.name = thunkName,
                            .type = funcType,
                            .linkage = ir::Linkage::Internal});

  {
    auto scope = FunctionEmissionScope{*this, thunkFunc};

    entryBlock_ = emitter_.createBlock(thunkFunc);
    auto object = emitter_.addBlockParameter(entryBlock_, i8PtrType, loc);
    emitter_.setInsertionBlock(entryBlock_);

    auto ptrType = emitter_.pointerType(convertType(type));
    auto addr = threadLocal ? emitter_.bitcast(loc, ptrType, object)
                            : emitter_.addressOfSymbol(
                                  loc, ptrType, this->globalName(global));

    if (traits.is_array(type)) {
      auto count =
          arrayElementCount(loc, type, convertType(control()->getSizeType()));
      emitArrayDestruction(loc, addr, traits.remove_all_extents(type), count);
    } else {
      (void)emitCall(symbol->location(), dtor, {addr}, {});
    }

    emitter_.ret(loc, {});
  }

  emitter_.setModuleInsertionPoint(false);

  auto atexitFunc = findOrCreateCxaAtexit(loc, threadLocal);

  emitter_.restoreInsertionPoint(savedInsertionPoint);

  auto thunkPtr =
      emitter_.addressOfSymbol(loc, i8PtrType, this->functionName(thunkFunc));
  auto objectPtr = threadLocal ? emitter_.addressOfSymbol(
                                     loc, i8PtrType, this->globalName(global))
                               : emitter_.nullPointer(loc, i8PtrType);
  std::vector<ir::ValueRef> args{thunkPtr, objectPtr};
  if (!threadLocal || !control()->memoryLayout()->isDarwin()) {
    auto dsoHandle = findOrCreateDsoHandle(loc);
    args.push_back(
        emitter_.addressOfSymbol(loc, i8PtrType, this->globalName(dsoHandle)));
  }
  auto callResultTypes = emitter_.functionResultTypes(atexitFunc);
  (void)emitter_.call(implicitLocation(loc),
                      {.callee = this->functionName(atexitFunc),
                       .arguments = args,
                       .results = callResultTypes});
}

auto Codegen::completeObjectDtor(FunctionSymbol* dtor) -> FunctionSymbol* {
  if (auto variant = dtor->completeObjectVariant()) return variant;
  return dtor;
}
}  // namespace cxx
