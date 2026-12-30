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
#include <cxx/codegen/codegen.h>
#include <cxx/control.h>
#include <cxx/external_name_encoder.h>
#include <cxx/memory_layout.h>
#include <cxx/names.h>
#include <cxx/symbols.h>
#include <cxx/translation_unit.h>
#include <cxx/type_traits.h>
#include <cxx/types.h>
#include <cxx/views/symbols.h>

#include <algorithm>
#include <format>

namespace cxx {

struct Codegen::BlockTypeEncoder {
  enum Option : unsigned {
    kExpandPointedToStructures = 1u << 0,
    kExpandStructures = 1u << 1,
    kOutermost = 1u << 2,
    kStructField = 1u << 3,
  };

  struct LayoutEntry {
    std::uint64_t bitOffset = 0;
    Symbol* member = nullptr;
  };

  Codegen& gen;
  std::string& out;
  unsigned options = 0;

  [[nodiscard]] auto has(Option option) const -> bool {
    return (options & option) != 0;
  }

  void encode(const Type* type, unsigned nestedOptions) const {
    visit(BlockTypeEncoder{gen, out, nestedOptions}, type);
  }

  [[nodiscard]] auto memoryLayout() const -> const MemoryLayout* {
    return gen.control()->memoryLayout();
  }

  [[nodiscard]] auto longIs32Bits() const -> bool {
    return memoryLayout()->sizeOfLong() == 4;
  }

  void operator()(const VoidType*) const { out += 'v'; }
  void operator()(const BoolType*) const { out += 'B'; }

  void operator()(const CharType* type) const {
    out += gen.traits.is_signed(type) ? 'c' : 'C';
  }

  void operator()(const SignedCharType*) const { out += 'c'; }
  void operator()(const UnsignedCharType*) const { out += 'C'; }
  void operator()(const Char8Type*) const { out += 'C'; }
  void operator()(const Char16Type*) const { out += 'S'; }
  void operator()(const Char32Type*) const { out += 'I'; }
  void operator()(const WideCharType*) const { out += 'i'; }
  void operator()(const ShortIntType*) const { out += 's'; }
  void operator()(const UnsignedShortIntType*) const { out += 'S'; }
  void operator()(const IntType*) const { out += 'i'; }
  void operator()(const UnsignedIntType*) const { out += 'I'; }
  void operator()(const LongIntType*) const {
    out += longIs32Bits() ? 'l' : 'q';
  }

  void operator()(const UnsignedLongIntType*) const {
    out += longIs32Bits() ? 'L' : 'Q';
  }

  void operator()(const LongLongIntType*) const { out += 'q'; }
  void operator()(const UnsignedLongLongIntType*) const { out += 'Q'; }
  void operator()(const Int128Type*) const { out += 't'; }
  void operator()(const UnsignedInt128Type*) const { out += 'T'; }
  void operator()(const FloatType*) const { out += 'f'; }
  void operator()(const DoubleType*) const { out += 'd'; }
  void operator()(const LongDoubleType*) const { out += 'D'; }
  void operator()(const NullptrType*) const { out += '*'; }
  void operator()(const HalfType*) const { out += ' '; }
  void operator()(const Float16Type*) const { out += ' '; }
  void operator()(const Float128Type*) const { out += ' '; }

  void operator()(const EnumType* type) const {
    auto enumSymbol = type->symbol();
    if (!enumSymbol->hasFixedUnderlyingType()) {
      out += 'i';
      return;
    }
    encode(type->underlyingType(), 0);
  }

  void operator()(const ScopedEnumType* type) const {
    encode(type->underlyingType(), 0);
  }

  void operator()(const QualType* type) const {
    encode(type->elementType(), options);
  }

  void operator()(const ComplexType* type) const {
    out += 'j';
    encode(type->elementType(), 0);
  }

  void operator()(const AtomicType* type) const {
    out += 'A';
    encode(type->elementType(), 0);
  }

  void operator()(const PointerType* type) const {
    pointer(type->elementType());
  }

  void operator()(const LvalueReferenceType* type) const {
    pointer(type->elementType());
  }

  void operator()(const RvalueReferenceType* type) const {
    pointer(type->elementType());
  }

  void operator()(const BoundedArrayType* type) const {
    out += std::format("[{}", type->size());
    encode(type->elementType(), options & kExpandStructures);
    out += ']';
  }

  void operator()(const UnboundedArrayType* type) const {
    if (has(kStructField)) {
      out += "[0";
      encode(type->elementType(), options & kExpandStructures);
      out += ']';
      return;
    }
    out += '^';
    encode(type->elementType(), options & kExpandStructures);
  }

  void operator()(const FunctionType*) const { out += '?'; }
  void operator()(const BlockPointerType*) const { out += "@?"; }

  void operator()(const ClassType* type) const { record(type->symbol()); }

  template <typename T>
  void operator()(const T*) const {}

  [[nodiscard]] auto pointeeIsReadOnly(const Type* pointee) const -> bool {
    while (auto pointer = unqualified_cast<PointerType>(pointee))
      pointee = pointer->elementType();
    return gen.traits.is_const(pointee);
  }

  [[nodiscard]] auto isNarrowCharacter(const Type* type) const -> bool {
    struct IsNarrowCharacter {
      auto operator()(const CharType*) const -> bool { return true; }
      auto operator()(const SignedCharType*) const -> bool { return true; }
      auto operator()(const UnsignedCharType*) const -> bool { return true; }
      auto operator()(const Type*) const -> bool { return false; }
    };
    return visit(IsNarrowCharacter{}, gen.traits.remove_cv(type));
  }

  void pointer(const Type* pointee) const {
    if (has(kOutermost) && pointeeIsReadOnly(pointee)) out += 'r';

    if (isNarrowCharacter(pointee)) {
      out += '*';
      return;
    }

    auto classType = unqualified_cast<ClassType>(pointee);
    if (classType && gen.unit_->language() == LanguageKind::kCXX &&
        encodesTemplateSpecialization(pointee,
                                      has(kExpandPointedToStructures))) {
      out += "^v";
      return;
    }

    out += '^';
    encode(pointee,
           has(kExpandPointedToStructures) ? unsigned{kExpandStructures} : 0);
  }

  [[nodiscard]] auto encodesTemplateSpecialization(
      const Type* type, bool visitBasesAndFields) const -> bool {
    type = gen.traits.remove_all_extents(gen.traits.remove_cv(type));

    if (auto pointer = unqualified_cast<PointerType>(type))
      return encodesTemplateSpecialization(pointer->elementType(), false);

    auto classType = unqualified_cast<ClassType>(type);
    if (!classType) return false;

    auto classSymbol = classType->symbol();
    if (classSymbol->isSpecialization()) return true;

    auto definition = classSymbol->resolvedDefinition();
    if (!definition || !definition->isComplete() || !visitBasesAndFields)
      return false;

    for (auto base : definition->baseClasses()) {
      if (encodesTemplateSpecialization(base->symbol()->type(), true))
        return true;
    }

    for (auto field : views::members(definition) | views::non_static_fields) {
      if (encodesTemplateSpecialization(field->type(), true)) return true;
    }

    return false;
  }

  [[nodiscard]] auto recordName(ClassSymbol* classSymbol) const -> std::string {
    auto identifier = name_cast<Identifier>(classSymbol->name());
    if (!identifier) return "?";

    auto name = std::string{identifier->name()};
    if (!classSymbol->isSpecialization()) return name;

    name += '<';
    auto first = true;
    for (const auto& argument : classSymbol->templateArguments()) {
      if (!first) name += ", ";
      first = false;
      name += to_string(argument);
    }
    name += '>';
    return name;
  }

  void record(ClassSymbol* classSymbol) const {
    auto definition = classSymbol->resolvedDefinition();
    if (!definition) definition = classSymbol;

    const auto isUnion = definition->isUnion();
    out += isUnion ? '(' : '{';
    out += recordName(definition);

    if (has(kExpandStructures)) {
      out += '=';
      if (!isUnion) {
        structure(definition, true);
      } else if (auto layout = definition->layout()) {
        for (auto field :
             views::members(definition) | views::non_static_fields) {
          member(field, layout);
        }
      }
    }

    out += isUnion ? ')' : '}';
  }

  void member(FieldSymbol* field, const ClassLayout* layout) const {
    if (field->bitFieldWidth()) {
      auto info = layout->getFieldInfo(field);
      out += std::format("b{}", info ? info->bitWidth : 0);
      return;
    }
    encode(field->type(), kExpandStructures | kStructField);
  }

  [[nodiscard]] auto isAbiEmptyClass(ClassSymbol* classSymbol) const -> bool {
    auto layout = classSymbol->layout();
    return layout && layout->isAbiEmpty();
  }

  [[nodiscard]] auto isZeroSizeField(FieldSymbol* field) const -> bool {
    if (field->bitFieldWidth() || !field->isNoUniqueAddress()) return false;
    auto classType = unqualified_cast<ClassType>(field->type());
    return classType && isAbiEmptyClass(classType->symbol());
  }

  [[nodiscard]] auto hasFlexibleArrayMember(ClassSymbol* classSymbol) const
      -> bool {
    FieldSymbol* last = nullptr;
    for (auto field : views::members(classSymbol) | views::non_static_fields)
      last = field;
    return last && gen.traits.is_unbounded_array(last->type());
  }

  void structure(ClassSymbol* classSymbol, bool includeVirtualBases) const {
    if (!classSymbol->isComplete()) return;
    auto layout = classSymbol->layout();
    if (!layout) return;

    std::vector<LayoutEntry> entries;

    for (auto base : classSymbol->baseClasses()) {
      if (base->isVirtual()) continue;
      auto baseClass = symbol_cast<ClassSymbol>(base->symbol());
      if (!baseClass || isAbiEmptyClass(baseClass)) continue;
      auto info = layout->getBaseInfo(baseClass);
      if (!info) continue;
      entries.push_back({.bitOffset = info->offset * 8, .member = baseClass});
    }

    for (auto field : views::members(classSymbol) | views::non_static_fields) {
      if (isZeroSizeField(field)) continue;
      auto info = layout->getFieldInfo(field);
      if (!info) continue;
      entries.push_back(
          {.bitOffset = info->offset * 8 + info->bitOffset, .member = field});
    }

    if (includeVirtualBases) {
      for (auto virtualBase : layout->virtualBases()) {
        if (isAbiEmptyClass(virtualBase)) continue;
        auto info = layout->getVirtualBaseInfo(virtualBase);
        if (!info) continue;
        const auto bitOffset = info->offset * 8;
        if (bitOffset < layout->nonVirtualSize() * 8) continue;
        auto occupied = std::ranges::any_of(entries, [&](const auto& entry) {
          return entry.bitOffset == bitOffset;
        });
        if (occupied) continue;
        entries.push_back({.bitOffset = bitOffset, .member = virtualBase});
      }
    }

    const auto size =
        includeVirtualBases ? layout->size() : layout->nonVirtualSize();

    std::ranges::stable_sort(entries, {}, &LayoutEntry::bitOffset);

    if (layout->hasVtable() &&
        (entries.empty() || entries.front().bitOffset != 0))
      out += "^^?";

    for (const auto& entry : entries) {
      if (!hasFlexibleArrayMember(classSymbol) && entry.bitOffset >= size * 8)
        break;
      if (auto baseClass = symbol_cast<ClassSymbol>(entry.member)) {
        structure(baseClass, false);
        continue;
      }
      member(symbol_cast<FieldSymbol>(entry.member), layout);
    }
  }
};

Codegen::BlockNamingContext::BlockNamingContext(
    Codegen& gen, std::optional<std::string> function)
    : gen_(gen),
      enclosing_(std::exchange(gen.blockNamingFunction_, std::move(function))) {
  gen_.numberedLocalBlocks_.clear();
}

Codegen::BlockNamingContext::~BlockNamingContext() {
  gen_.blockNamingFunction_ = std::move(enclosing_);
}

auto Codegen::namesBlocksAfterBaseObjectVariant(FunctionSymbol* function) const
    -> bool {
  if (function->isDestructor()) {
    auto definition = function->declaration();
    return !definition ||
           !ast_cast<TryStatementFunctionBodyAST>(definition->functionBody);
  }
  if (!function->isConstructor() || !function->hasBaseObjectVariant())
    return false;
  if (type_cast<FunctionType>(function->type())->isVariadic()) return false;
  return !function->delegatingConstructor();
}

auto Codegen::blockNamingFunction(FunctionSymbol* function,
                                  ir::FunctionRef emitted) -> std::string {
  auto principal =
      function->isStructorVariant() ? function->structorPrincipal() : function;
  if (!namesBlocksAfterBaseObjectVariant(principal))
    return std::string{functionName(emitted)};
  ExternalNameEncoder encoder{unit_};
  encoder.setStructorVariant(ExternalNameEncoder::StructorVariant::Base);
  return encoder.encode(emittedFunctionSymbol(principal));
}

auto Codegen::availableSymbolName(std::string_view name) -> std::string {
  if (!findFunction(name) && !findGlobal(name)) return std::string{name};
  for (auto& counter = uniqueSymbolNames_[name];;) {
    auto candidate = std::format("{}.{}", name, ++counter);
    if (!findFunction(candidate) && !findGlobal(candidate)) return candidate;
  }
}

auto Codegen::blockInvokeName(BlockLiteralSymbol* block) -> std::string {
  auto suffix = [](std::uint32_t id) -> std::string {
    if (id == 0) return "_block_invoke";
    return std::format("_block_invoke_{}", id + 1);
  };

  auto number = [block](std::vector<BlockLiteralSymbol*>& numbered) {
    auto it = std::ranges::find(numbered, block);
    if (it == numbered.end()) it = numbered.insert(it, block);
    return static_cast<std::uint32_t>(it - numbered.begin());
  };

  if (blockNamingFunction_) {
    auto id = number(numberedLocalBlocks_);
    return std::format("__{}{}", *blockNamingFunction_, suffix(id));
  }

  auto id = number(numberedGlobalBlocks_);
  std::string prefix;
  if (initializedGlobal_) prefix = globalSymbolName(initializedGlobal_);
  return prefix + suffix(id);
}

auto Codegen::blockInvokeUsesStret(const Type* returnType) -> bool {
  const auto returnAbi =
      classifyClassValueAbi(returnType, ClassValueAbiContext::Return);
  if (returnAbi.kind != ClassValueAbi::Kind::Indirect) return false;
  return !control()->memoryLayout()->isAArch64();
}

auto Codegen::blockSignature(BlockLiteralSymbol* block) -> std::string {
  auto functionType = type_cast<FunctionType>(block->type());
  auto memoryLayout = control()->memoryLayout();
  const auto intSize =
      memoryLayout->sizeOf(control()->getIntType()).value_or(4);

  auto encodingSize = [&](const Type* type) -> std::uint64_t {
    if (traits.is_array(type)) return memoryLayout->sizeOfPointer();
    auto size = memoryLayout->sizeOf(traits.remove_reference(type));
    if (!size || *size == 0) return 0;
    if (traits.is_integral_or_enum(type))
      return std::max<std::uint64_t>(*size, intSize);
    return *size;
  };

  std::string signature;
  const auto outermost = unsigned{BlockTypeEncoder::kExpandPointedToStructures |
                                  BlockTypeEncoder::kExpandStructures |
                                  BlockTypeEncoder::kOutermost};

  auto encoder = BlockTypeEncoder{*this, signature, outermost};
  encoder.encode(functionType->returnType(), outermost);

  std::uint64_t offset = memoryLayout->sizeOfPointer();
  for (auto parameterType : functionType->parameterTypes())
    offset += encodingSize(parameterType);

  signature += std::format("{}@?0", offset);

  offset = memoryLayout->sizeOfPointer();
  for (auto parameterType : functionType->parameterTypes()) {
    encoder.encode(parameterType, outermost);
    signature += std::format("{}", offset);
    offset += encodingSize(parameterType);
  }

  return signature;
}

auto Codegen::blockDescriptor(SourceLocation loc, std::uint64_t literalSize,
                              std::string_view signature) -> std::string {
  auto i8Type = emitter_.integerType(8);
  auto i8PtrType = emitter_.pointerType(i8Type);
  auto sizeType = convertType(control()->getUnsignedLongIntType());

  std::string bytes{signature};
  bytes.push_back('\0');

  auto guard = ir::InsertionGuard(emitter_);
  emitter_.setModuleInsertionPoint(true);

  auto signatureName = newUniqueSymbolName(".str");
  (void)declareGlobal(loc, {.name = signatureName,
                            .type = arrayType(i8Type, bytes.size()),
                            .linkage = ir::Linkage::Internal,
                            .isConstant = true,
                            .alignment = std::uint64_t{1},
                            .initializer = ir::Initializer::byteString(bytes),
                            .unknownLocation = false});

  auto name = availableSymbolName("__block_descriptor_tmp");
  auto recordType = declareClassType(name, false);
  const ir::TypeRef fieldTypes[] = {sizeType, sizeType, i8PtrType, i8PtrType};
  defineClassType(recordType, fieldTypes, false, 1);

  auto descriptor = declareGlobal(
      loc, {.name = name,
            .type = recordType,
            .linkage = ir::Linkage::Internal,
            .isConstant = true,
            .alignment = static_cast<std::uint64_t>(pointerSize()),
            .initializer = ir::Initializer(),
            .unknownLocation = false});

  emitter_.beginGlobalInitializer(descriptor);

  const ir::ValueRef fields[] = {
      emitter_.constantInt(loc, sizeType, 0),
      emitter_.constantInt(loc, sizeType,
                           static_cast<std::int64_t>(literalSize)),
      emitter_.addressOfSymbol(loc, i8PtrType, signatureName),
      emitter_.nullPointer(loc, i8PtrType)};

  auto record = emitter_.undef(loc, recordType);
  for (std::size_t index = 0; index < std::size(fields); ++index) {
    record = emitter_.insertValue(loc, recordType, record, fields[index],
                                  static_cast<std::int64_t>(index));
  }
  emitter_.ret(loc, {&record, 1});

  return name;
}

auto Codegen::globalBlockLiteral(BlockLiteralSymbol* block) -> std::string {
  if (auto it = globalBlocks_.find(block); it != globalBlocks_.end())
    return it->second;

  auto ast = block->declaration();
  auto loc = ast->caretLoc;
  auto functionType = type_cast<FunctionType>(block->type());

  auto invokeName = availableSymbolName(blockInvokeName(block));
  auto invoke = defineBlockInvoke(block, invokeName);

  auto i8Type = emitter_.integerType(8);
  auto i8PtrType = emitter_.pointerType(i8Type);
  auto i32Type = emitter_.integerType(32);
  const auto literalSize = static_cast<std::uint64_t>(3 * pointerSize() + 8);

  auto descriptor = blockDescriptor(loc, literalSize, blockSignature(block));

  constexpr std::int64_t kBlockIsGlobal = 1 << 28;
  constexpr std::int64_t kBlockUseStret = 1 << 29;
  constexpr std::int64_t kBlockHasSignature = 1 << 30;

  auto flags = kBlockIsGlobal | kBlockHasSignature;
  if (blockInvokeUsesStret(functionType->returnType())) flags |= kBlockUseStret;

  auto guard = ir::InsertionGuard(emitter_);
  emitter_.setModuleInsertionPoint(true);

  constexpr std::string_view concreteGlobalBlock = "_NSConcreteGlobalBlock";
  if (!findGlobal(concreteGlobalBlock)) {
    (void)declareGlobal(SourceLocation{}, {.name = concreteGlobalBlock,
                                           .type = i8PtrType,
                                           .linkage = ir::Linkage::External,
                                           .unknownLocation = true});
  }

  auto name = availableSymbolName("__block_literal_global");
  auto recordType = declareClassType(name, false);
  const ir::TypeRef fieldTypes[] = {i8PtrType, i32Type, i32Type, i8PtrType,
                                    i8PtrType};
  defineClassType(recordType, fieldTypes, false, 1);

  auto literal = declareGlobal(
      loc, {.name = name,
            .type = recordType,
            .linkage = ir::Linkage::Internal,
            .isConstant = true,
            .alignment = static_cast<std::uint64_t>(pointerSize()),
            .initializer = ir::Initializer(),
            .unknownLocation = false});

  emitter_.beginGlobalInitializer(literal);

  const ir::ValueRef fields[] = {
      emitter_.addressOfSymbol(loc, i8PtrType, concreteGlobalBlock),
      emitter_.constantInt(loc, i32Type, flags),
      emitter_.constantInt(loc, i32Type, 0),
      emitter_.addressOfSymbol(loc, i8PtrType, functionName(invoke)),
      emitter_.addressOfSymbol(loc, i8PtrType, descriptor)};

  auto record = emitter_.undef(loc, recordType);
  for (std::size_t index = 0; index < std::size(fields); ++index) {
    record = emitter_.insertValue(loc, recordType, record, fields[index],
                                  static_cast<std::int64_t>(index));
  }
  emitter_.ret(loc, {&record, 1});

  globalBlocks_.emplace(block, name);
  return name;
}

auto Codegen::constantBlockLiteralAddress(SourceLocation loc,
                                          BlockLiteralSymbol* block,
                                          ir::TypeRef pointerType)
    -> ir::ValueRef {
  if (!globalBlocks_.contains(block)) {
    auto naming = BlockNamingContext{*this, std::nullopt};
    (void)globalBlockLiteral(block);
  }
  return emitter_.addressOfSymbol(loc, pointerType, globalBlockLiteral(block));
}

}  // namespace cxx
