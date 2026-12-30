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

#include <cxx/codegen/codegen.h>
#include <cxx/codegen/emitter.h>
#include <cxx/const_int.h>
#include <cxx/control.h>
#include <cxx/external_name_encoder.h>
#include <cxx/literals.h>
#include <cxx/memory_layout.h>
#include <cxx/names.h>
#include <cxx/symbols.h>
#include <cxx/translation_unit.h>
#include <cxx/type_traits.h>
#include <cxx/types.h>
#include <cxx/views/symbols.h>

#include <algorithm>
#include <bit>
#include <format>
#include <limits>
#include <set>

namespace cxx {

struct Codegen::ConvertType {
  Codegen& gen;

  [[nodiscard]] auto control() const { return gen.control(); }
  [[nodiscard]] auto memoryLayout() const { return control()->memoryLayout(); }

  auto getExprType() const -> ir::TypeRef;
  auto getIntType(const Type* type, bool isSigned) -> ir::TypeRef;

  auto operator()(const VoidType* type) -> ir::TypeRef;
  auto operator()(const NullptrType* type) -> ir::TypeRef;
  auto operator()(const DecltypeAutoType* type) -> ir::TypeRef;
  auto operator()(const AutoType* type) -> ir::TypeRef;
  auto operator()(const BoolType* type) -> ir::TypeRef;
  auto operator()(const SignedCharType* type) -> ir::TypeRef;
  auto operator()(const ShortIntType* type) -> ir::TypeRef;
  auto operator()(const IntType* type) -> ir::TypeRef;
  auto operator()(const LongIntType* type) -> ir::TypeRef;
  auto operator()(const LongLongIntType* type) -> ir::TypeRef;
  auto operator()(const Int128Type* type) -> ir::TypeRef;
  auto operator()(const UnsignedCharType* type) -> ir::TypeRef;
  auto operator()(const UnsignedShortIntType* type) -> ir::TypeRef;
  auto operator()(const UnsignedIntType* type) -> ir::TypeRef;
  auto operator()(const UnsignedLongIntType* type) -> ir::TypeRef;
  auto operator()(const UnsignedLongLongIntType* type) -> ir::TypeRef;
  auto operator()(const UnsignedInt128Type* type) -> ir::TypeRef;
  auto operator()(const CharType* type) -> ir::TypeRef;
  auto operator()(const Char8Type* type) -> ir::TypeRef;
  auto operator()(const Char16Type* type) -> ir::TypeRef;
  auto operator()(const Char32Type* type) -> ir::TypeRef;
  auto operator()(const WideCharType* type) -> ir::TypeRef;
  auto operator()(const FloatType* type) -> ir::TypeRef;
  auto operator()(const DoubleType* type) -> ir::TypeRef;
  auto operator()(const LongDoubleType* type) -> ir::TypeRef;
  auto operator()(const HalfType* type) -> ir::TypeRef;
  auto operator()(const Float16Type* type) -> ir::TypeRef;
  auto operator()(const Float128Type* type) -> ir::TypeRef;
  auto operator()(const QualType* type) -> ir::TypeRef;
  auto operator()(const BoundedArrayType* type) -> ir::TypeRef;
  auto operator()(const UnboundedArrayType* type) -> ir::TypeRef;
  auto operator()(const PointerType* type) -> ir::TypeRef;
  auto operator()(const LvalueReferenceType* type) -> ir::TypeRef;
  auto operator()(const RvalueReferenceType* type) -> ir::TypeRef;
  auto operator()(const FunctionType* type) -> ir::TypeRef;
  auto operator()(const ClassType* type) -> ir::TypeRef;
  auto operator()(const EnumType* type) -> ir::TypeRef;
  auto operator()(const ScopedEnumType* type) -> ir::TypeRef;
  auto operator()(const MemberObjectPointerType* type) -> ir::TypeRef;
  auto operator()(const MemberFunctionPointerType* type) -> ir::TypeRef;
  auto operator()(const BlockPointerType* type) -> ir::TypeRef;
  auto getMemberPointerIntType() -> ir::TypeRef;
  auto operator()(const NamespaceType* type) -> ir::TypeRef;
  auto operator()(const TypeParameterType* type) -> ir::TypeRef;
  auto operator()(const TemplateTypeParameterType* type) -> ir::TypeRef;
  auto operator()(const TemplateTypeParameterSpecializationType* type)
      -> ir::TypeRef;
  auto operator()(const PackExpansionType* type) -> ir::TypeRef;
  auto operator()(const DecltypeType* type) -> ir::TypeRef;
  auto operator()(const UnresolvedNameType* type) -> ir::TypeRef;
  auto operator()(const UnresolvedBoundedArrayType* type) -> ir::TypeRef;
  auto operator()(const UnresolvedUnderlyingType* type) -> ir::TypeRef;
  auto operator()(const UnresolvedPackIndexType* type) -> ir::TypeRef;
  auto operator()(const UnresolvedBuiltinType* type) -> ir::TypeRef;
  auto operator()(const OverloadSetType* type) -> ir::TypeRef;
  auto operator()(const BuiltinVaListType* type) -> ir::TypeRef;
  auto operator()(const BuiltinMetaInfoType* type) -> ir::TypeRef;
  auto operator()(const BitIntType* type) -> ir::TypeRef;
  auto operator()(const UnsignedBitIntType* type) -> ir::TypeRef;
  auto operator()(const UnresolvedBitIntType* type) -> ir::TypeRef;

  auto operator()(const VectorType* type) -> ir::TypeRef;

  auto operator()(const UnresolvedVectorType* type) -> ir::TypeRef;
  auto operator()(const SveType* type) -> ir::TypeRef;
  auto operator()(const ComplexType* type) -> ir::TypeRef;
  auto operator()(const AtomicType* type) -> ir::TypeRef;
};

auto Codegen::convertType(const Type* type) -> ir::TypeRef {
  if (!type) return emitter_.unresolvedType();

  return visit(ConvertType{*this}, type);
}

auto Codegen::ConvertType::getExprType() const -> ir::TypeRef {
  return gen.emitter_.unresolvedType();
}

auto Codegen::ConvertType::getIntType(const Type* type, bool isSigned)
    -> ir::TypeRef {
  const auto width = memoryLayout()->sizeOf(type).value() * 8;
  return gen.emitter_.integerType(static_cast<unsigned>(width));
}

auto Codegen::ConvertType::operator()(const VoidType* type) -> ir::TypeRef {
  return gen.emitter_.voidType();
}

auto Codegen::ConvertType::operator()(const NullptrType* type) -> ir::TypeRef {
  return gen.emitter_.pointerType(gen.emitter_.voidType());
}

auto Codegen::ConvertType::operator()(const DecltypeAutoType* type)
    -> ir::TypeRef {
  return getExprType();
}

auto Codegen::ConvertType::operator()(const AutoType* type) -> ir::TypeRef {
  return getExprType();
}

auto Codegen::ConvertType::operator()(const BoolType* type) -> ir::TypeRef {
  return gen.emitter_.integerType(1);
}

auto Codegen::ConvertType::operator()(const SignedCharType* type)
    -> ir::TypeRef {
  return getIntType(type, true);
}

auto Codegen::ConvertType::operator()(const ShortIntType* type) -> ir::TypeRef {
  return getIntType(type, true);
}

auto Codegen::ConvertType::operator()(const IntType* type) -> ir::TypeRef {
  return getIntType(type, true);
}

auto Codegen::ConvertType::operator()(const LongIntType* type) -> ir::TypeRef {
  return getIntType(type, true);
}

auto Codegen::ConvertType::operator()(const LongLongIntType* type)
    -> ir::TypeRef {
  return getIntType(type, true);
}

auto Codegen::ConvertType::operator()(const Int128Type* type) -> ir::TypeRef {
  return getIntType(type, true);
}

auto Codegen::ConvertType::operator()(const UnsignedCharType* type)
    -> ir::TypeRef {
  return getIntType(type, false);
}

auto Codegen::ConvertType::operator()(const UnsignedShortIntType* type)
    -> ir::TypeRef {
  return getIntType(type, false);
}

auto Codegen::ConvertType::operator()(const UnsignedIntType* type)
    -> ir::TypeRef {
  return getIntType(type, false);
}

auto Codegen::ConvertType::operator()(const UnsignedLongIntType* type)
    -> ir::TypeRef {
  return getIntType(type, false);
}

auto Codegen::ConvertType::operator()(const UnsignedLongLongIntType* type)
    -> ir::TypeRef {
  return getIntType(type, false);
}

auto Codegen::ConvertType::operator()(const UnsignedInt128Type* type)
    -> ir::TypeRef {
  return getIntType(type, false);
}

auto Codegen::ConvertType::operator()(const CharType* type) -> ir::TypeRef {
  return getIntType(type, true);
}

auto Codegen::ConvertType::operator()(const Char8Type* type) -> ir::TypeRef {
  return getIntType(type, false);
}

auto Codegen::ConvertType::operator()(const Char16Type* type) -> ir::TypeRef {
  return getIntType(type, false);
}

auto Codegen::ConvertType::operator()(const Char32Type* type) -> ir::TypeRef {
  return getIntType(type, false);
}

auto Codegen::ConvertType::operator()(const WideCharType* type) -> ir::TypeRef {
  return getIntType(type, true);
}

auto Codegen::ConvertType::operator()(const FloatType* type) -> ir::TypeRef {
  return gen.emitter_.floatingType(ir::FloatKind::Single);
}

auto Codegen::ConvertType::operator()(const DoubleType* type) -> ir::TypeRef {
  return gen.emitter_.floatingType(ir::FloatKind::Double);
}

auto Codegen::ConvertType::operator()(const LongDoubleType* type)
    -> ir::TypeRef {
  switch (memoryLayout()->longDoubleMantissaDigits()) {
    case 53:
      return gen.emitter_.floatingType(ir::FloatKind::Double);
    case 64:
      return gen.emitter_.floatingType(ir::FloatKind::X87DoubleExtended);
    default:
      return gen.emitter_.floatingType(ir::FloatKind::Quad);
  }
}

auto Codegen::ConvertType::operator()(const HalfType* type) -> ir::TypeRef {
  return gen.emitter_.floatingType(ir::FloatKind::Half);
}

auto Codegen::ConvertType::operator()(const Float16Type* type) -> ir::TypeRef {
  return gen.emitter_.floatingType(ir::FloatKind::Half);
}

auto Codegen::ConvertType::operator()(const Float128Type* type) -> ir::TypeRef {
  return gen.emitter_.floatingType(ir::FloatKind::Quad);
}

auto Codegen::ConvertType::operator()(const QualType* type) -> ir::TypeRef {
  return gen.convertType(type->elementType());
}

auto Codegen::ConvertType::operator()(const BoundedArrayType* type)
    -> ir::TypeRef {
  auto elementType = gen.convertType(type->elementType());
  return gen.arrayType(elementType, type->size());
}

auto Codegen::ConvertType::operator()(const UnboundedArrayType* type)
    -> ir::TypeRef {
  auto elementType = gen.convertType(type->elementType());
  return gen.arrayType(elementType, 0);
}

auto Codegen::ConvertType::operator()(const PointerType* type) -> ir::TypeRef {
  auto elementType = gen.convertType(type->elementType());
  return gen.emitter_.pointerType(elementType,
                                  address_space(type->elementType()));
}

auto Codegen::ConvertType::operator()(const LvalueReferenceType* type)
    -> ir::TypeRef {
  auto elementType = gen.convertType(type->elementType());
  return gen.emitter_.pointerType(elementType,
                                  address_space(type->elementType()));
}

auto Codegen::ConvertType::operator()(const RvalueReferenceType* type)
    -> ir::TypeRef {
  auto elementType = gen.convertType(type->elementType());
  return gen.emitter_.pointerType(elementType,
                                  address_space(type->elementType()));
}

auto Codegen::ConvertType::operator()(const FunctionType* type) -> ir::TypeRef {
  return gen.computeFunctionSignature(type, /*functionSymbol=*/nullptr);
}

auto Codegen::uniqueClassTypeName(std::string name) -> std::string {
  if (classTypeNames_.insert(name).second) return name;

  for (std::size_t counter = 1;; ++counter) {
    auto candidate = std::format("{}.{}", name, counter);
    if (classTypeNames_.insert(candidate).second) return candidate;
  }
}

auto Codegen::ConvertType::operator()(const ClassType* type) -> ir::TypeRef {
  auto classSymbol = type->symbol()->resolvedDefinition();

  if (auto it = gen.classNames_.find(classSymbol);
      it != gen.classNames_.end()) {
    return it->second;
  }

  auto name = to_string(classSymbol->name());
  if (name.empty()) {
    auto enclosingClass = symbol_cast<ClassSymbol>(classSymbol->parent());
    auto enclosingName =
        enclosingClass ? gen.className(gen.convertType(
                             enclosingClass->resolvedDefinition()->type()))
                       : std::string_view{};
    name = std::format("{}.$anon.{}", enclosingName,
                       classSymbol->location().index());
  }

  if (!classSymbol->templateArguments().empty()) {
    ExternalNameEncoder encoder{gen.translationUnit()};
    name = encoder.encode(type);
  }

  if (classSymbol->isUnion()) {
    name = std::format("union.{}", name);
  }

  auto classType = gen.declareClassType(gen.uniqueClassTypeName(name),
                                        classSymbol->isUnion());

  gen.classNames_[classSymbol] = classType;

  if (classSymbol->isTemplatePattern()) {
    return classType;
  }

  if (classSymbol->isUnion()) {
    ClassMemberTypes storage;
    SubobjectStorage largestMember;

    for (auto field : views::members(classSymbol) | views::non_static_fields) {
      if (gen.getSize(field->type()) <= largestMember.size) continue;
      auto member = gen.unionMemberStorage(classSymbol, field);
      if (member.size > largestMember.size) largestMember = member;
    }

    if (largestMember.type) {
      storage.members.push_back(largestMember.type);
      gen.completeUnionStorage(storage, classSymbol, largestMember.size);
    } else {
      storage.members.push_back(gen.emitter_.integerType(8));
    }

    gen.defineClassType(classType, storage.members, storage.packed,
                        classSymbol->alignment(), storage.padding);

    return classType;
  }

  auto storage = gen.buildClassMemberTypes(
      classSymbol, /*includeVirtualBases=*/true, classSymbol->sizeInBytes());

  gen.defineClassType(classType, storage.members, storage.packed,
                      classSymbol->alignment(), storage.padding);

  return classType;
}

void Codegen::completeUnionStorage(ClassMemberTypes& storage,
                                   ClassSymbol* symbol,
                                   std::uint64_t payloadSize) {
  auto& members = storage.members;
  if (payloadSize < symbol->sizeInBytes()) {
    storage.padding.push_back(static_cast<std::uint32_t>(members.size()));
    members.push_back(arrayType(emitter_.integerType(8),
                                symbol->sizeInBytes() - payloadSize));
  }
  const auto payloadAlignment =
      storageAlignment(members.front(), pointerSize());
  storage.packed = symbol->sizeInBytes() % payloadAlignment != 0;

  const auto alignment = static_cast<std::uint64_t>(symbol->alignment());
  const Type* alignmentType = nullptr;
  for (auto field : views::members(symbol) | views::non_static_fields) {
    if (getAlignment(field->type()) > alignment) continue;
    if (!alignmentType ||
        getAlignment(field->type()) > getAlignment(alignmentType))
      alignmentType = field->type();
  }
  if (!alignmentType || payloadAlignment >= getAlignment(alignmentType)) return;
  members.push_back(arrayType(convertType(alignmentType), 0));
}

auto Codegen::arrayType(ir::TypeRef elementType, std::uint64_t size)
    -> ir::TypeRef {
  auto type = emitter_.arrayType(elementType, size);
  arraySizes_[type] = size;
  return type;
}

auto Codegen::vectorType(ir::TypeRef elementType, std::uint64_t elementCount)
    -> ir::TypeRef {
  auto type = emitter_.vectorType(elementType, elementCount);
  vectorSizes_[type] = elementCount;
  return type;
}

auto Codegen::arraySize(ir::TypeRef type) const -> std::uint64_t {
  auto it = arraySizes_.find(type);
  return it == arraySizes_.end() ? 0 : it->second;
}

auto Codegen::declareClassType(std::string_view name, bool isUnion)
    -> ir::TypeRef {
  auto classType = emitter_.declareClassType(name);
  auto& info = classTypes_[classType];
  info.name = name;
  info.isUnion = isUnion;
  return classType;
}

void Codegen::defineClassType(ir::TypeRef classType,
                              std::span<const ir::TypeRef> members,
                              bool isPacked, std::uint64_t alignment,
                              std::span<const std::uint32_t> padding) {
  auto& info = classTypes_[classType];
  info.members.assign(members.begin(), members.end());
  info.padding.assign(padding.begin(), padding.end());
  info.isPacked = isPacked;
  info.isDefined = true;
  info.alignment = 0;
  if (alignment > naturalStorageAlignment(info, pointerSize()))
    info.alignment = alignment;
  emitter_.defineClassType(classType, members, isPacked, info.alignment,
                           padding);
}

auto Codegen::naturalStorageAlignment(const ClassTypeInfo& info,
                                      std::uint64_t pointerSize)
    -> std::uint64_t {
  if (info.isPacked) return 1;
  std::uint64_t alignment = 1;
  for (auto member : info.members)
    alignment = std::max(alignment, storageAlignment(member, pointerSize));
  return alignment;
}

auto Codegen::classMembers(ir::TypeRef classType) const
    -> std::span<const ir::TypeRef> {
  auto it = classTypes_.find(classType);
  if (it == classTypes_.end()) return {};
  return it->second.members;
}

auto Codegen::isClassTypeDefined(ir::TypeRef classType) const -> bool {
  auto it = classTypes_.find(classType);
  return it != classTypes_.end() && it->second.isDefined;
}

auto Codegen::isUnionClassType(ir::TypeRef classType) const -> bool {
  auto it = classTypes_.find(classType);
  return it != classTypes_.end() && it->second.isUnion;
}

auto Codegen::className(ir::TypeRef classType) const -> std::string_view {
  auto it = classTypes_.find(classType);
  return it == classTypes_.end() ? std::string_view{} : it->second.name;
}

auto Codegen::storageAlignment(ir::TypeRef type, std::uint64_t pointerSize)
    -> std::uint64_t {
  const auto roundUpToPowerOfTwo = [](std::uint64_t bytes) {
    std::uint64_t alignment = 1;
    while (alignment < bytes) alignment *= 2;
    return alignment;
  };

  switch (emitter_.typeKind(type)) {
    case ir::TypeKind::Integer:
    case ir::TypeKind::Floating:
      return roundUpToPowerOfTwo((emitter_.scalarWidth(type) + 7) / 8);

    case ir::TypeKind::Pointer:
      return pointerSize;

    case ir::TypeKind::Array:
      return storageAlignment(emitter_.elementType(type), pointerSize);

    case ir::TypeKind::Vector: {
      auto lanes = vectorSizes_.find(type);
      if (lanes == vectorSizes_.end()) return 1;
      auto elementBits = emitter_.scalarWidth(emitter_.elementType(type));
      auto bits = std::bit_ceil(lanes->second) * elementBits;
      return roundUpToPowerOfTwo((bits + 7) / 8);
    }

    case ir::TypeKind::Class: {
      auto it = classTypes_.find(type);
      if (it == classTypes_.end()) return 1;
      if (it->second.alignment) return it->second.alignment;
      return naturalStorageAlignment(it->second, pointerSize);
    }

    default:
      return 1;
  }
}

auto Codegen::bitFieldStorageType(std::uint64_t sizeInBytes) -> ir::TypeRef {
  const auto bits = static_cast<int>(sizeInBytes * 8);
  if (std::has_single_bit(sizeInBytes) && ConstInt::isRepresentableWidth(bits))
    return emitter_.integerType(static_cast<unsigned>(bits));
  return arrayType(emitter_.integerType(8), sizeInBytes);
}

auto Codegen::storedVirtualBases(ClassSymbol* classSymbol)
    -> std::vector<std::pair<ClassSymbol*, ClassLayout::MemberInfo>> {
  std::vector<std::pair<ClassSymbol*, ClassLayout::MemberInfo>> stored;
  auto layout = classSymbol->layout();
  if (!layout) return stored;

  std::set<std::uint32_t> occupied;
  if (layout->hasDirectVtable()) occupied.insert(layout->vtableIndex());
  for (auto base : classSymbol->baseClasses()) {
    if (base->isVirtual()) continue;
    auto baseSymbol = symbol_cast<ClassSymbol>(base->symbol());
    if (!baseSymbol) continue;
    if (auto info = layout->getBaseInfo(baseSymbol))
      occupied.insert(info->index);
  }

  for (auto virtualBase : layout->virtualBases()) {
    auto info = layout->getVirtualBaseInfo(virtualBase);
    if (!info || occupied.contains(info->index)) continue;
    if (layout->primaryBaseIsVirtual() && layout->primaryBase() == virtualBase)
      continue;
    occupied.insert(info->index);
    stored.emplace_back(virtualBase, *info);
  }
  return stored;
}

auto Codegen::buildClassMemberTypes(ClassSymbol* classSymbol,
                                    bool includeVirtualBases,
                                    std::uint64_t storageSize)
    -> ClassMemberTypes {
  ClassMemberTypes result;

  auto layout = classSymbol->layout();
  if (!layout) return result;

  auto emptyStorageType = this->arrayType(emitter_.integerType(8), 0);

  std::map<std::uint32_t, ir::TypeRef> memberMap;
  std::map<std::uint32_t, std::uint64_t> offsetByIndex;
  std::uint64_t storageEnd = 0;

  auto place = [&](std::uint32_t index, std::uint64_t offset,
                   const SubobjectStorage& storage) {
    memberMap[index] = storage.type;
    offsetByIndex[index] = offset;
    if (storage.size) storageEnd = std::max(storageEnd, offset + storage.size);
  };

  if (layout->hasDirectVtable()) {
    place(layout->vtableIndex(), 0,
          {.type = emitter_.pointerType(emitter_.integerType(8)),
           .size = control()->memoryLayout()->sizeOfPointer()});
  }

  for (auto base : classSymbol->baseClasses()) {
    if (base->isVirtual()) continue;
    auto baseSym = symbol_cast<ClassSymbol>(base->symbol());
    if (!baseSym) continue;

    auto info = layout->getBaseInfo(baseSym);
    if (!info) continue;

    place(info->index, info->offset, baseSubobjectStorage(baseSym));
  }

  if (includeVirtualBases) {
    for (const auto& [virtualBase, info] : storedVirtualBases(classSymbol))
      place(info.index, info.offset, baseSubobjectStorage(virtualBase));
  }

  for (auto field : views::members(classSymbol) | views::non_static_fields) {
    auto info = layout->getFieldInfo(field);
    if (!info) continue;
    if (memberMap.contains(info->index)) continue;

    place(info->index, info->offset, memberStorage(classSymbol, field));
  }

  auto paddingType = [&](std::uint64_t sizeInBytes) {
    auto i8Type = emitter_.integerType(8);
    return sizeInBytes == 1 ? i8Type : this->arrayType(i8Type, sizeInBytes);
  };

  for (auto const& padding : layout->padding()) {
    if (padding.offset >= storageSize) continue;
    const auto sizeInBytes =
        std::min(padding.sizeInBytes, storageSize - padding.offset);
    memberMap[padding.index] = paddingType(sizeInBytes);
    storageEnd = std::max(storageEnd, padding.offset + sizeInBytes);
    result.padding.push_back(padding.index);
  }

  if (storageEnd < storageSize) {
    const auto index = memberMap.empty() ? 0 : memberMap.rbegin()->first + 1;
    memberMap[index] = paddingType(storageSize - storageEnd);
    result.padding.push_back(index);
  }

  std::ranges::sort(result.padding);

  if (!memberMap.empty()) {
    result.members.assign(memberMap.rbegin()->first + 1, emptyStorageType);
    for (auto const& [index, type] : memberMap) result.members[index] = type;
  }

  const auto pointerSize = control()->memoryLayout()->sizeOfPointer();

  std::uint64_t recordAlignment = 1;
  for (auto const& [index, type] : memberMap) {
    const auto alignment = this->storageAlignment(type, pointerSize);
    recordAlignment = std::max(recordAlignment, alignment);
    auto offset = offsetByIndex.find(index);
    if (offset == offsetByIndex.end()) continue;
    if (offset->second % alignment != 0) result.packed = true;
  }

  if (storageSize % recordAlignment != 0) result.packed = true;

  return result;
}

auto Codegen::baseSubobjectStorage(ClassSymbol* baseSymbol)
    -> SubobjectStorage {
  auto layout = baseSymbol->resolvedDefinition()->layout();
  if (layout && layout->isAbiEmpty())
    return {.type = this->arrayType(emitter_.integerType(8), 0)};
  return {.type = convertBaseSubobjectType(baseSymbol),
          .size = traits.non_virtual_size(baseSymbol->type())};
}

auto Codegen::memberStorage(ClassSymbol* classSymbol, FieldSymbol* field)
    -> SubobjectStorage {
  auto layout = classSymbol->layout();
  auto info = layout ? layout->getFieldInfo(field) : std::nullopt;
  if (!info || !info->bitWidth || !info->allocUnitSizeBytes)
    return fieldStorage(field);
  return {.type = bitFieldStorageType(info->allocUnitSizeBytes),
          .size = info->allocUnitSizeBytes};
}

auto Codegen::unionMemberStorage(ClassSymbol* unionSymbol, FieldSymbol* field)
    -> SubobjectStorage {
  const auto size = getSize(field->type());
  if (size > unionSymbol->sizeInBytes())
    return memberStorage(unionSymbol, field);
  return {.type = convertType(field->type()), .size = size};
}

auto Codegen::fieldStorage(FieldSymbol* field) -> SubobjectStorage {
  auto fieldClass = field->isNoUniqueAddress()
                        ? unqualified_cast<ClassType>(field->type())
                        : nullptr;
  auto fieldSymbol = fieldClass && fieldClass->symbol()
                         ? fieldClass->symbol()->resolvedDefinition()
                         : nullptr;
  auto fieldLayout = fieldSymbol ? fieldSymbol->layout() : nullptr;
  if (!fieldLayout)
    return {
        .type = convertType(field->type()),
        .size = control()->memoryLayout()->sizeOf(field->type()).value_or(0)};
  if (fieldLayout->isAbiEmpty())
    return {.type = this->arrayType(emitter_.integerType(8), 0)};
  return {.type = convertPotentiallyOverlappingMemberType(fieldSymbol),
          .size = potentiallyOverlappingMemberSize(fieldSymbol->type())};
}

auto Codegen::convertBaseSubobjectType(ClassSymbol* classSymbol)
    -> ir::TypeRef {
  classSymbol = classSymbol->resolvedDefinition();

  auto layout = classSymbol->layout();

  if (!layout) return convertType(classSymbol->type());

  const auto storageSize = traits.non_virtual_size(classSymbol->type());

  if (layout->virtualBases().empty() && storageSize >= layout->size()) {
    return convertType(classSymbol->type());
  }

  if (auto it = baseSubobjectTypeNames_.find(classSymbol);
      it != baseSubobjectTypeNames_.end()) {
    return it->second;
  }

  auto name = std::format("{}.base", to_string(classSymbol->name()));

  auto classType =
      declareClassType(uniqueClassTypeName(name), classSymbol->isUnion());

  baseSubobjectTypeNames_[classSymbol] = classType;

  auto storage =
      classSymbol->isUnion()
          ? unionBaseSubobjectMemberTypes(classSymbol)
          : buildClassMemberTypes(classSymbol,
                                  /*includeVirtualBases=*/false, storageSize);

  this->defineClassType(classType, storage.members, storage.packed, 1,
                        storage.padding);

  return classType;
}

auto Codegen::convertPotentiallyOverlappingMemberType(ClassSymbol* classSymbol)
    -> ir::TypeRef {
  classSymbol = classSymbol->resolvedDefinition();

  auto layout = classSymbol->layout();
  if (!layout || layout->virtualBases().empty())
    return convertBaseSubobjectType(classSymbol);

  const auto storageSize =
      potentiallyOverlappingMemberSize(classSymbol->type());
  if (storageSize >= layout->size()) return convertType(classSymbol->type());

  if (auto it = potentiallyOverlappingMemberTypeNames_.find(classSymbol);
      it != potentiallyOverlappingMemberTypeNames_.end()) {
    return it->second;
  }

  auto name = std::format("{}.member", to_string(classSymbol->name()));

  auto classType = declareClassType(uniqueClassTypeName(name), false);

  potentiallyOverlappingMemberTypeNames_[classSymbol] = classType;

  auto storage = buildClassMemberTypes(
      classSymbol, /*includeVirtualBases=*/true, storageSize);

  this->defineClassType(classType, storage.members, storage.packed, 1,
                        storage.padding);

  return classType;
}

auto Codegen::potentiallyOverlappingMemberSize(const Type* type)
    -> std::uint64_t {
  return std::max(traits.non_virtual_size(type), traits.data_size(type));
}

auto Codegen::unionBaseSubobjectMemberTypes(ClassSymbol* unionSymbol)
    -> ClassMemberTypes {
  auto storageSize = traits.non_virtual_size(unionSymbol->type());
  return ClassMemberTypes{
      .members = {arrayType(emitter_.integerType(8), storageSize)},
      .packed = true};
}

auto Codegen::isBaseSubobjectType(ClassSymbol* classSymbol,
                                  ir::TypeRef type) const -> bool {
  auto it = baseSubobjectTypeNames_.find(classSymbol->resolvedDefinition());
  return it != baseSubobjectTypeNames_.end() && it->second == type;
}

auto Codegen::ConvertType::operator()(const EnumType* type) -> ir::TypeRef {
  if (type->underlyingType()) return gen.convertType(type->underlyingType());
  return gen.emitter_.integerType(32);
}

auto Codegen::ConvertType::operator()(const ScopedEnumType* type)
    -> ir::TypeRef {
  if (type->underlyingType()) return gen.convertType(type->underlyingType());
  return gen.emitter_.integerType(32);
}

auto Codegen::ConvertType::getMemberPointerIntType() -> ir::TypeRef {
  return gen.pointerSizedIntType();
}

auto Codegen::ConvertType::operator()(const MemberObjectPointerType* type)
    -> ir::TypeRef {
  return getMemberPointerIntType();
}

auto Codegen::ConvertType::operator()(const MemberFunctionPointerType* type)
    -> ir::TypeRef {
  auto classType = gen.declareClassType("$memberfnptr", /*isUnion=*/false);

  if (!gen.isClassTypeDefined(classType)) {
    auto intType = getMemberPointerIntType();
    const ir::TypeRef members[] = {intType, intType};
    gen.defineClassType(classType, members, /*isPacked=*/false, 1);
  }

  return classType;
}

auto Codegen::ConvertType::operator()(const BlockPointerType* type)
    -> ir::TypeRef {
  auto literalType =
      gen.declareClassType("__block_literal_generic", /*isUnion=*/false);

  if (!gen.isClassTypeDefined(literalType)) {
    auto voidPointer = gen.emitter_.pointerType(gen.emitter_.voidType());
    auto flagsType = gen.emitter_.integerType(32);
    const ir::TypeRef members[] = {voidPointer, flagsType, flagsType,
                                   voidPointer, voidPointer};
    gen.defineClassType(literalType, members, /*isPacked=*/false,
                        *memoryLayout()->alignmentOf(type));
  }

  return gen.emitter_.pointerType(literalType);
}

auto Codegen::ConvertType::operator()(const NamespaceType* type)
    -> ir::TypeRef {
  return getExprType();
}

auto Codegen::ConvertType::operator()(const TypeParameterType* type)
    -> ir::TypeRef {
  return getExprType();
}

auto Codegen::ConvertType::operator()(const TemplateTypeParameterType* type)
    -> ir::TypeRef {
  return getExprType();
}

auto Codegen::ConvertType::operator()(
    const TemplateTypeParameterSpecializationType* type) -> ir::TypeRef {
  return getExprType();
}

auto Codegen::ConvertType::operator()(const PackExpansionType* type)
    -> ir::TypeRef {
  return getExprType();
}

auto Codegen::ConvertType::operator()(const DecltypeType* type) -> ir::TypeRef {
  return getExprType();
}

auto Codegen::ConvertType::operator()(const UnresolvedNameType* type)
    -> ir::TypeRef {
  return getExprType();
}

auto Codegen::ConvertType::operator()(const UnresolvedBoundedArrayType* type)
    -> ir::TypeRef {
  return gen.convertType(type->elementType());
}

auto Codegen::ConvertType::operator()(const UnresolvedPackIndexType* type)
    -> ir::TypeRef {
  return getExprType();
}

auto Codegen::ConvertType::operator()(const UnresolvedUnderlyingType* type)
    -> ir::TypeRef {
  return getExprType();
}

auto Codegen::ConvertType::operator()(const UnresolvedBuiltinType* type)
    -> ir::TypeRef {
  return getExprType();
}

auto Codegen::ConvertType::operator()(const OverloadSetType* type)
    -> ir::TypeRef {
  return getExprType();
}

auto Codegen::ConvertType::operator()(const BuiltinVaListType* type)
    -> ir::TypeRef {
  return gen.emitter_.pointerType(gen.emitter_.voidType());
}

auto Codegen::ConvertType::operator()(const BuiltinMetaInfoType* type)
    -> ir::TypeRef {
  return gen.pointerSizedIntType();
}

auto Codegen::ConvertType::operator()(const BitIntType* type) -> ir::TypeRef {
  return gen.emitter_.integerType(type->numBits());
}

auto Codegen::ConvertType::operator()(const UnsignedBitIntType* type)
    -> ir::TypeRef {
  return gen.emitter_.integerType(type->numBits());
}

auto Codegen::ConvertType::operator()(const UnresolvedBitIntType* type)
    -> ir::TypeRef {
  return getExprType();
}

auto Codegen::ConvertType::operator()(const VectorType* type) -> ir::TypeRef {
  return gen.vectorType(gen.convertType(type->elementType()),
                        type->elementCount());
}

auto Codegen::ConvertType::operator()(const UnresolvedVectorType* type)
    -> ir::TypeRef {
  return getExprType();
}

auto Codegen::ConvertType::operator()(const SveType* type) -> ir::TypeRef {
  return getExprType();
}

auto Codegen::ConvertType::operator()(const ComplexType* type) -> ir::TypeRef {
  auto classType = gen.declareClassType(
      std::format("$complex.{}", to_string(type->elementType())),
      /*isUnion=*/false);

  if (!gen.isClassTypeDefined(classType)) {
    auto elementType = gen.convertType(type->elementType());
    const ir::TypeRef members[] = {elementType, elementType};
    gen.defineClassType(classType, members, /*isPacked=*/false, 1);
  }

  return classType;
}

auto Codegen::ConvertType::operator()(const AtomicType* type) -> ir::TypeRef {
  return gen.convertType(type->elementType());
}
}  // namespace cxx
