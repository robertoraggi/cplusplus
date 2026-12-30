// Generated file by: gen_reflection.ts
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

/**
 * The AST, the symbols, the types and the other classes of the semantic model.
 *
 * @module cxx-frontend/model
 */

import { cxx } from "./cxx.js";
import { type SourceLocation } from "./SourceLocation.js";
import { Token } from "./Token.js";

/** @category Core */
export interface ModelOwner {
  getUnitHandle(): number;
  readonly disposed: boolean;
}

function disposedError(): Error {
  return new Error("Parser has been disposed");
}

/** @category Core */
export abstract class ModelObject {
  readonly #handle: number;

  constructor(
    handle: number,
    readonly modelOwner: ModelOwner,
  ) {
    this.#handle = handle;
  }

  get handle(): number {
    if (this.modelOwner.disposed) throw disposedError();
    return this.#handle;
  }
}

function objOf<T>(
  handle: number,
  owner: ModelOwner,
  ctor: new (handle: number, owner: ModelOwner) => T,
): T | undefined {
  if (!handle) return undefined;
  return new ctor(handle, owner);
}

function objAt<T>(
  handle: number,
  owner: ModelOwner,
  ctor: new (handle: number, owner: ModelOwner) => T,
): T {
  return new ctor(handle, owner);
}

function* listOf(
  owner: ModelOwner,
  head: number,
  of: (handle: number) => any,
): Iterable<any> {
  let it = head;
  while (it) {
    if (owner.disposed) throw disposedError();
    yield of(cxx.getListValue(it));
    it = cxx.getListNext(it);
  }
}

function optionalOf<T>(value: any, of: (item: any) => T): T | undefined {
  if (value === undefined) return undefined;
  return of(value);
}
function astOf(handle: number, owner: ModelOwner): any {
  if (!handle) return undefined;
  const kind = astKindNames[cxx.getASTKind(handle)]!;
  return new astConstructors[kind](handle, owner, kind);
}
function symbolOf(handle: number, owner: ModelOwner): any {
  if (!handle) return undefined;
  const kind = symbolKindNames[cxx.getSymbolKind(handle)]!;
  return new symbolConstructors[kind](handle, owner, kind);
}
function typeOf(handle: number, owner: ModelOwner): any {
  if (!handle) return undefined;
  const kind = typeKindNames[cxx.getTypeKind(handle)]!;
  return new typeConstructors[kind](handle, owner, kind);
}
function nameOf(handle: number, owner: ModelOwner): any {
  if (!handle) return undefined;
  const kind = nameKindNames[cxx.getNameKind(handle)]!;
  return new nameConstructors[kind](handle, owner, kind);
}
function* miscValItems(
  owner: ModelOwner,
  handle: number,
  slot: number,
  of: (item: any) => any,
): Iterable<any> {
  const unit = owner.getUnitHandle();
  const size = cxx.readMiscSize(handle, unit, slot);
  for (let i = 0; i < size; ++i) {
    if (owner.disposed) throw disposedError();
    yield of(cxx.readMiscItemVal(handle, unit, slot, i));
  }
}
function* miscItems(
  owner: ModelOwner,
  handle: number,
  slot: number,
  of: (item: any) => any,
): Iterable<any> {
  const unit = owner.getUnitHandle();
  const size = cxx.readMiscSize(handle, unit, slot);
  for (let i = 0; i < size; ++i) {
    if (owner.disposed) throw disposedError();
    yield of(cxx.readMiscItem(handle, unit, slot, i));
  }
}
function* literalItems(
  owner: ModelOwner,
  handle: number,
  slot: number,
  of: (item: any) => any,
): Iterable<any> {
  const unit = owner.getUnitHandle();
  const size = cxx.readLiteralSize(handle, unit, slot);
  for (let i = 0; i < size; ++i) {
    if (owner.disposed) throw disposedError();
    yield of(cxx.readLiteralItem(handle, unit, slot, i));
  }
}
function* nameValItems(
  owner: ModelOwner,
  handle: number,
  slot: number,
  of: (item: any) => any,
): Iterable<any> {
  const unit = owner.getUnitHandle();
  const size = cxx.readNameSize(handle, unit, slot);
  for (let i = 0; i < size; ++i) {
    if (owner.disposed) throw disposedError();
    yield of(cxx.readNameItemVal(handle, unit, slot, i));
  }
}
function* symbolItems(
  owner: ModelOwner,
  handle: number,
  slot: number,
  of: (item: any) => any,
): Iterable<any> {
  const unit = owner.getUnitHandle();
  const size = cxx.readSymbolSize(handle, unit, slot);
  for (let i = 0; i < size; ++i) {
    if (owner.disposed) throw disposedError();
    yield of(cxx.readSymbolItem(handle, unit, slot, i));
  }
}
function* symbolValItems(
  owner: ModelOwner,
  handle: number,
  slot: number,
  of: (item: any) => any,
): Iterable<any> {
  const unit = owner.getUnitHandle();
  const size = cxx.readSymbolSize(handle, unit, slot);
  for (let i = 0; i < size; ++i) {
    if (owner.disposed) throw disposedError();
    yield of(cxx.readSymbolItemVal(handle, unit, slot, i));
  }
}
function* symbolStringItems(
  owner: ModelOwner,
  handle: number,
  slot: number,
  of: (item: any) => any,
): Iterable<any> {
  const unit = owner.getUnitHandle();
  const size = cxx.readSymbolSize(handle, unit, slot);
  for (let i = 0; i < size; ++i) {
    if (owner.disposed) throw disposedError();
    yield of(cxx.readSymbolItemString(handle, unit, slot, i));
  }
}
function* typeItems(
  owner: ModelOwner,
  handle: number,
  slot: number,
  of: (item: any) => any,
): Iterable<any> {
  const unit = owner.getUnitHandle();
  const size = cxx.readTypeSize(handle, unit, slot);
  for (let i = 0; i < size; ++i) {
    if (owner.disposed) throw disposedError();
    yield of(cxx.readTypeItem(handle, unit, slot, i));
  }
}
function* typeValItems(
  owner: ModelOwner,
  handle: number,
  slot: number,
  of: (item: any) => any,
): Iterable<any> {
  const unit = owner.getUnitHandle();
  const size = cxx.readTypeSize(handle, unit, slot);
  for (let i = 0; i < size; ++i) {
    if (owner.disposed) throw disposedError();
    yield of(cxx.readTypeItemVal(handle, unit, slot, i));
  }
}
import { type TokenKind, tokenKindNames } from "./TokenKind.js";
/** @category Data Structures */
export interface ConstFloat16 {
  readonly bits: number;
}
/** @category Data Structures */
export type ConstValue =
  | bigint
  | StringLiteral
  | number
  | Meta
  | InitializerList
  | ConstObject
  | ConstAddress
  | ConstLabelAddress
  | ConstComplex
  | ConstFloat16
  | undefined;
/** @category Data Structures */
export interface ConstObject_Member {
  readonly symbol: Symbol | undefined;
  readonly value: ConstValue;
}
/** @category Data Structures */
export interface Meta_ConstExpr {
  readonly type: Type | undefined;
  readonly value: ConstValue;
}
/** @category Data Structures */
export interface Meta_Parameter {
  readonly function: FunctionSymbol | undefined;
  readonly index: number;
}
/** @category Data Structures */
export interface Attribute {
  readonly attributeNamespace: Identifier | undefined;
  readonly name: Identifier | undefined;
  readonly arguments: ReadonlyArray<Identifier | undefined>;
  readonly kind: AttributeKind | undefined;
}
/** @category Data Structures */
export interface ObjectInitializationInfo {
  readonly expression: ExpressionAST | undefined;
}
/** @category Data Structures */
export interface StructuredBindingInfo {
  readonly hiddenVariable: InitDeclaratorAST | undefined;
  readonly bindingDeclaratorList: Iterable<InitDeclaratorAST | undefined>;
}
/** @category Data Structures */
export interface ForRangeStatementInfo {
  readonly statement: CompoundStatementAST | undefined;
}
/** @category Data Structures */
export interface SpliceExpressionInfo {
  readonly expression: ExpressionAST | undefined;
}
/** @category Data Structures */
export interface InitializerInfo {
  readonly arguments: Iterable<ExpressionAST | undefined> | undefined;
  readonly isParenthesizedAggregate: boolean;
}
/** @category Data Structures */
export interface IntegerLiteral_Components {
  readonly value: bigint;
  readonly integerPart: string;
  readonly userSuffix: string;
  readonly radix: IntegerLiteral_Radix;
  readonly isUnsigned: boolean;
  readonly isLongLong: boolean;
  readonly isLong: boolean;
  readonly hasSizeSuffix: boolean;
  readonly isWB: boolean;
  readonly hasComplexSuffix: boolean;
  readonly bitIntWidth: number;
}
/** @category Data Structures */
export interface FloatLiteral_Components {
  readonly value: number;
  readonly longDoubleValue: number;
  readonly literalPart: string;
  readonly userSuffix: string;
  readonly suffix: FloatLiteral_Components_FloatingPointSuffix;
  readonly isDouble: boolean;
  readonly isFloat: boolean;
  readonly isLongDouble: boolean;
  readonly hasComplexSuffix: boolean;
}
/** @category Data Structures */
export interface StringLiteral_Components {
  readonly value: string;
  readonly userSuffix: string;
  readonly encoding: StringLiteralEncoding;
  readonly isRaw: boolean;
}
/** @category Data Structures */
export interface CharLiteral_Components {
  readonly value: number;
  readonly characterCount: number;
  readonly isEncodable: boolean;
  readonly prefix: string;
  readonly userSuffix: string;
}
/** @category Data Structures */
export type TemplateArgument =
  Type | Symbol | ConstValue | ExpressionAST | undefined;
/** @category Data Structures */
export interface InstantiationError {
  readonly location: Token | undefined;
  readonly message: string;
  readonly severity: Severity;
}
/** @category Data Structures */
export interface TemplateSpecialization {
  readonly arguments: ReadonlyArray<TemplateArgument>;
  readonly symbol: Symbol | undefined;
  readonly instantiationErrors: ReadonlyArray<InstantiationError>;
  readonly pendingArgumentList: Iterable<TemplateArgumentAST | undefined>;
  readonly pendingInstantiationLoc: Token | undefined;
  readonly isPendingInstantiation: boolean;
}
/** @category Data Structures */
export interface Friend {
  readonly symbol: Symbol | undefined;
  readonly templateArguments: ReadonlyArray<TemplateArgument>;
  readonly memberName: Name | undefined;
  readonly kind: FriendKind;
}
/** @category Data Structures */
export interface ClassSymbol_BaseClassRepetition {
  readonly nonDiamondRepeat: boolean;
  readonly diamondShaped: boolean;
}
/** @category Data Structures */
export interface VTableLayout_Offset {
  readonly subject: Symbol | undefined;
  readonly value: bigint;
}
/** @category Data Structures */
export interface VTableLayout_CallOffset {
  readonly nonVirtual: bigint;
  readonly virtualOffset: bigint;
}
/** @category Data Structures */
export interface VTableLayout_Slot {
  readonly function: FunctionSymbol | undefined;
  readonly kind: VTableLayout_SlotKind;
  readonly introducingFunction: FunctionSymbol | undefined;
  readonly thisAdjustment: VTableLayout_CallOffset;
  readonly returnAdjustment: VTableLayout_CallOffset;
}
/** @category Data Structures */
export interface VTableLayout_Table {
  readonly base: ClassSymbol | undefined;
  readonly offset: bigint;
  readonly enclosingVirtualBase: ClassSymbol | undefined;
  readonly offsetToTop: bigint;
  readonly offsets: ReadonlyArray<VTableLayout_Offset>;
  readonly slots: ReadonlyArray<VTableLayout_Slot>;
}
/** @category Data Structures */
export interface VTableLayout_Group {
  readonly base: ClassSymbol | undefined;
  readonly offset: bigint;
  readonly tables: ReadonlyArray<VTableLayout_Table>;
}
/** @category Data Structures */
export interface VTableLayout_VTTEntry {
  readonly group: number;
  readonly table: number;
}
/** @category Data Structures */
export interface VTableLayout_SubVTT {
  readonly base: ClassSymbol | undefined;
  readonly index: number;
}
/** @category Data Structures */
export interface VTableLayout_EntryPoint {
  readonly function: FunctionSymbol | undefined;
  readonly kind: VTableLayout_SlotKind;
  readonly thisAdjustment: VTableLayout_CallOffset;
  readonly returnAdjustment: VTableLayout_CallOffset;
}
/** @category Data Structures */
export interface VTableLayout {
  readonly main: VTableLayout_Group;
  readonly constructionGroups: ReadonlyArray<VTableLayout_Group>;
  readonly vtt: ReadonlyArray<VTableLayout_VTTEntry>;
  readonly tableVTTIndices: ReadonlyArray<number>;
  readonly baseSubVTTs: ReadonlyArray<VTableLayout_SubVTT>;
  readonly virtualBaseSubVTTs: ReadonlyArray<VTableLayout_SubVTT>;
  readonly adjustingEntryPoints: ReadonlyArray<VTableLayout_EntryPoint>;
  readonly keyFunction: FunctionSymbol | undefined;
}
/** @category Data Structures */
export interface KernelWorkgroupSize {
  readonly x: number;
  readonly y: number;
  readonly z: number;
}
/** @category Data Structures */
export interface PendingInstantiation {
  readonly pattern: AST | undefined;
  readonly instance: AST | undefined;
  readonly templateArguments: ReadonlyArray<TemplateArgument>;
  readonly parentScope: ScopeSymbol | undefined;
  readonly depth: number;
  readonly state: PendingInstantiationState;
}
/** @category Data Structures */
export interface KernelBufferBinding {
  readonly binding: number;
}
/** @category Data Structures */
export interface KernelInvocationId {
  readonly kind: KernelInvocationIdKind;
}
/** @category Data Structures */
export type KernelParameterBinding = KernelBufferBinding | KernelInvocationId;
/** @category Data Structures */
export type ExceptionSpecification = boolean | ExpressionAST | undefined;
/** @category Data Structures */
export type SourceLocationRange = readonly [
  Token | undefined,
  Token | undefined,
];
function decodeConstValue(value: any, owner: ModelOwner): ConstValue {
  switch (value.index) {
    case 0:
      return BigInt(value.value);
    case 1:
      return objOf(value.value, owner, StringLiteral);
    case 5:
      return objOf(value.value, owner, Meta);
    case 6:
      return objOf(value.value, owner, InitializerList);
    case 7:
      return objOf(value.value, owner, ConstObject);
    case 8:
      return objOf(value.value, owner, ConstAddress);
    case 9:
      return objOf(value.value, owner, ConstLabelAddress);
    case 10:
      return objOf(value.value, owner, ConstComplex);
    case 12:
      return undefined;
    case 13:
      return undefined;
    default:
      return value.value;
  }
}
function decodeTuple(
  value: any,
  owner: ModelOwner,
): readonly [ConstValue, Type | undefined] {
  return [decodeConstValue(value[0], owner), typeOf(value[1], owner)] as const;
}
function decodeConstObject_Member(
  value: any,
  owner: ModelOwner,
): ConstObject_Member {
  return {
    symbol: symbolOf(value.symbol, owner),
    value: decodeConstValue(value.value, owner),
  };
}
function decodeMeta_ConstExpr(value: any, owner: ModelOwner): Meta_ConstExpr {
  return {
    type: typeOf(value.type, owner),
    value: decodeConstValue(value.value, owner),
  };
}
function decodeMeta_Parameter(value: any, owner: ModelOwner): Meta_Parameter {
  return {
    function: symbolOf(value.function, owner),
    index: value.index,
  };
}
function decodeVariant(
  value: any,
  owner: ModelOwner,
):
  | Type
  | Symbol
  | Meta_ConstExpr
  | Meta_Parameter
  | ConstAddress
  | DataMemberDescription
  | undefined {
  switch (value.index) {
    case 0:
      return typeOf(value.value, owner);
    case 1:
      return symbolOf(value.value, owner);
    case 2:
      return decodeMeta_ConstExpr(value.value, owner);
    case 3:
      return decodeMeta_Parameter(value.value, owner);
    case 4:
      return objOf(value.value, owner, ConstAddress);
    case 5:
      return objOf(value.value, owner, DataMemberDescription);
    default:
      return value.value;
  }
}
function decodeVariant2(
  value: any,
  owner: ModelOwner,
): Symbol | number | undefined {
  switch (value.index) {
    case 0:
      return symbolOf(value.value, owner);
    default:
      return value.value;
  }
}
function decodeAttribute(value: any, owner: ModelOwner): Attribute {
  return {
    attributeNamespace: nameOf(value.attributeNamespace, owner),
    name: nameOf(value.name, owner),
    arguments: (value.arguments as any[]).map((element: any) =>
      nameOf(element, owner),
    ),
    kind: optionalOf(value.kind, (item: any) => attributeKindNames[item]!),
  };
}
function decodeObjectInitializationInfo(
  value: any,
  owner: ModelOwner,
): ObjectInitializationInfo {
  return {
    expression: astOf(value.expression, owner),
  };
}
function decodeStructuredBindingInfo(
  value: any,
  owner: ModelOwner,
): StructuredBindingInfo {
  return {
    hiddenVariable: astOf(value.hiddenVariable, owner),
    bindingDeclaratorList: listOf(
      owner,
      value.bindingDeclaratorList,
      (item: any) => astOf(item, owner),
    ),
  };
}
function decodeForRangeStatementInfo(
  value: any,
  owner: ModelOwner,
): ForRangeStatementInfo {
  return {
    statement: astOf(value.statement, owner),
  };
}
function decodeSpliceExpressionInfo(
  value: any,
  owner: ModelOwner,
): SpliceExpressionInfo {
  return {
    expression: astOf(value.expression, owner),
  };
}
function decodeInitializerInfo(value: any, owner: ModelOwner): InitializerInfo {
  return {
    arguments: optionalOf(value.arguments, (item: any) =>
      listOf(owner, item, (item: any) => astOf(item, owner)),
    ),
    isParenthesizedAggregate: value.isParenthesizedAggregate !== 0,
  };
}
function decodeIntegerLiteral_Components(
  value: any,
  owner: ModelOwner,
): IntegerLiteral_Components {
  return {
    value: value.value,
    integerPart: value.integerPart,
    userSuffix: value.userSuffix,
    radix: integerLiteral_RadixNames[value.radix]!,
    isUnsigned: value.isUnsigned !== 0,
    isLongLong: value.isLongLong !== 0,
    isLong: value.isLong !== 0,
    hasSizeSuffix: value.hasSizeSuffix !== 0,
    isWB: value.isWB !== 0,
    hasComplexSuffix: value.hasComplexSuffix !== 0,
    bitIntWidth: value.bitIntWidth,
  };
}
function decodeFloatLiteral_Components(
  value: any,
  owner: ModelOwner,
): FloatLiteral_Components {
  return {
    value: value.value,
    longDoubleValue: value.longDoubleValue,
    literalPart: value.literalPart,
    userSuffix: value.userSuffix,
    suffix: floatLiteral_Components_FloatingPointSuffixNames[value.suffix]!,
    isDouble: value.isDouble !== 0,
    isFloat: value.isFloat !== 0,
    isLongDouble: value.isLongDouble !== 0,
    hasComplexSuffix: value.hasComplexSuffix !== 0,
  };
}
function decodeStringLiteral_Components(
  value: any,
  owner: ModelOwner,
): StringLiteral_Components {
  return {
    value: value.value,
    userSuffix: value.userSuffix,
    encoding: stringLiteralEncodingNames[value.encoding]!,
    isRaw: value.isRaw !== 0,
  };
}
function decodeCharLiteral_Components(
  value: any,
  owner: ModelOwner,
): CharLiteral_Components {
  return {
    value: value.value,
    characterCount: value.characterCount,
    isEncodable: value.isEncodable !== 0,
    prefix: value.prefix,
    userSuffix: value.userSuffix,
  };
}
function decodeTemplateArgument(
  value: any,
  owner: ModelOwner,
): TemplateArgument {
  switch (value.index) {
    case 0:
      return typeOf(value.value, owner);
    case 1:
      return symbolOf(value.value, owner);
    case 2:
      return decodeConstValue(value.value, owner);
    case 3:
      return astOf(value.value, owner);
    default:
      return value.value;
  }
}
function decodeInstantiationError(
  value: any,
  owner: ModelOwner,
): InstantiationError {
  return {
    location: Token.from(value.location, owner),
    message: value.message,
    severity: severityNames[value.severity]!,
  };
}
function decodeTemplateSpecialization(
  value: any,
  owner: ModelOwner,
): TemplateSpecialization {
  return {
    arguments: (value.arguments as any[]).map((element: any) =>
      decodeTemplateArgument(element, owner),
    ),
    symbol: symbolOf(value.symbol, owner),
    instantiationErrors: (value.instantiationErrors as any[]).map(
      (element: any) => decodeInstantiationError(element, owner),
    ),
    pendingArgumentList: listOf(owner, value.pendingArgumentList, (item: any) =>
      astOf(item, owner),
    ),
    pendingInstantiationLoc: Token.from(value.pendingInstantiationLoc, owner),
    isPendingInstantiation: value.isPendingInstantiation !== 0,
  };
}
function decodeFriend(value: any, owner: ModelOwner): Friend {
  return {
    symbol: symbolOf(value.symbol, owner),
    templateArguments: (value.templateArguments as any[]).map((element: any) =>
      decodeTemplateArgument(element, owner),
    ),
    memberName: nameOf(value.memberName, owner),
    kind: friendKindNames[value.kind]!,
  };
}
function decodeClassSymbol_BaseClassRepetition(
  value: any,
  owner: ModelOwner,
): ClassSymbol_BaseClassRepetition {
  return {
    nonDiamondRepeat: value.nonDiamondRepeat !== 0,
    diamondShaped: value.diamondShaped !== 0,
  };
}
function decodeVTableLayout_Offset(
  value: any,
  owner: ModelOwner,
): VTableLayout_Offset {
  return {
    subject: symbolOf(value.subject, owner),
    value: value.value,
  };
}
function decodeVTableLayout_Slot(
  value: any,
  owner: ModelOwner,
): VTableLayout_Slot {
  return {
    function: symbolOf(value.function, owner),
    kind: vTableLayout_SlotKindNames[value.kind]!,
    introducingFunction: symbolOf(value.introducingFunction, owner),
    thisAdjustment: value.thisAdjustment,
    returnAdjustment: value.returnAdjustment,
  };
}
function decodeVTableLayout_Table(
  value: any,
  owner: ModelOwner,
): VTableLayout_Table {
  return {
    base: symbolOf(value.base, owner),
    offset: value.offset,
    enclosingVirtualBase: symbolOf(value.enclosingVirtualBase, owner),
    offsetToTop: value.offsetToTop,
    offsets: (value.offsets as any[]).map((element: any) =>
      decodeVTableLayout_Offset(element, owner),
    ),
    slots: (value.slots as any[]).map((element: any) =>
      decodeVTableLayout_Slot(element, owner),
    ),
  };
}
function decodeVTableLayout_Group(
  value: any,
  owner: ModelOwner,
): VTableLayout_Group {
  return {
    base: symbolOf(value.base, owner),
    offset: value.offset,
    tables: (value.tables as any[]).map((element: any) =>
      decodeVTableLayout_Table(element, owner),
    ),
  };
}
function decodeVTableLayout_SubVTT(
  value: any,
  owner: ModelOwner,
): VTableLayout_SubVTT {
  return {
    base: symbolOf(value.base, owner),
    index: value.index,
  };
}
function decodeVTableLayout_EntryPoint(
  value: any,
  owner: ModelOwner,
): VTableLayout_EntryPoint {
  return {
    function: symbolOf(value.function, owner),
    kind: vTableLayout_SlotKindNames[value.kind]!,
    thisAdjustment: value.thisAdjustment,
    returnAdjustment: value.returnAdjustment,
  };
}
function decodeVTableLayout(value: any, owner: ModelOwner): VTableLayout {
  return {
    main: decodeVTableLayout_Group(value.main, owner),
    constructionGroups: (value.constructionGroups as any[]).map(
      (element: any) => decodeVTableLayout_Group(element, owner),
    ),
    vtt: value.vtt,
    tableVTTIndices: value.tableVTTIndices,
    baseSubVTTs: (value.baseSubVTTs as any[]).map((element: any) =>
      decodeVTableLayout_SubVTT(element, owner),
    ),
    virtualBaseSubVTTs: (value.virtualBaseSubVTTs as any[]).map(
      (element: any) => decodeVTableLayout_SubVTT(element, owner),
    ),
    adjustingEntryPoints: (value.adjustingEntryPoints as any[]).map(
      (element: any) => decodeVTableLayout_EntryPoint(element, owner),
    ),
    keyFunction: symbolOf(value.keyFunction, owner),
  };
}
function decodePendingInstantiation(
  value: any,
  owner: ModelOwner,
): PendingInstantiation {
  return {
    pattern: astOf(value.pattern, owner),
    instance: astOf(value.instance, owner),
    templateArguments: (value.templateArguments as any[]).map((element: any) =>
      decodeTemplateArgument(element, owner),
    ),
    parentScope: symbolOf(value.parentScope, owner),
    depth: value.depth,
    state: pendingInstantiationStateNames[value.state]!,
  };
}
function decodeKernelInvocationId(
  value: any,
  owner: ModelOwner,
): KernelInvocationId {
  return {
    kind: kernelInvocationIdKindNames[value.kind]!,
  };
}
function decodeKernelParameterBinding(
  value: any,
  owner: ModelOwner,
): KernelParameterBinding {
  switch (value.index) {
    case 1:
      return decodeKernelInvocationId(value.value, owner);
    default:
      return value.value;
  }
}
function decodeExceptionSpecification(
  value: any,
  owner: ModelOwner,
): ExceptionSpecification {
  switch (value.index) {
    case 0:
      return value.value !== 0;
    case 1:
      return astOf(value.value, owner);
    default:
      return value.value;
  }
}
function decodeSourceLocationRange(
  value: any,
  owner: ModelOwner,
): SourceLocationRange {
  return [Token.from(value[0], owner), Token.from(value[1], owner)] as const;
}
const DefaultInitializerContextSlotBase = 0;
const InitializerListSlotBase = DefaultInitializerContextSlotBase + 3;
const ConstComplexSlotBase = InitializerListSlotBase + 4;
const ConstObjectSlotBase = ConstComplexSlotBase + 2;
const ConstStorageSlotBase = ConstObjectSlotBase + 6;
const MetaSlotBase = ConstStorageSlotBase + 4;
const DataMemberDescriptionSlotBase = MetaSlotBase + 1;
const ConstAddressSlotBase = DataMemberDescriptionSlotBase + 6;
const ConstLabelAddressSlotBase = ConstAddressSlotBase + 18;
const ASTSlotBase = 0;
const AttributeSpecifierASTSlotBase = ASTSlotBase + 3;
const ExpressionASTSlotBase = AttributeSpecifierASTSlotBase + 1;
const MemInitializerASTSlotBase = ExpressionASTSlotBase + 2;
const NestedNameSpecifierASTSlotBase = MemInitializerASTSlotBase + 3;
const TemplateParameterASTSlotBase = NestedNameSpecifierASTSlotBase + 1;
const UnitASTSlotBase = TemplateParameterASTSlotBase + 3;
const TranslationUnitASTSlotBase = UnitASTSlotBase + 1;
const ModuleUnitASTSlotBase = TranslationUnitASTSlotBase + 1;
const SimpleDeclarationASTSlotBase = ModuleUnitASTSlotBase + 4;
const AsmDeclarationASTSlotBase = SimpleDeclarationASTSlotBase + 5;
const NamespaceAliasDefinitionASTSlotBase = AsmDeclarationASTSlotBase + 13;
const UsingDeclarationASTSlotBase = NamespaceAliasDefinitionASTSlotBase + 8;
const UsingEnumDeclarationASTSlotBase = UsingDeclarationASTSlotBase + 4;
const UsingDirectiveASTSlotBase = UsingEnumDeclarationASTSlotBase + 3;
const StaticAssertDeclarationASTSlotBase = UsingDirectiveASTSlotBase + 6;
const ConstevalBlockDeclarationASTSlotBase =
  StaticAssertDeclarationASTSlotBase + 9;
const AliasDeclarationASTSlotBase = ConstevalBlockDeclarationASTSlotBase + 3;
const OpaqueEnumDeclarationASTSlotBase = AliasDeclarationASTSlotBase + 9;
const FunctionDefinitionASTSlotBase = OpaqueEnumDeclarationASTSlotBase + 9;
const TemplateDeclarationASTSlotBase = FunctionDefinitionASTSlotBase + 6;
const ConceptDefinitionASTSlotBase = TemplateDeclarationASTSlotBase + 8;
const DeductionGuideASTSlotBase = ConceptDefinitionASTSlotBase + 7;
const ExplicitInstantiationASTSlotBase = DeductionGuideASTSlotBase + 11;
const ExportDeclarationASTSlotBase = ExplicitInstantiationASTSlotBase + 3;
const ExportCompoundDeclarationASTSlotBase = ExportDeclarationASTSlotBase + 2;
const LinkageSpecificationASTSlotBase =
  ExportCompoundDeclarationASTSlotBase + 4;
const NamespaceDefinitionASTSlotBase = LinkageSpecificationASTSlotBase + 6;
const EmptyDeclarationASTSlotBase = NamespaceDefinitionASTSlotBase + 12;
const AttributeDeclarationASTSlotBase = EmptyDeclarationASTSlotBase + 1;
const ModuleImportDeclarationASTSlotBase = AttributeDeclarationASTSlotBase + 2;
const ParameterDeclarationASTSlotBase = ModuleImportDeclarationASTSlotBase + 4;
const AccessDeclarationASTSlotBase = ParameterDeclarationASTSlotBase + 11;
const StructuredBindingDeclarationASTSlotBase =
  AccessDeclarationASTSlotBase + 3;
const AsmOperandASTSlotBase = StructuredBindingDeclarationASTSlotBase + 9;
const AsmQualifierASTSlotBase = AsmOperandASTSlotBase + 9;
const AsmClobberASTSlotBase = AsmQualifierASTSlotBase + 2;
const AsmGotoLabelASTSlotBase = AsmClobberASTSlotBase + 2;
const SplicerASTSlotBase = AsmGotoLabelASTSlotBase + 2;
const GlobalModuleFragmentASTSlotBase = SplicerASTSlotBase + 6;
const PrivateModuleFragmentASTSlotBase = GlobalModuleFragmentASTSlotBase + 3;
const ModuleDeclarationASTSlotBase = PrivateModuleFragmentASTSlotBase + 5;
const ModuleNameASTSlotBase = ModuleDeclarationASTSlotBase + 6;
const ModuleQualifierASTSlotBase = ModuleNameASTSlotBase + 3;
const ModulePartitionASTSlotBase = ModuleQualifierASTSlotBase + 4;
const ImportNameASTSlotBase = ModulePartitionASTSlotBase + 2;
const InitDeclaratorASTSlotBase = ImportNameASTSlotBase + 3;
const DeclaratorASTSlotBase = InitDeclaratorASTSlotBase + 4;
const UsingDeclaratorASTSlotBase = DeclaratorASTSlotBase + 3;
const EnumeratorASTSlotBase = UsingDeclaratorASTSlotBase + 7;
const TypeIdASTSlotBase = EnumeratorASTSlotBase + 6;
const HandlerASTSlotBase = TypeIdASTSlotBase + 4;
const BaseSpecifierASTSlotBase = HandlerASTSlotBase + 6;
const RequiresClauseASTSlotBase = BaseSpecifierASTSlotBase + 12;
const ParameterDeclarationClauseASTSlotBase = RequiresClauseASTSlotBase + 2;
const TrailingReturnTypeASTSlotBase = ParameterDeclarationClauseASTSlotBase + 5;
const LambdaSpecifierASTSlotBase = TrailingReturnTypeASTSlotBase + 2;
const TypeConstraintASTSlotBase = LambdaSpecifierASTSlotBase + 2;
const AttributeArgumentClauseASTSlotBase = TypeConstraintASTSlotBase + 7;
const AttributeASTSlotBase = AttributeArgumentClauseASTSlotBase + 3;
const AttributeUsingPrefixASTSlotBase = AttributeASTSlotBase + 3;
const NewPlacementASTSlotBase = AttributeUsingPrefixASTSlotBase + 3;
const NestedNamespaceSpecifierASTSlotBase = NewPlacementASTSlotBase + 3;
const LabeledStatementASTSlotBase = NestedNamespaceSpecifierASTSlotBase + 6;
const CaseStatementASTSlotBase = LabeledStatementASTSlotBase + 4;
const DefaultStatementASTSlotBase = CaseStatementASTSlotBase + 7;
const ExpressionStatementASTSlotBase = DefaultStatementASTSlotBase + 3;
const CompoundStatementASTSlotBase = ExpressionStatementASTSlotBase + 3;
const IfStatementASTSlotBase = CompoundStatementASTSlotBase + 5;
const ConstevalIfStatementASTSlotBase = IfStatementASTSlotBase + 11;
const SwitchStatementASTSlotBase = ConstevalIfStatementASTSlotBase + 8;
const WhileStatementASTSlotBase = SwitchStatementASTSlotBase + 8;
const DoStatementASTSlotBase = WhileStatementASTSlotBase + 7;
const ForRangeStatementASTSlotBase = DoStatementASTSlotBase + 9;
const ForStatementASTSlotBase = ForRangeStatementASTSlotBase + 11;
const BreakStatementASTSlotBase = ForStatementASTSlotBase + 10;
const ContinueStatementASTSlotBase = BreakStatementASTSlotBase + 3;
const ReturnStatementASTSlotBase = ContinueStatementASTSlotBase + 3;
const CoroutineReturnStatementASTSlotBase = ReturnStatementASTSlotBase + 4;
const GotoStatementASTSlotBase = CoroutineReturnStatementASTSlotBase + 4;
const DeclarationStatementASTSlotBase = GotoStatementASTSlotBase + 8;
const TryBlockStatementASTSlotBase = DeclarationStatementASTSlotBase + 1;
const CharLiteralExpressionASTSlotBase = TryBlockStatementASTSlotBase + 4;
const BoolLiteralExpressionASTSlotBase = CharLiteralExpressionASTSlotBase + 3;
const IntLiteralExpressionASTSlotBase = BoolLiteralExpressionASTSlotBase + 2;
const FloatLiteralExpressionASTSlotBase = IntLiteralExpressionASTSlotBase + 3;
const NullptrLiteralExpressionASTSlotBase =
  FloatLiteralExpressionASTSlotBase + 3;
const StringLiteralExpressionASTSlotBase =
  NullptrLiteralExpressionASTSlotBase + 2;
const UserDefinedStringLiteralExpressionASTSlotBase =
  StringLiteralExpressionASTSlotBase + 3;
const ObjectLiteralExpressionASTSlotBase =
  UserDefinedStringLiteralExpressionASTSlotBase + 4;
const ThisExpressionASTSlotBase = ObjectLiteralExpressionASTSlotBase + 5;
const PackIndexExpressionASTSlotBase = ThisExpressionASTSlotBase + 1;
const GenericSelectionExpressionASTSlotBase =
  PackIndexExpressionASTSlotBase + 5;
const NestedStatementExpressionASTSlotBase =
  GenericSelectionExpressionASTSlotBase + 7;
const DefaultInitializerExpressionASTSlotBase =
  NestedStatementExpressionASTSlotBase + 3;
const NestedExpressionASTSlotBase = DefaultInitializerExpressionASTSlotBase + 2;
const IdExpressionASTSlotBase = NestedExpressionASTSlotBase + 3;
const LambdaExpressionASTSlotBase = IdExpressionASTSlotBase + 5;
const BlockLiteralExpressionASTSlotBase = LambdaExpressionASTSlotBase + 22;
const FoldExpressionASTSlotBase = BlockLiteralExpressionASTSlotBase + 6;
const RightFoldExpressionASTSlotBase = FoldExpressionASTSlotBase + 9;
const LeftFoldExpressionASTSlotBase = RightFoldExpressionASTSlotBase + 6;
const RequiresExpressionASTSlotBase = LeftFoldExpressionASTSlotBase + 6;
const VaArgExpressionASTSlotBase = RequiresExpressionASTSlotBase + 7;
const SubscriptExpressionASTSlotBase = VaArgExpressionASTSlotBase + 6;
const CallExpressionASTSlotBase = SubscriptExpressionASTSlotBase + 6;
const TypeConstructionASTSlotBase = CallExpressionASTSlotBase + 7;
const BracedTypeConstructionASTSlotBase = TypeConstructionASTSlotBase + 5;
const SpliceMemberExpressionASTSlotBase = BracedTypeConstructionASTSlotBase + 4;
const MemberExpressionASTSlotBase = SpliceMemberExpressionASTSlotBase + 8;
const PostIncrExpressionASTSlotBase = MemberExpressionASTSlotBase + 8;
const CppCastExpressionASTSlotBase = PostIncrExpressionASTSlotBase + 5;
const BuiltinBitCastExpressionASTSlotBase = CppCastExpressionASTSlotBase + 8;
const BuiltinConvertVectorExpressionASTSlotBase =
  BuiltinBitCastExpressionASTSlotBase + 6;
const BuiltinOffsetofExpressionASTSlotBase =
  BuiltinConvertVectorExpressionASTSlotBase + 6;
const TypeidExpressionASTSlotBase = BuiltinOffsetofExpressionASTSlotBase + 9;
const TypeidOfTypeExpressionASTSlotBase = TypeidExpressionASTSlotBase + 4;
const SpliceExpressionASTSlotBase = TypeidOfTypeExpressionASTSlotBase + 4;
const GlobalScopeReflectExpressionASTSlotBase = SpliceExpressionASTSlotBase + 2;
const NamespaceReflectExpressionASTSlotBase =
  GlobalScopeReflectExpressionASTSlotBase + 2;
const TypeIdReflectExpressionASTSlotBase =
  NamespaceReflectExpressionASTSlotBase + 4;
const ReflectExpressionASTSlotBase = TypeIdReflectExpressionASTSlotBase + 2;
const LabelAddressExpressionASTSlotBase = ReflectExpressionASTSlotBase + 2;
const UnaryExpressionASTSlotBase = LabelAddressExpressionASTSlotBase + 3;
const AwaitExpressionASTSlotBase = UnaryExpressionASTSlotBase + 5;
const SizeofExpressionASTSlotBase = AwaitExpressionASTSlotBase + 2;
const SizeofTypeExpressionASTSlotBase = SizeofExpressionASTSlotBase + 3;
const SizeofPackExpressionASTSlotBase = SizeofTypeExpressionASTSlotBase + 5;
const AlignofTypeExpressionASTSlotBase = SizeofPackExpressionASTSlotBase + 7;
const AlignofExpressionASTSlotBase = AlignofTypeExpressionASTSlotBase + 4;
const NoexceptExpressionASTSlotBase = AlignofExpressionASTSlotBase + 2;
const NewExpressionASTSlotBase = NoexceptExpressionASTSlotBase + 5;
const DeleteExpressionASTSlotBase = NewExpressionASTSlotBase + 14;
const CastExpressionASTSlotBase = DeleteExpressionASTSlotBase + 7;
const ImplicitCastExpressionASTSlotBase = CastExpressionASTSlotBase + 4;
const ConstExpressionASTSlotBase = ImplicitCastExpressionASTSlotBase + 4;
const BinaryExpressionASTSlotBase = ConstExpressionASTSlotBase + 5;
const ConditionalExpressionASTSlotBase = BinaryExpressionASTSlotBase + 6;
const YieldExpressionASTSlotBase = ConditionalExpressionASTSlotBase + 5;
const ThrowExpressionASTSlotBase = YieldExpressionASTSlotBase + 2;
const AssignmentExpressionASTSlotBase = ThrowExpressionASTSlotBase + 2;
const CompoundAssignmentExpressionASTSlotBase =
  AssignmentExpressionASTSlotBase + 6;
const PackExpansionExpressionASTSlotBase =
  CompoundAssignmentExpressionASTSlotBase + 8;
const DesignatedInitializerClauseASTSlotBase =
  PackExpansionExpressionASTSlotBase + 2;
const TypeTraitExpressionASTSlotBase =
  DesignatedInitializerClauseASTSlotBase + 3;
const ConditionExpressionASTSlotBase = TypeTraitExpressionASTSlotBase + 6;
const EqualInitializerASTSlotBase = ConditionExpressionASTSlotBase + 5;
const BracedInitListASTSlotBase = EqualInitializerASTSlotBase + 2;
const ParenInitializerASTSlotBase = BracedInitListASTSlotBase + 6;
const ThreeWayComparisonExpressionASTSlotBase = ParenInitializerASTSlotBase + 4;
const DefaultGenericAssociationASTSlotBase =
  ThreeWayComparisonExpressionASTSlotBase + 5;
const TypeGenericAssociationASTSlotBase =
  DefaultGenericAssociationASTSlotBase + 3;
const DotDesignatorASTSlotBase = TypeGenericAssociationASTSlotBase + 3;
const SubscriptDesignatorASTSlotBase = DotDesignatorASTSlotBase + 4;
const TemplateTypeParameterASTSlotBase = SubscriptDesignatorASTSlotBase + 5;
const NonTypeTemplateParameterASTSlotBase =
  TemplateTypeParameterASTSlotBase + 12;
const TypenameTypeParameterASTSlotBase =
  NonTypeTemplateParameterASTSlotBase + 1;
const ConstraintTypeParameterASTSlotBase = TypenameTypeParameterASTSlotBase + 8;
const TypedefSpecifierASTSlotBase = ConstraintTypeParameterASTSlotBase + 7;
const FriendSpecifierASTSlotBase = TypedefSpecifierASTSlotBase + 1;
const ConstevalSpecifierASTSlotBase = FriendSpecifierASTSlotBase + 1;
const ConstinitSpecifierASTSlotBase = ConstevalSpecifierASTSlotBase + 1;
const ConstexprSpecifierASTSlotBase = ConstinitSpecifierASTSlotBase + 1;
const InlineSpecifierASTSlotBase = ConstexprSpecifierASTSlotBase + 1;
const NoreturnSpecifierASTSlotBase = InlineSpecifierASTSlotBase + 1;
const StaticSpecifierASTSlotBase = NoreturnSpecifierASTSlotBase + 1;
const ExternSpecifierASTSlotBase = StaticSpecifierASTSlotBase + 1;
const RegisterSpecifierASTSlotBase = ExternSpecifierASTSlotBase + 1;
const ThreadLocalSpecifierASTSlotBase = RegisterSpecifierASTSlotBase + 1;
const ThreadSpecifierASTSlotBase = ThreadLocalSpecifierASTSlotBase + 1;
const MutableSpecifierASTSlotBase = ThreadSpecifierASTSlotBase + 1;
const VirtualSpecifierASTSlotBase = MutableSpecifierASTSlotBase + 1;
const ExplicitSpecifierASTSlotBase = VirtualSpecifierASTSlotBase + 1;
const AutoTypeSpecifierASTSlotBase = ExplicitSpecifierASTSlotBase + 4;
const VoidTypeSpecifierASTSlotBase = AutoTypeSpecifierASTSlotBase + 1;
const SizeTypeSpecifierASTSlotBase = VoidTypeSpecifierASTSlotBase + 1;
const SignTypeSpecifierASTSlotBase = SizeTypeSpecifierASTSlotBase + 2;
const BuiltinTypeSpecifierASTSlotBase = SignTypeSpecifierASTSlotBase + 2;
const UnaryBuiltinTypeSpecifierASTSlotBase =
  BuiltinTypeSpecifierASTSlotBase + 2;
const BinaryBuiltinTypeSpecifierASTSlotBase =
  UnaryBuiltinTypeSpecifierASTSlotBase + 5;
const IntegralTypeSpecifierASTSlotBase =
  BinaryBuiltinTypeSpecifierASTSlotBase + 7;
const FloatingPointTypeSpecifierASTSlotBase =
  IntegralTypeSpecifierASTSlotBase + 2;
const ComplexTypeSpecifierASTSlotBase =
  FloatingPointTypeSpecifierASTSlotBase + 2;
const NamedTypeSpecifierASTSlotBase = ComplexTypeSpecifierASTSlotBase + 1;
const AtomicTypeSpecifierASTSlotBase = NamedTypeSpecifierASTSlotBase + 5;
const BitIntTypeSpecifierASTSlotBase = AtomicTypeSpecifierASTSlotBase + 4;
const UnderlyingTypeSpecifierASTSlotBase = BitIntTypeSpecifierASTSlotBase + 5;
const PackIndexTypeSpecifierASTSlotBase =
  UnderlyingTypeSpecifierASTSlotBase + 4;
const ElaboratedTypeSpecifierASTSlotBase =
  PackIndexTypeSpecifierASTSlotBase + 5;
const DecltypeAutoSpecifierASTSlotBase = ElaboratedTypeSpecifierASTSlotBase + 9;
const DecltypeSpecifierASTSlotBase = DecltypeAutoSpecifierASTSlotBase + 4;
const PlaceholderTypeSpecifierASTSlotBase = DecltypeSpecifierASTSlotBase + 5;
const ConstQualifierASTSlotBase = PlaceholderTypeSpecifierASTSlotBase + 2;
const VolatileQualifierASTSlotBase = ConstQualifierASTSlotBase + 1;
const AtomicQualifierASTSlotBase = VolatileQualifierASTSlotBase + 1;
const RestrictQualifierASTSlotBase = AtomicQualifierASTSlotBase + 1;
const NullabilityQualifierASTSlotBase = RestrictQualifierASTSlotBase + 1;
const OpaqueEnumSpecifierASTSlotBase = NullabilityQualifierASTSlotBase + 2;
const EnumSpecifierASTSlotBase = OpaqueEnumSpecifierASTSlotBase + 1;
const ClassSpecifierASTSlotBase = EnumSpecifierASTSlotBase + 12;
const TypenameSpecifierASTSlotBase = ClassSpecifierASTSlotBase + 14;
const SplicerTypeSpecifierASTSlotBase = TypenameSpecifierASTSlotBase + 6;
const PointerOperatorASTSlotBase = SplicerTypeSpecifierASTSlotBase + 2;
const ReferenceOperatorASTSlotBase = PointerOperatorASTSlotBase + 3;
const PtrToMemberOperatorASTSlotBase = ReferenceOperatorASTSlotBase + 5;
const BlockPointerOperatorASTSlotBase = PtrToMemberOperatorASTSlotBase + 4;
const BitfieldDeclaratorASTSlotBase = BlockPointerOperatorASTSlotBase + 3;
const ParameterPackASTSlotBase = BitfieldDeclaratorASTSlotBase + 5;
const IdDeclaratorASTSlotBase = ParameterPackASTSlotBase + 2;
const NestedDeclaratorASTSlotBase = IdDeclaratorASTSlotBase + 5;
const FunctionDeclaratorChunkASTSlotBase = NestedDeclaratorASTSlotBase + 3;
const ArrayDeclaratorChunkASTSlotBase = FunctionDeclaratorChunkASTSlotBase + 12;
const NameIdASTSlotBase = ArrayDeclaratorChunkASTSlotBase + 6;
const DestructorIdASTSlotBase = NameIdASTSlotBase + 2;
const DecltypeIdASTSlotBase = DestructorIdASTSlotBase + 2;
const PackIndexIdASTSlotBase = DecltypeIdASTSlotBase + 1;
const OperatorFunctionIdASTSlotBase = PackIndexIdASTSlotBase + 1;
const LiteralOperatorIdASTSlotBase = OperatorFunctionIdASTSlotBase + 5;
const ConversionFunctionIdASTSlotBase = LiteralOperatorIdASTSlotBase + 5;
const SimpleTemplateIdASTSlotBase = ConversionFunctionIdASTSlotBase + 2;
const LiteralOperatorTemplateIdASTSlotBase = SimpleTemplateIdASTSlotBase + 6;
const OperatorFunctionTemplateIdASTSlotBase =
  LiteralOperatorTemplateIdASTSlotBase + 4;
const GlobalNestedNameSpecifierASTSlotBase =
  OperatorFunctionTemplateIdASTSlotBase + 4;
const SimpleNestedNameSpecifierASTSlotBase =
  GlobalNestedNameSpecifierASTSlotBase + 1;
const DecltypeNestedNameSpecifierASTSlotBase =
  SimpleNestedNameSpecifierASTSlotBase + 4;
const PackIndexNestedNameSpecifierASTSlotBase =
  DecltypeNestedNameSpecifierASTSlotBase + 2;
const TemplateNestedNameSpecifierASTSlotBase =
  PackIndexNestedNameSpecifierASTSlotBase + 2;
const DefaultFunctionBodyASTSlotBase =
  TemplateNestedNameSpecifierASTSlotBase + 5;
const CompoundStatementFunctionBodyASTSlotBase =
  DefaultFunctionBodyASTSlotBase + 3;
const TryStatementFunctionBodyASTSlotBase =
  CompoundStatementFunctionBodyASTSlotBase + 3;
const DeleteFunctionBodyASTSlotBase = TryStatementFunctionBodyASTSlotBase + 5;
const TypeTemplateArgumentASTSlotBase = DeleteFunctionBodyASTSlotBase + 3;
const ExpressionTemplateArgumentASTSlotBase =
  TypeTemplateArgumentASTSlotBase + 1;
const ThrowExceptionSpecifierASTSlotBase =
  ExpressionTemplateArgumentASTSlotBase + 2;
const NoexceptSpecifierASTSlotBase = ThrowExceptionSpecifierASTSlotBase + 3;
const SimpleRequirementASTSlotBase = NoexceptSpecifierASTSlotBase + 4;
const CompoundRequirementASTSlotBase = SimpleRequirementASTSlotBase + 2;
const TypeRequirementASTSlotBase = CompoundRequirementASTSlotBase + 7;
const NestedRequirementASTSlotBase = TypeRequirementASTSlotBase + 3;
const NewParenInitializerASTSlotBase = NestedRequirementASTSlotBase + 3;
const NewBracedInitializerASTSlotBase = NewParenInitializerASTSlotBase + 3;
const ParenMemInitializerASTSlotBase = NewBracedInitializerASTSlotBase + 1;
const BracedMemInitializerASTSlotBase = ParenMemInitializerASTSlotBase + 6;
const ThisLambdaCaptureASTSlotBase = BracedMemInitializerASTSlotBase + 4;
const DerefThisLambdaCaptureASTSlotBase = ThisLambdaCaptureASTSlotBase + 3;
const SimpleLambdaCaptureASTSlotBase = DerefThisLambdaCaptureASTSlotBase + 4;
const RefLambdaCaptureASTSlotBase = SimpleLambdaCaptureASTSlotBase + 5;
const RefInitLambdaCaptureASTSlotBase = RefLambdaCaptureASTSlotBase + 6;
const InitLambdaCaptureASTSlotBase = RefInitLambdaCaptureASTSlotBase + 7;
const EllipsisExceptionDeclarationASTSlotBase =
  InitLambdaCaptureASTSlotBase + 6;
const TypeExceptionDeclarationASTSlotBase =
  EllipsisExceptionDeclarationASTSlotBase + 1;
const CxxAttributeASTSlotBase = TypeExceptionDeclarationASTSlotBase + 5;
const GccAttributeASTSlotBase = CxxAttributeASTSlotBase + 6;
const AlignasAttributeASTSlotBase = GccAttributeASTSlotBase + 6;
const AlignasTypeAttributeASTSlotBase = AlignasAttributeASTSlotBase + 6;
const AsmAttributeASTSlotBase = AlignasTypeAttributeASTSlotBase + 6;
const ScopedAttributeTokenASTSlotBase = AsmAttributeASTSlotBase + 5;
const SimpleAttributeTokenASTSlotBase = ScopedAttributeTokenASTSlotBase + 5;
const LiteralSlotBase = 0;
const IntegerLiteralSlotBase = LiteralSlotBase + 2;
const FloatLiteralSlotBase = IntegerLiteralSlotBase + 2;
const StringLiteralSlotBase = FloatLiteralSlotBase + 3;
const CharLiteralSlotBase = StringLiteralSlotBase + 7;
const NameSlotBase = 0;
const IdentifierSlotBase = NameSlotBase + 2;
const OperatorIdSlotBase = IdentifierSlotBase + 8;
const DestructorIdSlotBase = OperatorIdSlotBase + 1;
const LiteralOperatorIdSlotBase = DestructorIdSlotBase + 1;
const ConversionFunctionIdSlotBase = LiteralOperatorIdSlotBase + 1;
const TemplateIdSlotBase = ConversionFunctionIdSlotBase + 1;
const SymbolSlotBase = 0;
const ScopeSymbolSlotBase = SymbolSlotBase + 60;
const NamespaceSymbolSlotBase = ScopeSymbolSlotBase + 5;
const ConceptSymbolSlotBase = NamespaceSymbolSlotBase + 4;
const DeductionGuideSymbolSlotBase = ConceptSymbolSlotBase + 11;
const BaseClassSymbolSlotBase = DeductionGuideSymbolSlotBase + 12;
const InjectedClassNameSymbolSlotBase = BaseClassSymbolSlotBase + 2;
const ClassSymbolSlotBase = InjectedClassNameSymbolSlotBase + 1;
const EnumSymbolSlotBase = ClassSymbolSlotBase + 71;
const ScopedEnumSymbolSlotBase = EnumSymbolSlotBase + 15;
const FunctionSymbolSlotBase = ScopedEnumSymbolSlotBase + 13;
const OverloadSetSymbolSlotBase = FunctionSymbolSlotBase + 84;
const LambdaSymbolSlotBase = OverloadSetSymbolSlotBase + 4;
const BlockLiteralSymbolSlotBase = LambdaSymbolSlotBase + 13;
const FunctionParametersSymbolSlotBase = BlockLiteralSymbolSlotBase + 4;
const TemplateParametersSymbolSlotBase = FunctionParametersSymbolSlotBase + 2;
const BlockSymbolSlotBase = TemplateParametersSymbolSlotBase + 1;
const TypeAliasSymbolSlotBase = BlockSymbolSlotBase + 2;
const VariableSymbolSlotBase = TypeAliasSymbolSlotBase + 18;
const FieldSymbolSlotBase = VariableSymbolSlotBase + 39;
const ParameterSymbolSlotBase = FieldSymbolSlotBase + 29;
const ParameterPackSymbolSlotBase = ParameterSymbolSlotBase + 10;
const TypeParameterSymbolSlotBase = ParameterPackSymbolSlotBase + 1;
const NonTypeParameterSymbolSlotBase = TypeParameterSymbolSlotBase + 1;
const TemplateTypeParameterSymbolSlotBase = NonTypeParameterSymbolSlotBase + 5;
const ConstraintTypeParameterSymbolSlotBase =
  TemplateTypeParameterSymbolSlotBase + 2;
const EnumeratorSymbolSlotBase = ConstraintTypeParameterSymbolSlotBase + 6;
const NamespaceAliasSymbolSlotBase = EnumeratorSymbolSlotBase + 1;
const UsingDeclarationSymbolSlotBase = NamespaceAliasSymbolSlotBase + 1;
const TypeSlotBase = 0;
const QualTypeSlotBase = TypeSlotBase + 3;
const BoundedArrayTypeSlotBase = QualTypeSlotBase + 5;
const UnboundedArrayTypeSlotBase = BoundedArrayTypeSlotBase + 2;
const PointerTypeSlotBase = UnboundedArrayTypeSlotBase + 1;
const LvalueReferenceTypeSlotBase = PointerTypeSlotBase + 1;
const RvalueReferenceTypeSlotBase = LvalueReferenceTypeSlotBase + 1;
const OverloadSetTypeSlotBase = RvalueReferenceTypeSlotBase + 1;
const FunctionTypeSlotBase = OverloadSetTypeSlotBase + 1;
const ClassTypeSlotBase = FunctionTypeSlotBase + 9;
const EnumTypeSlotBase = ClassTypeSlotBase + 4;
const ScopedEnumTypeSlotBase = EnumTypeSlotBase + 2;
const MemberObjectPointerTypeSlotBase = ScopedEnumTypeSlotBase + 2;
const MemberFunctionPointerTypeSlotBase = MemberObjectPointerTypeSlotBase + 2;
const BlockPointerTypeSlotBase = MemberFunctionPointerTypeSlotBase + 2;
const NamespaceTypeSlotBase = BlockPointerTypeSlotBase + 1;
const TypeParameterTypeSlotBase = NamespaceTypeSlotBase + 1;
const TemplateTypeParameterTypeSlotBase = TypeParameterTypeSlotBase + 3;
const TemplateTypeParameterSpecializationTypeSlotBase =
  TemplateTypeParameterTypeSlotBase + 4;
const PackExpansionTypeSlotBase =
  TemplateTypeParameterSpecializationTypeSlotBase + 2;
const DecltypeTypeSlotBase = PackExpansionTypeSlotBase + 1;
const UnresolvedNameTypeSlotBase = DecltypeTypeSlotBase + 1;
const UnresolvedBoundedArrayTypeSlotBase = UnresolvedNameTypeSlotBase + 3;
const UnresolvedUnderlyingTypeSlotBase = UnresolvedBoundedArrayTypeSlotBase + 2;
const UnresolvedPackIndexTypeSlotBase = UnresolvedUnderlyingTypeSlotBase + 1;
const UnresolvedBuiltinTypeSlotBase = UnresolvedPackIndexTypeSlotBase + 2;
const BitIntTypeSlotBase = UnresolvedBuiltinTypeSlotBase + 2;
const UnsignedBitIntTypeSlotBase = BitIntTypeSlotBase + 1;
const UnresolvedBitIntTypeSlotBase = UnsignedBitIntTypeSlotBase + 1;
const VectorTypeSlotBase = UnresolvedBitIntTypeSlotBase + 2;
const UnresolvedVectorTypeSlotBase = VectorTypeSlotBase + 3;
const ComplexTypeSlotBase = UnresolvedVectorTypeSlotBase + 4;
const AtomicTypeSlotBase = ComplexTypeSlotBase + 1;
const SveTypeSlotBase = AtomicTypeSlotBase + 1;
/** @category Constant Values */
export class DefaultInitializerContext extends ModelObject {
  get location(): SourceLocation | undefined {
    return Token.from(
      cxx.readMisc(this.handle, DefaultInitializerContextSlotBase + 0),
      this.modelOwner,
    )?.location;
  }
  get scope(): ScopeSymbol | undefined {
    return symbolOf(
      cxx.readMisc(this.handle, DefaultInitializerContextSlotBase + 1),
      this.modelOwner,
    );
  }
  get entity(): Symbol | undefined {
    return symbolOf(
      cxx.readMisc(this.handle, DefaultInitializerContextSlotBase + 2),
      this.modelOwner,
    );
  }
}
/** @category Constant Values */
export class InitializerList extends ModelObject {
  get size(): number {
    return cxx.readMisc(this.handle, InitializerListSlotBase + 0);
  }
  get initializedElements(): Iterable<readonly [ConstValue, Type | undefined]> {
    return miscValItems(
      this.modelOwner,
      this.handle,
      InitializerListSlotBase + 1,
      (item: any) => decodeTuple(item, this.modelOwner),
    );
  }
  get hasFiller(): boolean {
    return cxx.readMisc(this.handle, InitializerListSlotBase + 2) !== 0;
  }
  get filler(): readonly [ConstValue, Type | undefined] {
    return decodeTuple(
      cxx.readMiscVal(this.handle, InitializerListSlotBase + 3),
      this.modelOwner,
    );
  }
}
/** @category Constant Values */
export class ConstComplex extends ModelObject {
  get real(): ConstValue {
    return decodeConstValue(
      cxx.readMiscVal(this.handle, ConstComplexSlotBase + 0),
      this.modelOwner,
    );
  }
  get imag(): ConstValue {
    return decodeConstValue(
      cxx.readMiscVal(this.handle, ConstComplexSlotBase + 1),
      this.modelOwner,
    );
  }
}
/** @category Constant Values */
export class ConstObject extends ModelObject {
  get type(): Type | undefined {
    return typeOf(
      cxx.readMisc(this.handle, ConstObjectSlotBase + 0),
      this.modelOwner,
    );
  }
  get isConstexprUnknown(): boolean {
    return cxx.readMisc(this.handle, ConstObjectSlotBase + 1) !== 0;
  }
  get lifetimeEnded(): boolean {
    return cxx.readMisc(this.handle, ConstObjectSlotBase + 2) !== 0;
  }
  get members(): Iterable<ConstObject_Member> {
    return miscValItems(
      this.modelOwner,
      this.handle,
      ConstObjectSlotBase + 3,
      (item: any) => decodeConstObject_Member(item, this.modelOwner),
    );
  }
  get transparentMemberPositions(): Iterable<number> {
    return miscItems(
      this.modelOwner,
      this.handle,
      ConstObjectSlotBase + 4,
      (item: any) => item,
    );
  }
  get isUnion(): boolean {
    return cxx.readMisc(this.handle, ConstObjectSlotBase + 5) !== 0;
  }
}
/** @category Constant Values */
export class ConstStorage extends ModelObject {
  get type(): Type | undefined {
    return typeOf(
      cxx.readMisc(this.handle, ConstStorageSlotBase + 0),
      this.modelOwner,
    );
  }
  get value(): ConstValue {
    return decodeConstValue(
      cxx.readMiscVal(this.handle, ConstStorageSlotBase + 1),
      this.modelOwner,
    );
  }
  get lifetimeEnded(): boolean {
    return cxx.readMisc(this.handle, ConstStorageSlotBase + 2) !== 0;
  }
  get backingArray(): ConstStorage | undefined {
    return objOf(
      cxx.readMisc(this.handle, ConstStorageSlotBase + 3),
      this.modelOwner,
      ConstStorage,
    );
  }
}
/** @category Constant Values */
export class Meta extends ModelObject {
  get value():
    | Type
    | Symbol
    | Meta_ConstExpr
    | Meta_Parameter
    | ConstAddress
    | DataMemberDescription
    | undefined {
    return decodeVariant(
      cxx.readMiscVal(this.handle, MetaSlotBase + 0),
      this.modelOwner,
    );
  }
}
/** @category Constant Values */
export class DataMemberDescription extends ModelObject {
  get type(): Type | undefined {
    return typeOf(
      cxx.readMisc(this.handle, DataMemberDescriptionSlotBase + 0),
      this.modelOwner,
    );
  }
  get name(): Identifier | undefined {
    return nameOf(
      cxx.readMisc(this.handle, DataMemberDescriptionSlotBase + 1),
      this.modelOwner,
    );
  }
  get alignment(): number | undefined {
    return cxx.readMiscVal(this.handle, DataMemberDescriptionSlotBase + 2) as
      number | undefined;
  }
  get bitWidth(): number | undefined {
    return cxx.readMiscVal(this.handle, DataMemberDescriptionSlotBase + 3) as
      number | undefined;
  }
  get noUniqueAddress(): boolean {
    return cxx.readMisc(this.handle, DataMemberDescriptionSlotBase + 4) !== 0;
  }
  get annotations(): Iterable<Meta> {
    return miscItems(
      this.modelOwner,
      this.handle,
      DataMemberDescriptionSlotBase + 5,
      (item: any) => objAt(item, this.modelOwner, Meta),
    );
  }
}
/** @category Constant Values */
export class ConstAddress extends ModelObject {
  get symbol(): Symbol | undefined {
    return symbolOf(
      cxx.readMisc(this.handle, ConstAddressSlotBase + 0),
      this.modelOwner,
    );
  }
  get typeInfoFor(): Type | undefined {
    return typeOf(
      cxx.readMisc(this.handle, ConstAddressSlotBase + 1),
      this.modelOwner,
    );
  }
  get owner(): ConstObject | undefined {
    return objOf(
      cxx.readMisc(this.handle, ConstAddressSlotBase + 2),
      this.modelOwner,
      ConstObject,
    );
  }
  get stringLiteral(): StringLiteral | undefined {
    return objOf(
      cxx.readMisc(this.handle, ConstAddressSlotBase + 3),
      this.modelOwner,
      StringLiteral,
    );
  }
  get offset(): bigint {
    return cxx.readMiscBigInt(this.handle, ConstAddressSlotBase + 4) as bigint;
  }
  get storage(): ConstStorage | undefined {
    return objOf(
      cxx.readMisc(this.handle, ConstAddressSlotBase + 5),
      this.modelOwner,
      ConstStorage,
    );
  }
  get arrayType(): Type | undefined {
    return typeOf(
      cxx.readMisc(this.handle, ConstAddressSlotBase + 6),
      this.modelOwner,
    );
  }
  get elementType(): Type | undefined {
    return typeOf(
      cxx.readMisc(this.handle, ConstAddressSlotBase + 7),
      this.modelOwner,
    );
  }
  get subobjectPath(): Iterable<Symbol | number | undefined> {
    return miscValItems(
      this.modelOwner,
      this.handle,
      ConstAddressSlotBase + 8,
      (item: any) => decodeVariant2(item, this.modelOwner),
    );
  }
  get memberAdjustment(): bigint {
    return cxx.readMiscBigInt(this.handle, ConstAddressSlotBase + 9) as bigint;
  }
  get classDisplacement(): bigint {
    return cxx.readMiscBigInt(this.handle, ConstAddressSlotBase + 10) as bigint;
  }
  get root(): Symbol | undefined {
    return symbolOf(
      cxx.readMisc(this.handle, ConstAddressSlotBase + 11),
      this.modelOwner,
    );
  }
  get displacement(): bigint {
    return cxx.readMiscBigInt(this.handle, ConstAddressSlotBase + 12) as bigint;
  }
  get objectHash(): number {
    return cxx.readMisc(this.handle, ConstAddressSlotBase + 13);
  }
  get designatedType(): Type | undefined {
    return typeOf(
      cxx.readMisc(this.handle, ConstAddressSlotBase + 14),
      this.modelOwner,
    );
  }
  get lifetimeEnded(): boolean {
    return cxx.readMisc(this.handle, ConstAddressSlotBase + 15) !== 0;
  }
  get isNull(): boolean {
    return cxx.readMisc(this.handle, ConstAddressSlotBase + 16) !== 0;
  }
  get denotesWholeOwner(): boolean {
    return cxx.readMisc(this.handle, ConstAddressSlotBase + 17) !== 0;
  }
}
/** @category Constant Values */
export class ConstLabelAddress extends ModelObject {
  get name(): string {
    return cxx.readMiscString(
      this.handle,
      ConstLabelAddressSlotBase + 0,
    ) as string;
  }
}
/** @category AST Nodes */
export abstract class AST extends ModelObject {
  readonly kind: ASTKind;
  constructor(handle: number, owner: ModelOwner, kind: ASTKind) {
    super(handle, owner);
    this.kind = kind;
  }
  get startLocation(): SourceLocation | undefined {
    return cxx.getStartLocation(this.handle, this.modelOwner.getUnitHandle());
  }
  get endLocation(): SourceLocation | undefined {
    return cxx.getEndLocation(this.handle, this.modelOwner.getUnitHandle());
  }
  get internalId(): number {
    return cxx.readAST(this.handle, ASTSlotBase + 0);
  }
  get firstSourceLocation(): SourceLocation | undefined {
    return Token.from(
      cxx.readAST(this.handle, ASTSlotBase + 1),
      this.modelOwner,
    )?.location;
  }
  get lastSourceLocation(): SourceLocation | undefined {
    return Token.from(
      cxx.readAST(this.handle, ASTSlotBase + 2),
      this.modelOwner,
    )?.location;
  }
}
/** @category AST Nodes */
export abstract class AttributeSpecifierAST extends AST {
  get attributes(): ReadonlyArray<Attribute> | undefined {
    return optionalOf(
      cxx.readASTVal(this.handle, AttributeSpecifierASTSlotBase + 0),
      (item: any) =>
        (item as any[]).map((element: any) =>
          decodeAttribute(element, this.modelOwner),
        ),
    );
  }
}
/** @category AST Nodes */
export abstract class AttributeTokenAST extends AST {}
/** @category AST Nodes */
export abstract class CoreDeclaratorAST extends AST {}
/** @category AST Nodes */
export abstract class DeclarationAST extends AST {}
/** @category AST Nodes */
export abstract class DeclaratorChunkAST extends AST {}
/** @category AST Nodes */
export abstract class DesignatorAST extends AST {}
/** @category AST Nodes */
export abstract class ExceptionDeclarationAST extends AST {}
/** @category AST Nodes */
export abstract class ExceptionSpecifierAST extends AST {}
/** @category AST Nodes */
export abstract class ExpressionAST extends AST {
  get valueCategory(): ValueCategory {
    return valueCategoryNames[
      cxx.readAST(this.handle, ExpressionASTSlotBase + 0)
    ]!;
  }
  get type(): Type | undefined {
    return typeOf(
      cxx.readAST(this.handle, ExpressionASTSlotBase + 1),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export abstract class FunctionBodyAST extends AST {}
/** @category AST Nodes */
export abstract class GenericAssociationAST extends AST {}
/** @category AST Nodes */
export abstract class LambdaCaptureAST extends AST {}
/** @category AST Nodes */
export abstract class MemInitializerAST extends AST {
  get symbol(): Symbol | undefined {
    return symbolOf(
      cxx.readAST(this.handle, MemInitializerASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get constructorSymbol(): FunctionSymbol | undefined {
    return symbolOf(
      cxx.readAST(this.handle, MemInitializerASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get initialization(): ObjectInitializationInfo {
    return decodeObjectInitializationInfo(
      cxx.readASTVal(this.handle, MemInitializerASTSlotBase + 2),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export abstract class NestedNameSpecifierAST extends AST {
  get symbol(): Symbol | undefined {
    return symbolOf(
      cxx.readAST(this.handle, NestedNameSpecifierASTSlotBase + 0),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export abstract class NewInitializerAST extends AST {}
/** @category AST Nodes */
export abstract class PtrOperatorAST extends AST {}
/** @category AST Nodes */
export abstract class RequirementAST extends AST {}
/** @category AST Nodes */
export abstract class SpecifierAST extends AST {}
/** @category AST Nodes */
export abstract class StatementAST extends AST {}
/** @category AST Nodes */
export abstract class TemplateArgumentAST extends AST {}
/** @category AST Nodes */
export abstract class TemplateParameterAST extends AST {
  get symbol(): Symbol | undefined {
    return symbolOf(
      cxx.readAST(this.handle, TemplateParameterASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get depth(): number {
    return cxx.readAST(this.handle, TemplateParameterASTSlotBase + 1);
  }
  get index(): number {
    return cxx.readAST(this.handle, TemplateParameterASTSlotBase + 2);
  }
}
/** @category AST Nodes */
export abstract class UnitAST extends AST {
  get symbol(): NamespaceSymbol | undefined {
    return symbolOf(
      cxx.readAST(this.handle, UnitASTSlotBase + 0),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export abstract class UnqualifiedIdAST extends AST {}
/** @category AST Nodes */
export class TranslationUnitAST extends UnitAST {
  get declarationList(): Iterable<DeclarationAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, TranslationUnitASTSlotBase + 0),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
}
/** @category AST Nodes */
export class ModuleUnitAST extends UnitAST {
  get globalModuleFragment(): GlobalModuleFragmentAST | undefined {
    return astOf(
      cxx.readAST(this.handle, ModuleUnitASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get moduleDeclaration(): ModuleDeclarationAST | undefined {
    return astOf(
      cxx.readAST(this.handle, ModuleUnitASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get declarationList(): Iterable<DeclarationAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, ModuleUnitASTSlotBase + 2),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get privateModuleFragment(): PrivateModuleFragmentAST | undefined {
    return astOf(
      cxx.readAST(this.handle, ModuleUnitASTSlotBase + 3),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class SimpleDeclarationAST extends DeclarationAST {
  get attributeList(): Iterable<AttributeSpecifierAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, SimpleDeclarationASTSlotBase + 0),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get declSpecifierList(): Iterable<SpecifierAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, SimpleDeclarationASTSlotBase + 1),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get initDeclaratorList(): Iterable<InitDeclaratorAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, SimpleDeclarationASTSlotBase + 2),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get requiresClause(): RequiresClauseAST | undefined {
    return astOf(
      cxx.readAST(this.handle, SimpleDeclarationASTSlotBase + 3),
      this.modelOwner,
    );
  }
  get semicolonToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, SimpleDeclarationASTSlotBase + 4),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class AsmDeclarationAST extends DeclarationAST {
  get attributeList(): Iterable<AttributeSpecifierAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, AsmDeclarationASTSlotBase + 0),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get asmQualifierList(): Iterable<AsmQualifierAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, AsmDeclarationASTSlotBase + 1),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get asmToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, AsmDeclarationASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get lparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, AsmDeclarationASTSlotBase + 3),
      this.modelOwner,
    );
  }
  get literalToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, AsmDeclarationASTSlotBase + 4),
      this.modelOwner,
    );
  }
  get colonToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, AsmDeclarationASTSlotBase + 5),
      this.modelOwner,
    );
  }
  get outputOperandList(): Iterable<AsmOperandAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, AsmDeclarationASTSlotBase + 6),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get inputOperandList(): Iterable<AsmOperandAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, AsmDeclarationASTSlotBase + 7),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get clobberList(): Iterable<AsmClobberAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, AsmDeclarationASTSlotBase + 8),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get gotoLabelList(): Iterable<AsmGotoLabelAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, AsmDeclarationASTSlotBase + 9),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get rparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, AsmDeclarationASTSlotBase + 10),
      this.modelOwner,
    );
  }
  get semicolonToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, AsmDeclarationASTSlotBase + 11),
      this.modelOwner,
    );
  }
  get literal(): Literal | undefined {
    return objOf(
      cxx.readAST(this.handle, AsmDeclarationASTSlotBase + 12),
      this.modelOwner,
      Literal,
    );
  }
}
/** @category AST Nodes */
export class NamespaceAliasDefinitionAST extends DeclarationAST {
  get namespaceToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, NamespaceAliasDefinitionASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get identifierToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, NamespaceAliasDefinitionASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get equalToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, NamespaceAliasDefinitionASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get nestedNameSpecifier(): NestedNameSpecifierAST | undefined {
    return astOf(
      cxx.readAST(this.handle, NamespaceAliasDefinitionASTSlotBase + 3),
      this.modelOwner,
    );
  }
  get unqualifiedId(): NameIdAST | undefined {
    return astOf(
      cxx.readAST(this.handle, NamespaceAliasDefinitionASTSlotBase + 4),
      this.modelOwner,
    );
  }
  get semicolonToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, NamespaceAliasDefinitionASTSlotBase + 5),
      this.modelOwner,
    );
  }
  get identifier(): Identifier | undefined {
    return nameOf(
      cxx.readAST(this.handle, NamespaceAliasDefinitionASTSlotBase + 6),
      this.modelOwner,
    );
  }
  get symbol(): NamespaceAliasSymbol | undefined {
    return symbolOf(
      cxx.readAST(this.handle, NamespaceAliasDefinitionASTSlotBase + 7),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class UsingDeclarationAST extends DeclarationAST {
  get attributeList(): Iterable<AttributeSpecifierAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, UsingDeclarationASTSlotBase + 0),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get usingToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, UsingDeclarationASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get usingDeclaratorList(): Iterable<UsingDeclaratorAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, UsingDeclarationASTSlotBase + 2),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get semicolonToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, UsingDeclarationASTSlotBase + 3),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class UsingEnumDeclarationAST extends DeclarationAST {
  get usingToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, UsingEnumDeclarationASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get enumTypeSpecifier(): ElaboratedTypeSpecifierAST | undefined {
    return astOf(
      cxx.readAST(this.handle, UsingEnumDeclarationASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get semicolonToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, UsingEnumDeclarationASTSlotBase + 2),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class UsingDirectiveAST extends DeclarationAST {
  get attributeList(): Iterable<AttributeSpecifierAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, UsingDirectiveASTSlotBase + 0),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get usingToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, UsingDirectiveASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get namespaceToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, UsingDirectiveASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get nestedNameSpecifier(): NestedNameSpecifierAST | undefined {
    return astOf(
      cxx.readAST(this.handle, UsingDirectiveASTSlotBase + 3),
      this.modelOwner,
    );
  }
  get unqualifiedId(): NameIdAST | undefined {
    return astOf(
      cxx.readAST(this.handle, UsingDirectiveASTSlotBase + 4),
      this.modelOwner,
    );
  }
  get semicolonToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, UsingDirectiveASTSlotBase + 5),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class StaticAssertDeclarationAST extends DeclarationAST {
  get staticAssertToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, StaticAssertDeclarationASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get lparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, StaticAssertDeclarationASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get expression(): ExpressionAST | undefined {
    return astOf(
      cxx.readAST(this.handle, StaticAssertDeclarationASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get commaToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, StaticAssertDeclarationASTSlotBase + 3),
      this.modelOwner,
    );
  }
  get literalToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, StaticAssertDeclarationASTSlotBase + 4),
      this.modelOwner,
    );
  }
  get literal(): Literal | undefined {
    return objOf(
      cxx.readAST(this.handle, StaticAssertDeclarationASTSlotBase + 5),
      this.modelOwner,
      Literal,
    );
  }
  get rparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, StaticAssertDeclarationASTSlotBase + 6),
      this.modelOwner,
    );
  }
  get semicolonToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, StaticAssertDeclarationASTSlotBase + 7),
      this.modelOwner,
    );
  }
  get value(): boolean | undefined {
    return optionalOf(
      cxx.readASTVal(this.handle, StaticAssertDeclarationASTSlotBase + 8),
      (item: any) => item !== 0,
    );
  }
}
/** @category AST Nodes */
export class ConstevalBlockDeclarationAST extends DeclarationAST {
  get constevalToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, ConstevalBlockDeclarationASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get statement(): CompoundStatementAST | undefined {
    return astOf(
      cxx.readAST(this.handle, ConstevalBlockDeclarationASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get symbol(): LambdaSymbol | undefined {
    return symbolOf(
      cxx.readAST(this.handle, ConstevalBlockDeclarationASTSlotBase + 2),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class AliasDeclarationAST extends DeclarationAST {
  get usingToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, AliasDeclarationASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get identifierToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, AliasDeclarationASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get attributeList(): Iterable<AttributeSpecifierAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, AliasDeclarationASTSlotBase + 2),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get equalToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, AliasDeclarationASTSlotBase + 3),
      this.modelOwner,
    );
  }
  get gnuAttributeList(): Iterable<AttributeSpecifierAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, AliasDeclarationASTSlotBase + 4),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get typeId(): TypeIdAST | undefined {
    return astOf(
      cxx.readAST(this.handle, AliasDeclarationASTSlotBase + 5),
      this.modelOwner,
    );
  }
  get semicolonToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, AliasDeclarationASTSlotBase + 6),
      this.modelOwner,
    );
  }
  get identifier(): Identifier | undefined {
    return nameOf(
      cxx.readAST(this.handle, AliasDeclarationASTSlotBase + 7),
      this.modelOwner,
    );
  }
  get symbol(): TypeAliasSymbol | undefined {
    return symbolOf(
      cxx.readAST(this.handle, AliasDeclarationASTSlotBase + 8),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class OpaqueEnumDeclarationAST extends DeclarationAST {
  get enumToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, OpaqueEnumDeclarationASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get classToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, OpaqueEnumDeclarationASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get attributeList(): Iterable<AttributeSpecifierAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, OpaqueEnumDeclarationASTSlotBase + 2),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get nestedNameSpecifier(): NestedNameSpecifierAST | undefined {
    return astOf(
      cxx.readAST(this.handle, OpaqueEnumDeclarationASTSlotBase + 3),
      this.modelOwner,
    );
  }
  get unqualifiedId(): NameIdAST | undefined {
    return astOf(
      cxx.readAST(this.handle, OpaqueEnumDeclarationASTSlotBase + 4),
      this.modelOwner,
    );
  }
  get colonToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, OpaqueEnumDeclarationASTSlotBase + 5),
      this.modelOwner,
    );
  }
  get typeSpecifierList(): Iterable<SpecifierAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, OpaqueEnumDeclarationASTSlotBase + 6),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get semicolonToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, OpaqueEnumDeclarationASTSlotBase + 7),
      this.modelOwner,
    );
  }
  get symbol(): Symbol | undefined {
    return symbolOf(
      cxx.readAST(this.handle, OpaqueEnumDeclarationASTSlotBase + 8),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class FunctionDefinitionAST extends DeclarationAST {
  get attributeList(): Iterable<AttributeSpecifierAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, FunctionDefinitionASTSlotBase + 0),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get declSpecifierList(): Iterable<SpecifierAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, FunctionDefinitionASTSlotBase + 1),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get declarator(): DeclaratorAST | undefined {
    return astOf(
      cxx.readAST(this.handle, FunctionDefinitionASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get requiresClause(): RequiresClauseAST | undefined {
    return astOf(
      cxx.readAST(this.handle, FunctionDefinitionASTSlotBase + 3),
      this.modelOwner,
    );
  }
  get functionBody(): FunctionBodyAST | undefined {
    return astOf(
      cxx.readAST(this.handle, FunctionDefinitionASTSlotBase + 4),
      this.modelOwner,
    );
  }
  get symbol(): FunctionSymbol | undefined {
    return symbolOf(
      cxx.readAST(this.handle, FunctionDefinitionASTSlotBase + 5),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class TemplateDeclarationAST extends DeclarationAST {
  get templateToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, TemplateDeclarationASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get lessToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, TemplateDeclarationASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get templateParameterList(): Iterable<TemplateParameterAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, TemplateDeclarationASTSlotBase + 2),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get greaterToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, TemplateDeclarationASTSlotBase + 3),
      this.modelOwner,
    );
  }
  get requiresClause(): RequiresClauseAST | undefined {
    return astOf(
      cxx.readAST(this.handle, TemplateDeclarationASTSlotBase + 4),
      this.modelOwner,
    );
  }
  get declaration(): DeclarationAST | undefined {
    return astOf(
      cxx.readAST(this.handle, TemplateDeclarationASTSlotBase + 5),
      this.modelOwner,
    );
  }
  get symbol(): TemplateParametersSymbol | undefined {
    return symbolOf(
      cxx.readAST(this.handle, TemplateDeclarationASTSlotBase + 6),
      this.modelOwner,
    );
  }
  get depth(): number {
    return cxx.readAST(this.handle, TemplateDeclarationASTSlotBase + 7);
  }
}
/** @category AST Nodes */
export class ConceptDefinitionAST extends DeclarationAST {
  get conceptToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, ConceptDefinitionASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get identifierToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, ConceptDefinitionASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get equalToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, ConceptDefinitionASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get expression(): ExpressionAST | undefined {
    return astOf(
      cxx.readAST(this.handle, ConceptDefinitionASTSlotBase + 3),
      this.modelOwner,
    );
  }
  get semicolonToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, ConceptDefinitionASTSlotBase + 4),
      this.modelOwner,
    );
  }
  get identifier(): Identifier | undefined {
    return nameOf(
      cxx.readAST(this.handle, ConceptDefinitionASTSlotBase + 5),
      this.modelOwner,
    );
  }
  get symbol(): ConceptSymbol | undefined {
    return symbolOf(
      cxx.readAST(this.handle, ConceptDefinitionASTSlotBase + 6),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class DeductionGuideAST extends DeclarationAST {
  get attributeList(): Iterable<AttributeSpecifierAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, DeductionGuideASTSlotBase + 0),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get explicitSpecifier(): SpecifierAST | undefined {
    return astOf(
      cxx.readAST(this.handle, DeductionGuideASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get identifierToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, DeductionGuideASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get lparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, DeductionGuideASTSlotBase + 3),
      this.modelOwner,
    );
  }
  get parameterDeclarationClause(): ParameterDeclarationClauseAST | undefined {
    return astOf(
      cxx.readAST(this.handle, DeductionGuideASTSlotBase + 4),
      this.modelOwner,
    );
  }
  get rparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, DeductionGuideASTSlotBase + 5),
      this.modelOwner,
    );
  }
  get arrowToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, DeductionGuideASTSlotBase + 6),
      this.modelOwner,
    );
  }
  get templateId(): SimpleTemplateIdAST | undefined {
    return astOf(
      cxx.readAST(this.handle, DeductionGuideASTSlotBase + 7),
      this.modelOwner,
    );
  }
  get semicolonToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, DeductionGuideASTSlotBase + 8),
      this.modelOwner,
    );
  }
  get identifier(): Identifier | undefined {
    return nameOf(
      cxx.readAST(this.handle, DeductionGuideASTSlotBase + 9),
      this.modelOwner,
    );
  }
  get symbol(): DeductionGuideSymbol | undefined {
    return symbolOf(
      cxx.readAST(this.handle, DeductionGuideASTSlotBase + 10),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class ExplicitInstantiationAST extends DeclarationAST {
  get externToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, ExplicitInstantiationASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get templateToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, ExplicitInstantiationASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get declaration(): DeclarationAST | undefined {
    return astOf(
      cxx.readAST(this.handle, ExplicitInstantiationASTSlotBase + 2),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class ExportDeclarationAST extends DeclarationAST {
  get exportToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, ExportDeclarationASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get declaration(): DeclarationAST | undefined {
    return astOf(
      cxx.readAST(this.handle, ExportDeclarationASTSlotBase + 1),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class ExportCompoundDeclarationAST extends DeclarationAST {
  get exportToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, ExportCompoundDeclarationASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get lbraceToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, ExportCompoundDeclarationASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get declarationList(): Iterable<DeclarationAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, ExportCompoundDeclarationASTSlotBase + 2),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get rbraceToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, ExportCompoundDeclarationASTSlotBase + 3),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class LinkageSpecificationAST extends DeclarationAST {
  get externToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, LinkageSpecificationASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get stringliteralToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, LinkageSpecificationASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get lbraceToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, LinkageSpecificationASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get declarationList(): Iterable<DeclarationAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, LinkageSpecificationASTSlotBase + 3),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get rbraceToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, LinkageSpecificationASTSlotBase + 4),
      this.modelOwner,
    );
  }
  get stringLiteral(): StringLiteral | undefined {
    return objOf(
      cxx.readAST(this.handle, LinkageSpecificationASTSlotBase + 5),
      this.modelOwner,
      StringLiteral,
    );
  }
}
/** @category AST Nodes */
export class NamespaceDefinitionAST extends DeclarationAST {
  get inlineToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, NamespaceDefinitionASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get namespaceToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, NamespaceDefinitionASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get attributeList(): Iterable<AttributeSpecifierAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, NamespaceDefinitionASTSlotBase + 2),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get nestedNamespaceSpecifierList(): Iterable<
    NestedNamespaceSpecifierAST | undefined
  > {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, NamespaceDefinitionASTSlotBase + 3),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get identifierToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, NamespaceDefinitionASTSlotBase + 4),
      this.modelOwner,
    );
  }
  get extraAttributeList(): Iterable<AttributeSpecifierAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, NamespaceDefinitionASTSlotBase + 5),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get lbraceToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, NamespaceDefinitionASTSlotBase + 6),
      this.modelOwner,
    );
  }
  get declarationList(): Iterable<DeclarationAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, NamespaceDefinitionASTSlotBase + 7),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get rbraceToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, NamespaceDefinitionASTSlotBase + 8),
      this.modelOwner,
    );
  }
  get identifier(): Identifier | undefined {
    return nameOf(
      cxx.readAST(this.handle, NamespaceDefinitionASTSlotBase + 9),
      this.modelOwner,
    );
  }
  get symbol(): NamespaceSymbol | undefined {
    return symbolOf(
      cxx.readAST(this.handle, NamespaceDefinitionASTSlotBase + 10),
      this.modelOwner,
    );
  }
  get isInline(): boolean {
    return cxx.readAST(this.handle, NamespaceDefinitionASTSlotBase + 11) !== 0;
  }
}
/** @category AST Nodes */
export class EmptyDeclarationAST extends DeclarationAST {
  get semicolonToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, EmptyDeclarationASTSlotBase + 0),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class AttributeDeclarationAST extends DeclarationAST {
  get attributeList(): Iterable<AttributeSpecifierAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, AttributeDeclarationASTSlotBase + 0),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get semicolonToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, AttributeDeclarationASTSlotBase + 1),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class ModuleImportDeclarationAST extends DeclarationAST {
  get importToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, ModuleImportDeclarationASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get importName(): ImportNameAST | undefined {
    return astOf(
      cxx.readAST(this.handle, ModuleImportDeclarationASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get attributeList(): Iterable<AttributeSpecifierAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, ModuleImportDeclarationASTSlotBase + 2),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get semicolonToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, ModuleImportDeclarationASTSlotBase + 3),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class ParameterDeclarationAST extends DeclarationAST {
  get attributeList(): Iterable<AttributeSpecifierAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, ParameterDeclarationASTSlotBase + 0),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get thisToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, ParameterDeclarationASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get typeSpecifierList(): Iterable<SpecifierAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, ParameterDeclarationASTSlotBase + 2),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get declarator(): DeclaratorAST | undefined {
    return astOf(
      cxx.readAST(this.handle, ParameterDeclarationASTSlotBase + 3),
      this.modelOwner,
    );
  }
  get equalToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, ParameterDeclarationASTSlotBase + 4),
      this.modelOwner,
    );
  }
  get expression(): ExpressionAST | undefined {
    return astOf(
      cxx.readAST(this.handle, ParameterDeclarationASTSlotBase + 5),
      this.modelOwner,
    );
  }
  get type(): Type | undefined {
    return typeOf(
      cxx.readAST(this.handle, ParameterDeclarationASTSlotBase + 6),
      this.modelOwner,
    );
  }
  get identifier(): Identifier | undefined {
    return nameOf(
      cxx.readAST(this.handle, ParameterDeclarationASTSlotBase + 7),
      this.modelOwner,
    );
  }
  get symbol(): ParameterSymbol | undefined {
    return symbolOf(
      cxx.readAST(this.handle, ParameterDeclarationASTSlotBase + 8),
      this.modelOwner,
    );
  }
  get isThisIntroduced(): boolean {
    return cxx.readAST(this.handle, ParameterDeclarationASTSlotBase + 9) !== 0;
  }
  get isPack(): boolean {
    return cxx.readAST(this.handle, ParameterDeclarationASTSlotBase + 10) !== 0;
  }
}
/** @category AST Nodes */
export class AccessDeclarationAST extends DeclarationAST {
  get accessToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, AccessDeclarationASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get colonToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, AccessDeclarationASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get accessSpecifier(): TokenKind {
    return tokenKindNames[
      cxx.readAST(this.handle, AccessDeclarationASTSlotBase + 2)
    ]!;
  }
}
/** @category AST Nodes */
export class ForRangeDeclarationAST extends DeclarationAST {}
/** @category AST Nodes */
export class StructuredBindingDeclarationAST extends DeclarationAST {
  get attributeList(): Iterable<AttributeSpecifierAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, StructuredBindingDeclarationASTSlotBase + 0),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get declSpecifierList(): Iterable<SpecifierAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, StructuredBindingDeclarationASTSlotBase + 1),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get refQualifierToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, StructuredBindingDeclarationASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get lbracketToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, StructuredBindingDeclarationASTSlotBase + 3),
      this.modelOwner,
    );
  }
  get bindingList(): Iterable<NameIdAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, StructuredBindingDeclarationASTSlotBase + 4),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get rbracketToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, StructuredBindingDeclarationASTSlotBase + 5),
      this.modelOwner,
    );
  }
  get initializer(): ExpressionAST | undefined {
    return astOf(
      cxx.readAST(this.handle, StructuredBindingDeclarationASTSlotBase + 6),
      this.modelOwner,
    );
  }
  get semicolonToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, StructuredBindingDeclarationASTSlotBase + 7),
      this.modelOwner,
    );
  }
  get binding(): StructuredBindingInfo {
    return decodeStructuredBindingInfo(
      cxx.readASTVal(this.handle, StructuredBindingDeclarationASTSlotBase + 8),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class AsmOperandAST extends AST {
  get lbracketToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, AsmOperandASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get symbolicNameToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, AsmOperandASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get rbracketToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, AsmOperandASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get constraintLiteralToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, AsmOperandASTSlotBase + 3),
      this.modelOwner,
    );
  }
  get lparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, AsmOperandASTSlotBase + 4),
      this.modelOwner,
    );
  }
  get expression(): ExpressionAST | undefined {
    return astOf(
      cxx.readAST(this.handle, AsmOperandASTSlotBase + 5),
      this.modelOwner,
    );
  }
  get rparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, AsmOperandASTSlotBase + 6),
      this.modelOwner,
    );
  }
  get symbolicName(): Identifier | undefined {
    return nameOf(
      cxx.readAST(this.handle, AsmOperandASTSlotBase + 7),
      this.modelOwner,
    );
  }
  get constraintLiteral(): Literal | undefined {
    return objOf(
      cxx.readAST(this.handle, AsmOperandASTSlotBase + 8),
      this.modelOwner,
      Literal,
    );
  }
}
/** @category AST Nodes */
export class AsmQualifierAST extends AST {
  get qualifierToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, AsmQualifierASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get qualifier(): TokenKind {
    return tokenKindNames[
      cxx.readAST(this.handle, AsmQualifierASTSlotBase + 1)
    ]!;
  }
}
/** @category AST Nodes */
export class AsmClobberAST extends AST {
  get literalToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, AsmClobberASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get literal(): StringLiteral | undefined {
    return objOf(
      cxx.readAST(this.handle, AsmClobberASTSlotBase + 1),
      this.modelOwner,
      StringLiteral,
    );
  }
}
/** @category AST Nodes */
export class AsmGotoLabelAST extends AST {
  get identifierToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, AsmGotoLabelASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get identifier(): Identifier | undefined {
    return nameOf(
      cxx.readAST(this.handle, AsmGotoLabelASTSlotBase + 1),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class SplicerAST extends AST {
  get lbracketToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, SplicerASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get colonToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, SplicerASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get ellipsisToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, SplicerASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get expression(): ExpressionAST | undefined {
    return astOf(
      cxx.readAST(this.handle, SplicerASTSlotBase + 3),
      this.modelOwner,
    );
  }
  get secondColonToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, SplicerASTSlotBase + 4),
      this.modelOwner,
    );
  }
  get rbracketToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, SplicerASTSlotBase + 5),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class GlobalModuleFragmentAST extends AST {
  get moduleToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, GlobalModuleFragmentASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get semicolonToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, GlobalModuleFragmentASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get declarationList(): Iterable<DeclarationAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, GlobalModuleFragmentASTSlotBase + 2),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
}
/** @category AST Nodes */
export class PrivateModuleFragmentAST extends AST {
  get moduleToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, PrivateModuleFragmentASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get colonToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, PrivateModuleFragmentASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get privateToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, PrivateModuleFragmentASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get semicolonToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, PrivateModuleFragmentASTSlotBase + 3),
      this.modelOwner,
    );
  }
  get declarationList(): Iterable<DeclarationAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, PrivateModuleFragmentASTSlotBase + 4),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
}
/** @category AST Nodes */
export class ModuleDeclarationAST extends AST {
  get exportToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, ModuleDeclarationASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get moduleToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, ModuleDeclarationASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get moduleName(): ModuleNameAST | undefined {
    return astOf(
      cxx.readAST(this.handle, ModuleDeclarationASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get modulePartition(): ModulePartitionAST | undefined {
    return astOf(
      cxx.readAST(this.handle, ModuleDeclarationASTSlotBase + 3),
      this.modelOwner,
    );
  }
  get attributeList(): Iterable<AttributeSpecifierAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, ModuleDeclarationASTSlotBase + 4),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get semicolonToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, ModuleDeclarationASTSlotBase + 5),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class ModuleNameAST extends AST {
  get moduleQualifier(): ModuleQualifierAST | undefined {
    return astOf(
      cxx.readAST(this.handle, ModuleNameASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get identifierToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, ModuleNameASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get identifier(): Identifier | undefined {
    return nameOf(
      cxx.readAST(this.handle, ModuleNameASTSlotBase + 2),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class ModuleQualifierAST extends AST {
  get moduleQualifier(): ModuleQualifierAST | undefined {
    return astOf(
      cxx.readAST(this.handle, ModuleQualifierASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get identifierToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, ModuleQualifierASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get dotToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, ModuleQualifierASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get identifier(): Identifier | undefined {
    return nameOf(
      cxx.readAST(this.handle, ModuleQualifierASTSlotBase + 3),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class ModulePartitionAST extends AST {
  get colonToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, ModulePartitionASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get moduleName(): ModuleNameAST | undefined {
    return astOf(
      cxx.readAST(this.handle, ModulePartitionASTSlotBase + 1),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class ImportNameAST extends AST {
  get headerToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, ImportNameASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get modulePartition(): ModulePartitionAST | undefined {
    return astOf(
      cxx.readAST(this.handle, ImportNameASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get moduleName(): ModuleNameAST | undefined {
    return astOf(
      cxx.readAST(this.handle, ImportNameASTSlotBase + 2),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class InitDeclaratorAST extends AST {
  get declarator(): DeclaratorAST | undefined {
    return astOf(
      cxx.readAST(this.handle, InitDeclaratorASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get requiresClause(): RequiresClauseAST | undefined {
    return astOf(
      cxx.readAST(this.handle, InitDeclaratorASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get initializer(): ExpressionAST | undefined {
    return astOf(
      cxx.readAST(this.handle, InitDeclaratorASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get symbol(): Symbol | undefined {
    return symbolOf(
      cxx.readAST(this.handle, InitDeclaratorASTSlotBase + 3),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class DeclaratorAST extends AST {
  get ptrOpList(): Iterable<PtrOperatorAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, DeclaratorASTSlotBase + 0),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get coreDeclarator(): CoreDeclaratorAST | undefined {
    return astOf(
      cxx.readAST(this.handle, DeclaratorASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get declaratorChunkList(): Iterable<DeclaratorChunkAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, DeclaratorASTSlotBase + 2),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
}
/** @category AST Nodes */
export class UsingDeclaratorAST extends AST {
  get typenameToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, UsingDeclaratorASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get nestedNameSpecifier(): NestedNameSpecifierAST | undefined {
    return astOf(
      cxx.readAST(this.handle, UsingDeclaratorASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get unqualifiedId(): UnqualifiedIdAST | undefined {
    return astOf(
      cxx.readAST(this.handle, UsingDeclaratorASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get ellipsisToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, UsingDeclaratorASTSlotBase + 3),
      this.modelOwner,
    );
  }
  get attributeList(): Iterable<AttributeSpecifierAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, UsingDeclaratorASTSlotBase + 4),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get symbol(): UsingDeclarationSymbol | undefined {
    return symbolOf(
      cxx.readAST(this.handle, UsingDeclaratorASTSlotBase + 5),
      this.modelOwner,
    );
  }
  get isPack(): boolean {
    return cxx.readAST(this.handle, UsingDeclaratorASTSlotBase + 6) !== 0;
  }
}
/** @category AST Nodes */
export class EnumeratorAST extends AST {
  get identifierToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, EnumeratorASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get attributeList(): Iterable<AttributeSpecifierAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, EnumeratorASTSlotBase + 1),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get equalToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, EnumeratorASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get expression(): ExpressionAST | undefined {
    return astOf(
      cxx.readAST(this.handle, EnumeratorASTSlotBase + 3),
      this.modelOwner,
    );
  }
  get identifier(): Identifier | undefined {
    return nameOf(
      cxx.readAST(this.handle, EnumeratorASTSlotBase + 4),
      this.modelOwner,
    );
  }
  get symbol(): EnumeratorSymbol | undefined {
    return symbolOf(
      cxx.readAST(this.handle, EnumeratorASTSlotBase + 5),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class TypeIdAST extends AST {
  get typeSpecifierList(): Iterable<SpecifierAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, TypeIdASTSlotBase + 0),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get attributeList(): Iterable<AttributeSpecifierAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, TypeIdASTSlotBase + 1),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get declarator(): DeclaratorAST | undefined {
    return astOf(
      cxx.readAST(this.handle, TypeIdASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get type(): Type | undefined {
    return typeOf(
      cxx.readAST(this.handle, TypeIdASTSlotBase + 3),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class HandlerAST extends AST {
  get catchToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, HandlerASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get lparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, HandlerASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get exceptionDeclaration(): ExceptionDeclarationAST | undefined {
    return astOf(
      cxx.readAST(this.handle, HandlerASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get rparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, HandlerASTSlotBase + 3),
      this.modelOwner,
    );
  }
  get statement(): CompoundStatementAST | undefined {
    return astOf(
      cxx.readAST(this.handle, HandlerASTSlotBase + 4),
      this.modelOwner,
    );
  }
  get symbol(): BlockSymbol | undefined {
    return symbolOf(
      cxx.readAST(this.handle, HandlerASTSlotBase + 5),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class BaseSpecifierAST extends AST {
  get attributeList(): Iterable<AttributeSpecifierAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, BaseSpecifierASTSlotBase + 0),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get virtualOrAccessToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, BaseSpecifierASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get otherVirtualOrAccessToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, BaseSpecifierASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get nestedNameSpecifier(): NestedNameSpecifierAST | undefined {
    return astOf(
      cxx.readAST(this.handle, BaseSpecifierASTSlotBase + 3),
      this.modelOwner,
    );
  }
  get templateToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, BaseSpecifierASTSlotBase + 4),
      this.modelOwner,
    );
  }
  get unqualifiedId(): UnqualifiedIdAST | undefined {
    return astOf(
      cxx.readAST(this.handle, BaseSpecifierASTSlotBase + 5),
      this.modelOwner,
    );
  }
  get ellipsisToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, BaseSpecifierASTSlotBase + 6),
      this.modelOwner,
    );
  }
  get isTemplateIntroduced(): boolean {
    return cxx.readAST(this.handle, BaseSpecifierASTSlotBase + 7) !== 0;
  }
  get isVirtual(): boolean {
    return cxx.readAST(this.handle, BaseSpecifierASTSlotBase + 8) !== 0;
  }
  get isVariadic(): boolean {
    return cxx.readAST(this.handle, BaseSpecifierASTSlotBase + 9) !== 0;
  }
  get accessSpecifier(): TokenKind {
    return tokenKindNames[
      cxx.readAST(this.handle, BaseSpecifierASTSlotBase + 10)
    ]!;
  }
  get symbol(): BaseClassSymbol | undefined {
    return symbolOf(
      cxx.readAST(this.handle, BaseSpecifierASTSlotBase + 11),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class RequiresClauseAST extends AST {
  get requiresToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, RequiresClauseASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get expression(): ExpressionAST | undefined {
    return astOf(
      cxx.readAST(this.handle, RequiresClauseASTSlotBase + 1),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class ParameterDeclarationClauseAST extends AST {
  get parameterDeclarationList(): Iterable<
    ParameterDeclarationAST | undefined
  > {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, ParameterDeclarationClauseASTSlotBase + 0),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get commaToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, ParameterDeclarationClauseASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get ellipsisToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, ParameterDeclarationClauseASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get functionParametersSymbol(): FunctionParametersSymbol | undefined {
    return symbolOf(
      cxx.readAST(this.handle, ParameterDeclarationClauseASTSlotBase + 3),
      this.modelOwner,
    );
  }
  get isVariadic(): boolean {
    return (
      cxx.readAST(this.handle, ParameterDeclarationClauseASTSlotBase + 4) !== 0
    );
  }
}
/** @category AST Nodes */
export class TrailingReturnTypeAST extends AST {
  get minusGreaterToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, TrailingReturnTypeASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get typeId(): TypeIdAST | undefined {
    return astOf(
      cxx.readAST(this.handle, TrailingReturnTypeASTSlotBase + 1),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class LambdaSpecifierAST extends AST {
  get specifierToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, LambdaSpecifierASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get specifier(): TokenKind {
    return tokenKindNames[
      cxx.readAST(this.handle, LambdaSpecifierASTSlotBase + 1)
    ]!;
  }
}
/** @category AST Nodes */
export class TypeConstraintAST extends AST {
  get nestedNameSpecifier(): NestedNameSpecifierAST | undefined {
    return astOf(
      cxx.readAST(this.handle, TypeConstraintASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get identifierToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, TypeConstraintASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get lessToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, TypeConstraintASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get templateArgumentList(): Iterable<TemplateArgumentAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, TypeConstraintASTSlotBase + 3),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get greaterToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, TypeConstraintASTSlotBase + 4),
      this.modelOwner,
    );
  }
  get identifier(): Identifier | undefined {
    return nameOf(
      cxx.readAST(this.handle, TypeConstraintASTSlotBase + 5),
      this.modelOwner,
    );
  }
  get symbol(): ConceptSymbol | undefined {
    return symbolOf(
      cxx.readAST(this.handle, TypeConstraintASTSlotBase + 6),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class AttributeArgumentClauseAST extends AST {
  get lparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, AttributeArgumentClauseASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get expressionList(): Iterable<ExpressionAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, AttributeArgumentClauseASTSlotBase + 1),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get rparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, AttributeArgumentClauseASTSlotBase + 2),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class AttributeAST extends AST {
  get attributeToken(): AttributeTokenAST | undefined {
    return astOf(
      cxx.readAST(this.handle, AttributeASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get attributeArgumentClause(): AttributeArgumentClauseAST | undefined {
    return astOf(
      cxx.readAST(this.handle, AttributeASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get ellipsisToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, AttributeASTSlotBase + 2),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class AttributeUsingPrefixAST extends AST {
  get usingToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, AttributeUsingPrefixASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get attributeNamespaceToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, AttributeUsingPrefixASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get colonToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, AttributeUsingPrefixASTSlotBase + 2),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class NewPlacementAST extends AST {
  get lparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, NewPlacementASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get expressionList(): Iterable<ExpressionAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, NewPlacementASTSlotBase + 1),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get rparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, NewPlacementASTSlotBase + 2),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class NestedNamespaceSpecifierAST extends AST {
  get inlineToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, NestedNamespaceSpecifierASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get identifierToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, NestedNamespaceSpecifierASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get scopeToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, NestedNamespaceSpecifierASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get identifier(): Identifier | undefined {
    return nameOf(
      cxx.readAST(this.handle, NestedNamespaceSpecifierASTSlotBase + 3),
      this.modelOwner,
    );
  }
  get symbol(): NamespaceSymbol | undefined {
    return symbolOf(
      cxx.readAST(this.handle, NestedNamespaceSpecifierASTSlotBase + 4),
      this.modelOwner,
    );
  }
  get isInline(): boolean {
    return (
      cxx.readAST(this.handle, NestedNamespaceSpecifierASTSlotBase + 5) !== 0
    );
  }
}
/** @category AST Nodes */
export class LabeledStatementAST extends StatementAST {
  get identifierToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, LabeledStatementASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get colonToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, LabeledStatementASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get statement(): StatementAST | undefined {
    return astOf(
      cxx.readAST(this.handle, LabeledStatementASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get identifier(): Identifier | undefined {
    return nameOf(
      cxx.readAST(this.handle, LabeledStatementASTSlotBase + 3),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class CaseStatementAST extends StatementAST {
  get caseToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, CaseStatementASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get expression(): ExpressionAST | undefined {
    return astOf(
      cxx.readAST(this.handle, CaseStatementASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get ellipsisToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, CaseStatementASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get upperExpression(): ExpressionAST | undefined {
    return astOf(
      cxx.readAST(this.handle, CaseStatementASTSlotBase + 3),
      this.modelOwner,
    );
  }
  get colonToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, CaseStatementASTSlotBase + 4),
      this.modelOwner,
    );
  }
  get caseValue(): bigint {
    return cxx.readASTBigInt(
      this.handle,
      CaseStatementASTSlotBase + 5,
    ) as bigint;
  }
  get statement(): StatementAST | undefined {
    return astOf(
      cxx.readAST(this.handle, CaseStatementASTSlotBase + 6),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class DefaultStatementAST extends StatementAST {
  get defaultToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, DefaultStatementASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get colonToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, DefaultStatementASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get statement(): StatementAST | undefined {
    return astOf(
      cxx.readAST(this.handle, DefaultStatementASTSlotBase + 2),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class ExpressionStatementAST extends StatementAST {
  get attributeList(): Iterable<AttributeSpecifierAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, ExpressionStatementASTSlotBase + 0),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get expression(): ExpressionAST | undefined {
    return astOf(
      cxx.readAST(this.handle, ExpressionStatementASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get semicolonToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, ExpressionStatementASTSlotBase + 2),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class CompoundStatementAST extends StatementAST {
  get attributeList(): Iterable<AttributeSpecifierAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, CompoundStatementASTSlotBase + 0),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get lbraceToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, CompoundStatementASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get statementList(): Iterable<StatementAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, CompoundStatementASTSlotBase + 2),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get rbraceToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, CompoundStatementASTSlotBase + 3),
      this.modelOwner,
    );
  }
  get symbol(): BlockSymbol | undefined {
    return symbolOf(
      cxx.readAST(this.handle, CompoundStatementASTSlotBase + 4),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class IfStatementAST extends StatementAST {
  get attributeList(): Iterable<AttributeSpecifierAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, IfStatementASTSlotBase + 0),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get ifToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, IfStatementASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get constexprToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, IfStatementASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get lparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, IfStatementASTSlotBase + 3),
      this.modelOwner,
    );
  }
  get initializer(): StatementAST | undefined {
    return astOf(
      cxx.readAST(this.handle, IfStatementASTSlotBase + 4),
      this.modelOwner,
    );
  }
  get condition(): ExpressionAST | undefined {
    return astOf(
      cxx.readAST(this.handle, IfStatementASTSlotBase + 5),
      this.modelOwner,
    );
  }
  get rparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, IfStatementASTSlotBase + 6),
      this.modelOwner,
    );
  }
  get statement(): StatementAST | undefined {
    return astOf(
      cxx.readAST(this.handle, IfStatementASTSlotBase + 7),
      this.modelOwner,
    );
  }
  get elseToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, IfStatementASTSlotBase + 8),
      this.modelOwner,
    );
  }
  get elseStatement(): StatementAST | undefined {
    return astOf(
      cxx.readAST(this.handle, IfStatementASTSlotBase + 9),
      this.modelOwner,
    );
  }
  get symbol(): BlockSymbol | undefined {
    return symbolOf(
      cxx.readAST(this.handle, IfStatementASTSlotBase + 10),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class ConstevalIfStatementAST extends StatementAST {
  get attributeList(): Iterable<AttributeSpecifierAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, ConstevalIfStatementASTSlotBase + 0),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get ifToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, ConstevalIfStatementASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get exclaimToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, ConstevalIfStatementASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get constvalToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, ConstevalIfStatementASTSlotBase + 3),
      this.modelOwner,
    );
  }
  get statement(): StatementAST | undefined {
    return astOf(
      cxx.readAST(this.handle, ConstevalIfStatementASTSlotBase + 4),
      this.modelOwner,
    );
  }
  get elseToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, ConstevalIfStatementASTSlotBase + 5),
      this.modelOwner,
    );
  }
  get elseStatement(): StatementAST | undefined {
    return astOf(
      cxx.readAST(this.handle, ConstevalIfStatementASTSlotBase + 6),
      this.modelOwner,
    );
  }
  get isNot(): boolean {
    return cxx.readAST(this.handle, ConstevalIfStatementASTSlotBase + 7) !== 0;
  }
}
/** @category AST Nodes */
export class SwitchStatementAST extends StatementAST {
  get attributeList(): Iterable<AttributeSpecifierAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, SwitchStatementASTSlotBase + 0),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get switchToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, SwitchStatementASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get lparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, SwitchStatementASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get initializer(): StatementAST | undefined {
    return astOf(
      cxx.readAST(this.handle, SwitchStatementASTSlotBase + 3),
      this.modelOwner,
    );
  }
  get condition(): ExpressionAST | undefined {
    return astOf(
      cxx.readAST(this.handle, SwitchStatementASTSlotBase + 4),
      this.modelOwner,
    );
  }
  get rparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, SwitchStatementASTSlotBase + 5),
      this.modelOwner,
    );
  }
  get statement(): StatementAST | undefined {
    return astOf(
      cxx.readAST(this.handle, SwitchStatementASTSlotBase + 6),
      this.modelOwner,
    );
  }
  get symbol(): BlockSymbol | undefined {
    return symbolOf(
      cxx.readAST(this.handle, SwitchStatementASTSlotBase + 7),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class WhileStatementAST extends StatementAST {
  get attributeList(): Iterable<AttributeSpecifierAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, WhileStatementASTSlotBase + 0),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get whileToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, WhileStatementASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get lparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, WhileStatementASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get condition(): ExpressionAST | undefined {
    return astOf(
      cxx.readAST(this.handle, WhileStatementASTSlotBase + 3),
      this.modelOwner,
    );
  }
  get rparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, WhileStatementASTSlotBase + 4),
      this.modelOwner,
    );
  }
  get statement(): StatementAST | undefined {
    return astOf(
      cxx.readAST(this.handle, WhileStatementASTSlotBase + 5),
      this.modelOwner,
    );
  }
  get symbol(): BlockSymbol | undefined {
    return symbolOf(
      cxx.readAST(this.handle, WhileStatementASTSlotBase + 6),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class DoStatementAST extends StatementAST {
  get attributeList(): Iterable<AttributeSpecifierAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, DoStatementASTSlotBase + 0),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get doToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, DoStatementASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get statement(): StatementAST | undefined {
    return astOf(
      cxx.readAST(this.handle, DoStatementASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get whileToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, DoStatementASTSlotBase + 3),
      this.modelOwner,
    );
  }
  get lparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, DoStatementASTSlotBase + 4),
      this.modelOwner,
    );
  }
  get expression(): ExpressionAST | undefined {
    return astOf(
      cxx.readAST(this.handle, DoStatementASTSlotBase + 5),
      this.modelOwner,
    );
  }
  get rparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, DoStatementASTSlotBase + 6),
      this.modelOwner,
    );
  }
  get semicolonToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, DoStatementASTSlotBase + 7),
      this.modelOwner,
    );
  }
  get symbol(): BlockSymbol | undefined {
    return symbolOf(
      cxx.readAST(this.handle, DoStatementASTSlotBase + 8),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class ForRangeStatementAST extends StatementAST {
  get attributeList(): Iterable<AttributeSpecifierAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, ForRangeStatementASTSlotBase + 0),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get forToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, ForRangeStatementASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get lparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, ForRangeStatementASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get initializer(): StatementAST | undefined {
    return astOf(
      cxx.readAST(this.handle, ForRangeStatementASTSlotBase + 3),
      this.modelOwner,
    );
  }
  get rangeDeclaration(): DeclarationAST | undefined {
    return astOf(
      cxx.readAST(this.handle, ForRangeStatementASTSlotBase + 4),
      this.modelOwner,
    );
  }
  get colonToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, ForRangeStatementASTSlotBase + 5),
      this.modelOwner,
    );
  }
  get rangeInitializer(): ExpressionAST | undefined {
    return astOf(
      cxx.readAST(this.handle, ForRangeStatementASTSlotBase + 6),
      this.modelOwner,
    );
  }
  get rparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, ForRangeStatementASTSlotBase + 7),
      this.modelOwner,
    );
  }
  get statement(): StatementAST | undefined {
    return astOf(
      cxx.readAST(this.handle, ForRangeStatementASTSlotBase + 8),
      this.modelOwner,
    );
  }
  get symbol(): BlockSymbol | undefined {
    return symbolOf(
      cxx.readAST(this.handle, ForRangeStatementASTSlotBase + 9),
      this.modelOwner,
    );
  }
  get range(): ForRangeStatementInfo {
    return decodeForRangeStatementInfo(
      cxx.readASTVal(this.handle, ForRangeStatementASTSlotBase + 10),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class ForStatementAST extends StatementAST {
  get attributeList(): Iterable<AttributeSpecifierAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, ForStatementASTSlotBase + 0),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get forToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, ForStatementASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get lparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, ForStatementASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get initializer(): StatementAST | undefined {
    return astOf(
      cxx.readAST(this.handle, ForStatementASTSlotBase + 3),
      this.modelOwner,
    );
  }
  get condition(): ExpressionAST | undefined {
    return astOf(
      cxx.readAST(this.handle, ForStatementASTSlotBase + 4),
      this.modelOwner,
    );
  }
  get semicolonToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, ForStatementASTSlotBase + 5),
      this.modelOwner,
    );
  }
  get expression(): ExpressionAST | undefined {
    return astOf(
      cxx.readAST(this.handle, ForStatementASTSlotBase + 6),
      this.modelOwner,
    );
  }
  get rparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, ForStatementASTSlotBase + 7),
      this.modelOwner,
    );
  }
  get statement(): StatementAST | undefined {
    return astOf(
      cxx.readAST(this.handle, ForStatementASTSlotBase + 8),
      this.modelOwner,
    );
  }
  get symbol(): BlockSymbol | undefined {
    return symbolOf(
      cxx.readAST(this.handle, ForStatementASTSlotBase + 9),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class BreakStatementAST extends StatementAST {
  get attributeList(): Iterable<AttributeSpecifierAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, BreakStatementASTSlotBase + 0),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get breakToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, BreakStatementASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get semicolonToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, BreakStatementASTSlotBase + 2),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class ContinueStatementAST extends StatementAST {
  get attributeList(): Iterable<AttributeSpecifierAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, ContinueStatementASTSlotBase + 0),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get continueToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, ContinueStatementASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get semicolonToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, ContinueStatementASTSlotBase + 2),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class ReturnStatementAST extends StatementAST {
  get attributeList(): Iterable<AttributeSpecifierAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, ReturnStatementASTSlotBase + 0),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get returnToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, ReturnStatementASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get expression(): ExpressionAST | undefined {
    return astOf(
      cxx.readAST(this.handle, ReturnStatementASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get semicolonToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, ReturnStatementASTSlotBase + 3),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class CoroutineReturnStatementAST extends StatementAST {
  get attributeList(): Iterable<AttributeSpecifierAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, CoroutineReturnStatementASTSlotBase + 0),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get coreturnToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, CoroutineReturnStatementASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get expression(): ExpressionAST | undefined {
    return astOf(
      cxx.readAST(this.handle, CoroutineReturnStatementASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get semicolonToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, CoroutineReturnStatementASTSlotBase + 3),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class GotoStatementAST extends StatementAST {
  get attributeList(): Iterable<AttributeSpecifierAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, GotoStatementASTSlotBase + 0),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get expression(): ExpressionAST | undefined {
    return astOf(
      cxx.readAST(this.handle, GotoStatementASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get gotoToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, GotoStatementASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get starToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, GotoStatementASTSlotBase + 3),
      this.modelOwner,
    );
  }
  get identifierToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, GotoStatementASTSlotBase + 4),
      this.modelOwner,
    );
  }
  get semicolonToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, GotoStatementASTSlotBase + 5),
      this.modelOwner,
    );
  }
  get identifier(): Identifier | undefined {
    return nameOf(
      cxx.readAST(this.handle, GotoStatementASTSlotBase + 6),
      this.modelOwner,
    );
  }
  get isIndirect(): boolean {
    return cxx.readAST(this.handle, GotoStatementASTSlotBase + 7) !== 0;
  }
}
/** @category AST Nodes */
export class DeclarationStatementAST extends StatementAST {
  get declaration(): DeclarationAST | undefined {
    return astOf(
      cxx.readAST(this.handle, DeclarationStatementASTSlotBase + 0),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class TryBlockStatementAST extends StatementAST {
  get attributeList(): Iterable<AttributeSpecifierAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, TryBlockStatementASTSlotBase + 0),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get tryToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, TryBlockStatementASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get statement(): CompoundStatementAST | undefined {
    return astOf(
      cxx.readAST(this.handle, TryBlockStatementASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get handlerList(): Iterable<HandlerAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, TryBlockStatementASTSlotBase + 3),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
}
/** @category AST Nodes */
export class CharLiteralExpressionAST extends ExpressionAST {
  get literalToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, CharLiteralExpressionASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get literal(): CharLiteral | undefined {
    return objOf(
      cxx.readAST(this.handle, CharLiteralExpressionASTSlotBase + 1),
      this.modelOwner,
      CharLiteral,
    );
  }
  get literalOperatorCall(): ExpressionAST | undefined {
    return astOf(
      cxx.readAST(this.handle, CharLiteralExpressionASTSlotBase + 2),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class BoolLiteralExpressionAST extends ExpressionAST {
  get literalToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, BoolLiteralExpressionASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get isTrue(): boolean {
    return cxx.readAST(this.handle, BoolLiteralExpressionASTSlotBase + 1) !== 0;
  }
}
/** @category AST Nodes */
export class IntLiteralExpressionAST extends ExpressionAST {
  get literalToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, IntLiteralExpressionASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get literal(): IntegerLiteral | undefined {
    return objOf(
      cxx.readAST(this.handle, IntLiteralExpressionASTSlotBase + 1),
      this.modelOwner,
      IntegerLiteral,
    );
  }
  get literalOperatorCall(): ExpressionAST | undefined {
    return astOf(
      cxx.readAST(this.handle, IntLiteralExpressionASTSlotBase + 2),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class FloatLiteralExpressionAST extends ExpressionAST {
  get literalToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, FloatLiteralExpressionASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get literal(): FloatLiteral | undefined {
    return objOf(
      cxx.readAST(this.handle, FloatLiteralExpressionASTSlotBase + 1),
      this.modelOwner,
      FloatLiteral,
    );
  }
  get literalOperatorCall(): ExpressionAST | undefined {
    return astOf(
      cxx.readAST(this.handle, FloatLiteralExpressionASTSlotBase + 2),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class NullptrLiteralExpressionAST extends ExpressionAST {
  get literalToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, NullptrLiteralExpressionASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get literal(): TokenKind {
    return tokenKindNames[
      cxx.readAST(this.handle, NullptrLiteralExpressionASTSlotBase + 1)
    ]!;
  }
}
/** @category AST Nodes */
export class StringLiteralExpressionAST extends ExpressionAST {
  get literalToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, StringLiteralExpressionASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get literal(): StringLiteral | undefined {
    return objOf(
      cxx.readAST(this.handle, StringLiteralExpressionASTSlotBase + 1),
      this.modelOwner,
      StringLiteral,
    );
  }
  get encoding(): TokenKind {
    return tokenKindNames[
      cxx.readAST(this.handle, StringLiteralExpressionASTSlotBase + 2)
    ]!;
  }
}
/** @category AST Nodes */
export class UserDefinedStringLiteralExpressionAST extends ExpressionAST {
  get literalToken(): Token | undefined {
    return Token.from(
      cxx.readAST(
        this.handle,
        UserDefinedStringLiteralExpressionASTSlotBase + 0,
      ),
      this.modelOwner,
    );
  }
  get literal(): StringLiteral | undefined {
    return objOf(
      cxx.readAST(
        this.handle,
        UserDefinedStringLiteralExpressionASTSlotBase + 1,
      ),
      this.modelOwner,
      StringLiteral,
    );
  }
  get literalOperatorCall(): ExpressionAST | undefined {
    return astOf(
      cxx.readAST(
        this.handle,
        UserDefinedStringLiteralExpressionASTSlotBase + 2,
      ),
      this.modelOwner,
    );
  }
  get encoding(): TokenKind {
    return tokenKindNames[
      cxx.readAST(
        this.handle,
        UserDefinedStringLiteralExpressionASTSlotBase + 3,
      )
    ]!;
  }
}
/** @category AST Nodes */
export class ObjectLiteralExpressionAST extends ExpressionAST {
  get lparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, ObjectLiteralExpressionASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get typeId(): TypeIdAST | undefined {
    return astOf(
      cxx.readAST(this.handle, ObjectLiteralExpressionASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get rparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, ObjectLiteralExpressionASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get bracedInitList(): BracedInitListAST | undefined {
    return astOf(
      cxx.readAST(this.handle, ObjectLiteralExpressionASTSlotBase + 3),
      this.modelOwner,
    );
  }
  get symbol(): VariableSymbol | undefined {
    return symbolOf(
      cxx.readAST(this.handle, ObjectLiteralExpressionASTSlotBase + 4),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class ThisExpressionAST extends ExpressionAST {
  get thisToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, ThisExpressionASTSlotBase + 0),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class PackIndexExpressionAST extends ExpressionAST {
  get packExpression(): IdExpressionAST | undefined {
    return astOf(
      cxx.readAST(this.handle, PackIndexExpressionASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get ellipsisToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, PackIndexExpressionASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get lbracketToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, PackIndexExpressionASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get indexExpression(): ExpressionAST | undefined {
    return astOf(
      cxx.readAST(this.handle, PackIndexExpressionASTSlotBase + 3),
      this.modelOwner,
    );
  }
  get rbracketToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, PackIndexExpressionASTSlotBase + 4),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class GenericSelectionExpressionAST extends ExpressionAST {
  get genericToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, GenericSelectionExpressionASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get lparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, GenericSelectionExpressionASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get expression(): ExpressionAST | undefined {
    return astOf(
      cxx.readAST(this.handle, GenericSelectionExpressionASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get commaToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, GenericSelectionExpressionASTSlotBase + 3),
      this.modelOwner,
    );
  }
  get genericAssociationList(): Iterable<GenericAssociationAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, GenericSelectionExpressionASTSlotBase + 4),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get rparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, GenericSelectionExpressionASTSlotBase + 5),
      this.modelOwner,
    );
  }
  get matchedAssocIndex(): number {
    return cxx.readAST(this.handle, GenericSelectionExpressionASTSlotBase + 6);
  }
}
/** @category AST Nodes */
export class NestedStatementExpressionAST extends ExpressionAST {
  get lparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, NestedStatementExpressionASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get statement(): CompoundStatementAST | undefined {
    return astOf(
      cxx.readAST(this.handle, NestedStatementExpressionASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get rparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, NestedStatementExpressionASTSlotBase + 2),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class DefaultInitializerExpressionAST extends ExpressionAST {
  get expression(): ExpressionAST | undefined {
    return astOf(
      cxx.readAST(this.handle, DefaultInitializerExpressionASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get context(): DefaultInitializerContext {
    return objAt(
      cxx.readAST(this.handle, DefaultInitializerExpressionASTSlotBase + 1),
      this.modelOwner,
      DefaultInitializerContext,
    );
  }
}
/** @category AST Nodes */
export class NestedExpressionAST extends ExpressionAST {
  get lparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, NestedExpressionASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get expression(): ExpressionAST | undefined {
    return astOf(
      cxx.readAST(this.handle, NestedExpressionASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get rparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, NestedExpressionASTSlotBase + 2),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class IdExpressionAST extends ExpressionAST {
  get nestedNameSpecifier(): NestedNameSpecifierAST | undefined {
    return astOf(
      cxx.readAST(this.handle, IdExpressionASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get templateToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, IdExpressionASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get unqualifiedId(): UnqualifiedIdAST | undefined {
    return astOf(
      cxx.readAST(this.handle, IdExpressionASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get symbol(): Symbol | undefined {
    return symbolOf(
      cxx.readAST(this.handle, IdExpressionASTSlotBase + 3),
      this.modelOwner,
    );
  }
  get isTemplateIntroduced(): boolean {
    return cxx.readAST(this.handle, IdExpressionASTSlotBase + 4) !== 0;
  }
}
/** @category AST Nodes */
export class LambdaExpressionAST extends ExpressionAST {
  get lbracketToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, LambdaExpressionASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get captureDefaultToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, LambdaExpressionASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get captureList(): Iterable<LambdaCaptureAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, LambdaExpressionASTSlotBase + 2),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get rbracketToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, LambdaExpressionASTSlotBase + 3),
      this.modelOwner,
    );
  }
  get lessToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, LambdaExpressionASTSlotBase + 4),
      this.modelOwner,
    );
  }
  get templateParameterList(): Iterable<TemplateParameterAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, LambdaExpressionASTSlotBase + 5),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get greaterToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, LambdaExpressionASTSlotBase + 6),
      this.modelOwner,
    );
  }
  get templateRequiresClause(): RequiresClauseAST | undefined {
    return astOf(
      cxx.readAST(this.handle, LambdaExpressionASTSlotBase + 7),
      this.modelOwner,
    );
  }
  get expressionAttributeList(): Iterable<AttributeSpecifierAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, LambdaExpressionASTSlotBase + 8),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get lparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, LambdaExpressionASTSlotBase + 9),
      this.modelOwner,
    );
  }
  get parameterDeclarationClause(): ParameterDeclarationClauseAST | undefined {
    return astOf(
      cxx.readAST(this.handle, LambdaExpressionASTSlotBase + 10),
      this.modelOwner,
    );
  }
  get rparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, LambdaExpressionASTSlotBase + 11),
      this.modelOwner,
    );
  }
  get gnuAtributeList(): Iterable<AttributeSpecifierAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, LambdaExpressionASTSlotBase + 12),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get lambdaSpecifierList(): Iterable<LambdaSpecifierAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, LambdaExpressionASTSlotBase + 13),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get exceptionSpecifier(): ExceptionSpecifierAST | undefined {
    return astOf(
      cxx.readAST(this.handle, LambdaExpressionASTSlotBase + 14),
      this.modelOwner,
    );
  }
  get attributeList(): Iterable<AttributeSpecifierAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, LambdaExpressionASTSlotBase + 15),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get trailingReturnType(): TrailingReturnTypeAST | undefined {
    return astOf(
      cxx.readAST(this.handle, LambdaExpressionASTSlotBase + 16),
      this.modelOwner,
    );
  }
  get requiresClause(): RequiresClauseAST | undefined {
    return astOf(
      cxx.readAST(this.handle, LambdaExpressionASTSlotBase + 17),
      this.modelOwner,
    );
  }
  get statement(): CompoundStatementAST | undefined {
    return astOf(
      cxx.readAST(this.handle, LambdaExpressionASTSlotBase + 18),
      this.modelOwner,
    );
  }
  get captureDefault(): TokenKind {
    return tokenKindNames[
      cxx.readAST(this.handle, LambdaExpressionASTSlotBase + 19)
    ]!;
  }
  get symbol(): LambdaSymbol | undefined {
    return symbolOf(
      cxx.readAST(this.handle, LambdaExpressionASTSlotBase + 20),
      this.modelOwner,
    );
  }
  get constructorSymbol(): FunctionSymbol | undefined {
    return symbolOf(
      cxx.readAST(this.handle, LambdaExpressionASTSlotBase + 21),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class BlockLiteralExpressionAST extends ExpressionAST {
  get caretToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, BlockLiteralExpressionASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get typeSpecifierList(): Iterable<SpecifierAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, BlockLiteralExpressionASTSlotBase + 1),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get declarator(): DeclaratorAST | undefined {
    return astOf(
      cxx.readAST(this.handle, BlockLiteralExpressionASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get attributeList(): Iterable<AttributeSpecifierAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, BlockLiteralExpressionASTSlotBase + 3),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get statement(): CompoundStatementAST | undefined {
    return astOf(
      cxx.readAST(this.handle, BlockLiteralExpressionASTSlotBase + 4),
      this.modelOwner,
    );
  }
  get symbol(): BlockLiteralSymbol | undefined {
    return symbolOf(
      cxx.readAST(this.handle, BlockLiteralExpressionASTSlotBase + 5),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class FoldExpressionAST extends ExpressionAST {
  get lparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, FoldExpressionASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get leftExpression(): ExpressionAST | undefined {
    return astOf(
      cxx.readAST(this.handle, FoldExpressionASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get opToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, FoldExpressionASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get ellipsisToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, FoldExpressionASTSlotBase + 3),
      this.modelOwner,
    );
  }
  get foldOpToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, FoldExpressionASTSlotBase + 4),
      this.modelOwner,
    );
  }
  get rightExpression(): ExpressionAST | undefined {
    return astOf(
      cxx.readAST(this.handle, FoldExpressionASTSlotBase + 5),
      this.modelOwner,
    );
  }
  get rparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, FoldExpressionASTSlotBase + 6),
      this.modelOwner,
    );
  }
  get op(): TokenKind {
    return tokenKindNames[
      cxx.readAST(this.handle, FoldExpressionASTSlotBase + 7)
    ]!;
  }
  get foldOp(): TokenKind {
    return tokenKindNames[
      cxx.readAST(this.handle, FoldExpressionASTSlotBase + 8)
    ]!;
  }
}
/** @category AST Nodes */
export class RightFoldExpressionAST extends ExpressionAST {
  get lparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, RightFoldExpressionASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get expression(): ExpressionAST | undefined {
    return astOf(
      cxx.readAST(this.handle, RightFoldExpressionASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get opToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, RightFoldExpressionASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get ellipsisToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, RightFoldExpressionASTSlotBase + 3),
      this.modelOwner,
    );
  }
  get rparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, RightFoldExpressionASTSlotBase + 4),
      this.modelOwner,
    );
  }
  get op(): TokenKind {
    return tokenKindNames[
      cxx.readAST(this.handle, RightFoldExpressionASTSlotBase + 5)
    ]!;
  }
}
/** @category AST Nodes */
export class LeftFoldExpressionAST extends ExpressionAST {
  get lparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, LeftFoldExpressionASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get ellipsisToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, LeftFoldExpressionASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get opToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, LeftFoldExpressionASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get expression(): ExpressionAST | undefined {
    return astOf(
      cxx.readAST(this.handle, LeftFoldExpressionASTSlotBase + 3),
      this.modelOwner,
    );
  }
  get rparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, LeftFoldExpressionASTSlotBase + 4),
      this.modelOwner,
    );
  }
  get op(): TokenKind {
    return tokenKindNames[
      cxx.readAST(this.handle, LeftFoldExpressionASTSlotBase + 5)
    ]!;
  }
}
/** @category AST Nodes */
export class RequiresExpressionAST extends ExpressionAST {
  get requiresToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, RequiresExpressionASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get lparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, RequiresExpressionASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get parameterDeclarationClause(): ParameterDeclarationClauseAST | undefined {
    return astOf(
      cxx.readAST(this.handle, RequiresExpressionASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get rparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, RequiresExpressionASTSlotBase + 3),
      this.modelOwner,
    );
  }
  get lbraceToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, RequiresExpressionASTSlotBase + 4),
      this.modelOwner,
    );
  }
  get requirementList(): Iterable<RequirementAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, RequiresExpressionASTSlotBase + 5),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get rbraceToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, RequiresExpressionASTSlotBase + 6),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class VaArgExpressionAST extends ExpressionAST {
  get vaArgToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, VaArgExpressionASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get lparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, VaArgExpressionASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get expression(): ExpressionAST | undefined {
    return astOf(
      cxx.readAST(this.handle, VaArgExpressionASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get commaToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, VaArgExpressionASTSlotBase + 3),
      this.modelOwner,
    );
  }
  get typeId(): TypeIdAST | undefined {
    return astOf(
      cxx.readAST(this.handle, VaArgExpressionASTSlotBase + 4),
      this.modelOwner,
    );
  }
  get rparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, VaArgExpressionASTSlotBase + 5),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class SubscriptExpressionAST extends ExpressionAST {
  get baseExpression(): ExpressionAST | undefined {
    return astOf(
      cxx.readAST(this.handle, SubscriptExpressionASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get lbracketToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, SubscriptExpressionASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get expressionList(): Iterable<ExpressionAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, SubscriptExpressionASTSlotBase + 2),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get rbracketToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, SubscriptExpressionASTSlotBase + 3),
      this.modelOwner,
    );
  }
  get symbol(): FunctionSymbol | undefined {
    return symbolOf(
      cxx.readAST(this.handle, SubscriptExpressionASTSlotBase + 4),
      this.modelOwner,
    );
  }
  get isVirtualDispatch(): boolean {
    return cxx.readAST(this.handle, SubscriptExpressionASTSlotBase + 5) !== 0;
  }
}
/** @category AST Nodes */
export class CallExpressionAST extends ExpressionAST {
  get baseExpression(): ExpressionAST | undefined {
    return astOf(
      cxx.readAST(this.handle, CallExpressionASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get lparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, CallExpressionASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get expressionList(): Iterable<ExpressionAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, CallExpressionASTSlotBase + 2),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get rparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, CallExpressionASTSlotBase + 3),
      this.modelOwner,
    );
  }
  get isVirtualDispatch(): boolean {
    return cxx.readAST(this.handle, CallExpressionASTSlotBase + 4) !== 0;
  }
  get constructorSymbol(): FunctionSymbol | undefined {
    return symbolOf(
      cxx.readAST(this.handle, CallExpressionASTSlotBase + 5),
      this.modelOwner,
    );
  }
  get reflectionScope(): ScopeSymbol | undefined {
    return symbolOf(
      cxx.readAST(this.handle, CallExpressionASTSlotBase + 6),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class TypeConstructionAST extends ExpressionAST {
  get typeSpecifier(): SpecifierAST | undefined {
    return astOf(
      cxx.readAST(this.handle, TypeConstructionASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get lparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, TypeConstructionASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get expressionList(): Iterable<ExpressionAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, TypeConstructionASTSlotBase + 2),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get rparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, TypeConstructionASTSlotBase + 3),
      this.modelOwner,
    );
  }
  get constructorSymbol(): FunctionSymbol | undefined {
    return symbolOf(
      cxx.readAST(this.handle, TypeConstructionASTSlotBase + 4),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class BracedTypeConstructionAST extends ExpressionAST {
  get typeSpecifier(): SpecifierAST | undefined {
    return astOf(
      cxx.readAST(this.handle, BracedTypeConstructionASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get bracedInitList(): BracedInitListAST | undefined {
    return astOf(
      cxx.readAST(this.handle, BracedTypeConstructionASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get constructorSymbol(): FunctionSymbol | undefined {
    return symbolOf(
      cxx.readAST(this.handle, BracedTypeConstructionASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get initialization(): ObjectInitializationInfo {
    return decodeObjectInitializationInfo(
      cxx.readASTVal(this.handle, BracedTypeConstructionASTSlotBase + 3),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class SpliceMemberExpressionAST extends ExpressionAST {
  get baseExpression(): ExpressionAST | undefined {
    return astOf(
      cxx.readAST(this.handle, SpliceMemberExpressionASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get accessToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, SpliceMemberExpressionASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get templateToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, SpliceMemberExpressionASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get splicer(): SplicerAST | undefined {
    return astOf(
      cxx.readAST(this.handle, SpliceMemberExpressionASTSlotBase + 3),
      this.modelOwner,
    );
  }
  get splice(): SpliceExpressionInfo {
    return decodeSpliceExpressionInfo(
      cxx.readASTVal(this.handle, SpliceMemberExpressionASTSlotBase + 4),
      this.modelOwner,
    );
  }
  get symbol(): Symbol | undefined {
    return symbolOf(
      cxx.readAST(this.handle, SpliceMemberExpressionASTSlotBase + 5),
      this.modelOwner,
    );
  }
  get accessOp(): TokenKind {
    return tokenKindNames[
      cxx.readAST(this.handle, SpliceMemberExpressionASTSlotBase + 6)
    ]!;
  }
  get isTemplateIntroduced(): boolean {
    return (
      cxx.readAST(this.handle, SpliceMemberExpressionASTSlotBase + 7) !== 0
    );
  }
}
/** @category AST Nodes */
export class MemberExpressionAST extends ExpressionAST {
  get baseExpression(): ExpressionAST | undefined {
    return astOf(
      cxx.readAST(this.handle, MemberExpressionASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get accessToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, MemberExpressionASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get nestedNameSpecifier(): NestedNameSpecifierAST | undefined {
    return astOf(
      cxx.readAST(this.handle, MemberExpressionASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get templateToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, MemberExpressionASTSlotBase + 3),
      this.modelOwner,
    );
  }
  get unqualifiedId(): UnqualifiedIdAST | undefined {
    return astOf(
      cxx.readAST(this.handle, MemberExpressionASTSlotBase + 4),
      this.modelOwner,
    );
  }
  get symbol(): Symbol | undefined {
    return symbolOf(
      cxx.readAST(this.handle, MemberExpressionASTSlotBase + 5),
      this.modelOwner,
    );
  }
  get accessOp(): TokenKind {
    return tokenKindNames[
      cxx.readAST(this.handle, MemberExpressionASTSlotBase + 6)
    ]!;
  }
  get isTemplateIntroduced(): boolean {
    return cxx.readAST(this.handle, MemberExpressionASTSlotBase + 7) !== 0;
  }
}
/** @category AST Nodes */
export class PostIncrExpressionAST extends ExpressionAST {
  get baseExpression(): ExpressionAST | undefined {
    return astOf(
      cxx.readAST(this.handle, PostIncrExpressionASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get opToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, PostIncrExpressionASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get op(): TokenKind {
    return tokenKindNames[
      cxx.readAST(this.handle, PostIncrExpressionASTSlotBase + 2)
    ]!;
  }
  get symbol(): FunctionSymbol | undefined {
    return symbolOf(
      cxx.readAST(this.handle, PostIncrExpressionASTSlotBase + 3),
      this.modelOwner,
    );
  }
  get isVirtualDispatch(): boolean {
    return cxx.readAST(this.handle, PostIncrExpressionASTSlotBase + 4) !== 0;
  }
}
/** @category AST Nodes */
export class CppCastExpressionAST extends ExpressionAST {
  get castToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, CppCastExpressionASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get lessToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, CppCastExpressionASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get typeId(): TypeIdAST | undefined {
    return astOf(
      cxx.readAST(this.handle, CppCastExpressionASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get greaterToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, CppCastExpressionASTSlotBase + 3),
      this.modelOwner,
    );
  }
  get lparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, CppCastExpressionASTSlotBase + 4),
      this.modelOwner,
    );
  }
  get expression(): ExpressionAST | undefined {
    return astOf(
      cxx.readAST(this.handle, CppCastExpressionASTSlotBase + 5),
      this.modelOwner,
    );
  }
  get rparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, CppCastExpressionASTSlotBase + 6),
      this.modelOwner,
    );
  }
  get castOp(): TokenKind {
    return tokenKindNames[
      cxx.readAST(this.handle, CppCastExpressionASTSlotBase + 7)
    ]!;
  }
}
/** @category AST Nodes */
export class BuiltinBitCastExpressionAST extends ExpressionAST {
  get castToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, BuiltinBitCastExpressionASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get lparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, BuiltinBitCastExpressionASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get typeId(): TypeIdAST | undefined {
    return astOf(
      cxx.readAST(this.handle, BuiltinBitCastExpressionASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get commaToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, BuiltinBitCastExpressionASTSlotBase + 3),
      this.modelOwner,
    );
  }
  get expression(): ExpressionAST | undefined {
    return astOf(
      cxx.readAST(this.handle, BuiltinBitCastExpressionASTSlotBase + 4),
      this.modelOwner,
    );
  }
  get rparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, BuiltinBitCastExpressionASTSlotBase + 5),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class BuiltinConvertVectorExpressionAST extends ExpressionAST {
  get convertVectorToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, BuiltinConvertVectorExpressionASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get lparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, BuiltinConvertVectorExpressionASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get expression(): ExpressionAST | undefined {
    return astOf(
      cxx.readAST(this.handle, BuiltinConvertVectorExpressionASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get commaToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, BuiltinConvertVectorExpressionASTSlotBase + 3),
      this.modelOwner,
    );
  }
  get typeId(): TypeIdAST | undefined {
    return astOf(
      cxx.readAST(this.handle, BuiltinConvertVectorExpressionASTSlotBase + 4),
      this.modelOwner,
    );
  }
  get rparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, BuiltinConvertVectorExpressionASTSlotBase + 5),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class BuiltinOffsetofExpressionAST extends ExpressionAST {
  get offsetofToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, BuiltinOffsetofExpressionASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get lparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, BuiltinOffsetofExpressionASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get typeId(): TypeIdAST | undefined {
    return astOf(
      cxx.readAST(this.handle, BuiltinOffsetofExpressionASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get commaToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, BuiltinOffsetofExpressionASTSlotBase + 3),
      this.modelOwner,
    );
  }
  get identifierToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, BuiltinOffsetofExpressionASTSlotBase + 4),
      this.modelOwner,
    );
  }
  get designatorList(): Iterable<DesignatorAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, BuiltinOffsetofExpressionASTSlotBase + 5),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get rparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, BuiltinOffsetofExpressionASTSlotBase + 6),
      this.modelOwner,
    );
  }
  get identifier(): Identifier | undefined {
    return nameOf(
      cxx.readAST(this.handle, BuiltinOffsetofExpressionASTSlotBase + 7),
      this.modelOwner,
    );
  }
  get symbol(): FieldSymbol | undefined {
    return symbolOf(
      cxx.readAST(this.handle, BuiltinOffsetofExpressionASTSlotBase + 8),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class TypeidExpressionAST extends ExpressionAST {
  get typeidToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, TypeidExpressionASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get lparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, TypeidExpressionASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get expression(): ExpressionAST | undefined {
    return astOf(
      cxx.readAST(this.handle, TypeidExpressionASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get rparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, TypeidExpressionASTSlotBase + 3),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class TypeidOfTypeExpressionAST extends ExpressionAST {
  get typeidToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, TypeidOfTypeExpressionASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get lparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, TypeidOfTypeExpressionASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get typeId(): TypeIdAST | undefined {
    return astOf(
      cxx.readAST(this.handle, TypeidOfTypeExpressionASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get rparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, TypeidOfTypeExpressionASTSlotBase + 3),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class SpliceExpressionAST extends ExpressionAST {
  get splicer(): SplicerAST | undefined {
    return astOf(
      cxx.readAST(this.handle, SpliceExpressionASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get splice(): SpliceExpressionInfo {
    return decodeSpliceExpressionInfo(
      cxx.readASTVal(this.handle, SpliceExpressionASTSlotBase + 1),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class GlobalScopeReflectExpressionAST extends ExpressionAST {
  get caretCaretToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, GlobalScopeReflectExpressionASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get scopeToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, GlobalScopeReflectExpressionASTSlotBase + 1),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class NamespaceReflectExpressionAST extends ExpressionAST {
  get caretCaretToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, NamespaceReflectExpressionASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get identifierToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, NamespaceReflectExpressionASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get identifier(): Identifier | undefined {
    return nameOf(
      cxx.readAST(this.handle, NamespaceReflectExpressionASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get symbol(): NamespaceSymbol | undefined {
    return symbolOf(
      cxx.readAST(this.handle, NamespaceReflectExpressionASTSlotBase + 3),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class TypeIdReflectExpressionAST extends ExpressionAST {
  get caretCaretToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, TypeIdReflectExpressionASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get typeId(): TypeIdAST | undefined {
    return astOf(
      cxx.readAST(this.handle, TypeIdReflectExpressionASTSlotBase + 1),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class ReflectExpressionAST extends ExpressionAST {
  get caretCaretToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, ReflectExpressionASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get expression(): ExpressionAST | undefined {
    return astOf(
      cxx.readAST(this.handle, ReflectExpressionASTSlotBase + 1),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class LabelAddressExpressionAST extends ExpressionAST {
  get ampAmpToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, LabelAddressExpressionASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get identifierToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, LabelAddressExpressionASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get identifier(): Identifier | undefined {
    return nameOf(
      cxx.readAST(this.handle, LabelAddressExpressionASTSlotBase + 2),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class UnaryExpressionAST extends ExpressionAST {
  get opToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, UnaryExpressionASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get expression(): ExpressionAST | undefined {
    return astOf(
      cxx.readAST(this.handle, UnaryExpressionASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get op(): TokenKind {
    return tokenKindNames[
      cxx.readAST(this.handle, UnaryExpressionASTSlotBase + 2)
    ]!;
  }
  get symbol(): FunctionSymbol | undefined {
    return symbolOf(
      cxx.readAST(this.handle, UnaryExpressionASTSlotBase + 3),
      this.modelOwner,
    );
  }
  get isVirtualDispatch(): boolean {
    return cxx.readAST(this.handle, UnaryExpressionASTSlotBase + 4) !== 0;
  }
}
/** @category AST Nodes */
export class AwaitExpressionAST extends ExpressionAST {
  get awaitToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, AwaitExpressionASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get expression(): ExpressionAST | undefined {
    return astOf(
      cxx.readAST(this.handle, AwaitExpressionASTSlotBase + 1),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class SizeofExpressionAST extends ExpressionAST {
  get sizeofToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, SizeofExpressionASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get expression(): ExpressionAST | undefined {
    return astOf(
      cxx.readAST(this.handle, SizeofExpressionASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get value(): bigint | undefined {
    return cxx.readASTVal(this.handle, SizeofExpressionASTSlotBase + 2) as
      bigint | undefined;
  }
}
/** @category AST Nodes */
export class SizeofTypeExpressionAST extends ExpressionAST {
  get sizeofToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, SizeofTypeExpressionASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get lparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, SizeofTypeExpressionASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get typeId(): TypeIdAST | undefined {
    return astOf(
      cxx.readAST(this.handle, SizeofTypeExpressionASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get rparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, SizeofTypeExpressionASTSlotBase + 3),
      this.modelOwner,
    );
  }
  get value(): bigint | undefined {
    return cxx.readASTVal(this.handle, SizeofTypeExpressionASTSlotBase + 4) as
      bigint | undefined;
  }
}
/** @category AST Nodes */
export class SizeofPackExpressionAST extends ExpressionAST {
  get sizeofToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, SizeofPackExpressionASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get ellipsisToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, SizeofPackExpressionASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get lparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, SizeofPackExpressionASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get identifierToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, SizeofPackExpressionASTSlotBase + 3),
      this.modelOwner,
    );
  }
  get rparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, SizeofPackExpressionASTSlotBase + 4),
      this.modelOwner,
    );
  }
  get identifier(): Identifier | undefined {
    return nameOf(
      cxx.readAST(this.handle, SizeofPackExpressionASTSlotBase + 5),
      this.modelOwner,
    );
  }
  get symbol(): Symbol | undefined {
    return symbolOf(
      cxx.readAST(this.handle, SizeofPackExpressionASTSlotBase + 6),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class AlignofTypeExpressionAST extends ExpressionAST {
  get alignofToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, AlignofTypeExpressionASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get lparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, AlignofTypeExpressionASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get typeId(): TypeIdAST | undefined {
    return astOf(
      cxx.readAST(this.handle, AlignofTypeExpressionASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get rparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, AlignofTypeExpressionASTSlotBase + 3),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class AlignofExpressionAST extends ExpressionAST {
  get alignofToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, AlignofExpressionASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get expression(): ExpressionAST | undefined {
    return astOf(
      cxx.readAST(this.handle, AlignofExpressionASTSlotBase + 1),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class NoexceptExpressionAST extends ExpressionAST {
  get noexceptToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, NoexceptExpressionASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get lparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, NoexceptExpressionASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get expression(): ExpressionAST | undefined {
    return astOf(
      cxx.readAST(this.handle, NoexceptExpressionASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get rparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, NoexceptExpressionASTSlotBase + 3),
      this.modelOwner,
    );
  }
  get value(): boolean | undefined {
    return optionalOf(
      cxx.readASTVal(this.handle, NoexceptExpressionASTSlotBase + 4),
      (item: any) => item !== 0,
    );
  }
}
/** @category AST Nodes */
export class NewExpressionAST extends ExpressionAST {
  get scopeToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, NewExpressionASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get newToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, NewExpressionASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get newPlacement(): NewPlacementAST | undefined {
    return astOf(
      cxx.readAST(this.handle, NewExpressionASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get lparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, NewExpressionASTSlotBase + 3),
      this.modelOwner,
    );
  }
  get typeSpecifierList(): Iterable<SpecifierAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, NewExpressionASTSlotBase + 4),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get declarator(): DeclaratorAST | undefined {
    return astOf(
      cxx.readAST(this.handle, NewExpressionASTSlotBase + 5),
      this.modelOwner,
    );
  }
  get rparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, NewExpressionASTSlotBase + 6),
      this.modelOwner,
    );
  }
  get newInitalizer(): NewInitializerAST | undefined {
    return astOf(
      cxx.readAST(this.handle, NewExpressionASTSlotBase + 7),
      this.modelOwner,
    );
  }
  get objectType(): Type | undefined {
    return typeOf(
      cxx.readAST(this.handle, NewExpressionASTSlotBase + 8),
      this.modelOwner,
    );
  }
  get constructorSymbol(): FunctionSymbol | undefined {
    return symbolOf(
      cxx.readAST(this.handle, NewExpressionASTSlotBase + 9),
      this.modelOwner,
    );
  }
  get symbol(): FunctionSymbol | undefined {
    return symbolOf(
      cxx.readAST(this.handle, NewExpressionASTSlotBase + 10),
      this.modelOwner,
    );
  }
  get deallocationFunction(): FunctionSymbol | undefined {
    return symbolOf(
      cxx.readAST(this.handle, NewExpressionASTSlotBase + 11),
      this.modelOwner,
    );
  }
  get arrayCookieRequired(): boolean {
    return cxx.readAST(this.handle, NewExpressionASTSlotBase + 12) !== 0;
  }
  get hasAlignmentArgument(): boolean {
    return cxx.readAST(this.handle, NewExpressionASTSlotBase + 13) !== 0;
  }
}
/** @category AST Nodes */
export class DeleteExpressionAST extends ExpressionAST {
  get scopeToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, DeleteExpressionASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get deleteToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, DeleteExpressionASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get lbracketToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, DeleteExpressionASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get rbracketToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, DeleteExpressionASTSlotBase + 3),
      this.modelOwner,
    );
  }
  get expression(): ExpressionAST | undefined {
    return astOf(
      cxx.readAST(this.handle, DeleteExpressionASTSlotBase + 4),
      this.modelOwner,
    );
  }
  get symbol(): FunctionSymbol | undefined {
    return symbolOf(
      cxx.readAST(this.handle, DeleteExpressionASTSlotBase + 5),
      this.modelOwner,
    );
  }
  get arrayCookieRequired(): boolean {
    return cxx.readAST(this.handle, DeleteExpressionASTSlotBase + 6) !== 0;
  }
}
/** @category AST Nodes */
export class CastExpressionAST extends ExpressionAST {
  get lparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, CastExpressionASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get typeId(): TypeIdAST | undefined {
    return astOf(
      cxx.readAST(this.handle, CastExpressionASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get rparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, CastExpressionASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get expression(): ExpressionAST | undefined {
    return astOf(
      cxx.readAST(this.handle, CastExpressionASTSlotBase + 3),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class ImplicitCastExpressionAST extends ExpressionAST {
  get expression(): ExpressionAST | undefined {
    return astOf(
      cxx.readAST(this.handle, ImplicitCastExpressionASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get castKind(): ImplicitCastKind {
    return implicitCastKindNames[
      cxx.readAST(this.handle, ImplicitCastExpressionASTSlotBase + 1)
    ]!;
  }
  get conversionFunction(): FunctionSymbol | undefined {
    return symbolOf(
      cxx.readAST(this.handle, ImplicitCastExpressionASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get isVirtualDispatch(): boolean {
    return (
      cxx.readAST(this.handle, ImplicitCastExpressionASTSlotBase + 3) !== 0
    );
  }
}
/** @category AST Nodes */
export class ConstExpressionAST extends ExpressionAST {
  get expression(): ExpressionAST | undefined {
    return astOf(
      cxx.readAST(this.handle, ConstExpressionASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get constValue(): ConstValue | undefined {
    return optionalOf(
      cxx.readASTVal(this.handle, ConstExpressionASTSlotBase + 1),
      (item: any) => decodeConstValue(item, this.modelOwner),
    );
  }
  get isDeferredImmediateInvocation(): boolean {
    return cxx.readAST(this.handle, ConstExpressionASTSlotBase + 2) !== 0;
  }
  get evaluationKind(): ConstantEvaluationKind {
    return constantEvaluationKindNames[
      cxx.readAST(this.handle, ConstExpressionASTSlotBase + 3)
    ]!;
  }
  get evaluationScope(): ScopeSymbol | undefined {
    return symbolOf(
      cxx.readAST(this.handle, ConstExpressionASTSlotBase + 4),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class BinaryExpressionAST extends ExpressionAST {
  get leftExpression(): ExpressionAST | undefined {
    return astOf(
      cxx.readAST(this.handle, BinaryExpressionASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get opToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, BinaryExpressionASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get rightExpression(): ExpressionAST | undefined {
    return astOf(
      cxx.readAST(this.handle, BinaryExpressionASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get op(): TokenKind {
    return tokenKindNames[
      cxx.readAST(this.handle, BinaryExpressionASTSlotBase + 3)
    ]!;
  }
  get symbol(): FunctionSymbol | undefined {
    return symbolOf(
      cxx.readAST(this.handle, BinaryExpressionASTSlotBase + 4),
      this.modelOwner,
    );
  }
  get isVirtualDispatch(): boolean {
    return cxx.readAST(this.handle, BinaryExpressionASTSlotBase + 5) !== 0;
  }
}
/** @category AST Nodes */
export class ConditionalExpressionAST extends ExpressionAST {
  get condition(): ExpressionAST | undefined {
    return astOf(
      cxx.readAST(this.handle, ConditionalExpressionASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get questionToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, ConditionalExpressionASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get iftrueExpression(): ExpressionAST | undefined {
    return astOf(
      cxx.readAST(this.handle, ConditionalExpressionASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get colonToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, ConditionalExpressionASTSlotBase + 3),
      this.modelOwner,
    );
  }
  get iffalseExpression(): ExpressionAST | undefined {
    return astOf(
      cxx.readAST(this.handle, ConditionalExpressionASTSlotBase + 4),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class YieldExpressionAST extends ExpressionAST {
  get yieldToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, YieldExpressionASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get expression(): ExpressionAST | undefined {
    return astOf(
      cxx.readAST(this.handle, YieldExpressionASTSlotBase + 1),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class ThrowExpressionAST extends ExpressionAST {
  get throwToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, ThrowExpressionASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get expression(): ExpressionAST | undefined {
    return astOf(
      cxx.readAST(this.handle, ThrowExpressionASTSlotBase + 1),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class AssignmentExpressionAST extends ExpressionAST {
  get leftExpression(): ExpressionAST | undefined {
    return astOf(
      cxx.readAST(this.handle, AssignmentExpressionASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get opToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, AssignmentExpressionASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get rightExpression(): ExpressionAST | undefined {
    return astOf(
      cxx.readAST(this.handle, AssignmentExpressionASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get op(): TokenKind {
    return tokenKindNames[
      cxx.readAST(this.handle, AssignmentExpressionASTSlotBase + 3)
    ]!;
  }
  get symbol(): FunctionSymbol | undefined {
    return symbolOf(
      cxx.readAST(this.handle, AssignmentExpressionASTSlotBase + 4),
      this.modelOwner,
    );
  }
  get isVirtualDispatch(): boolean {
    return cxx.readAST(this.handle, AssignmentExpressionASTSlotBase + 5) !== 0;
  }
}
/** @category AST Nodes */
export class TargetExpressionAST extends ExpressionAST {}
/** @category AST Nodes */
export class RightExpressionAST extends ExpressionAST {}
/** @category AST Nodes */
export class CompoundAssignmentExpressionAST extends ExpressionAST {
  get targetExpression(): ExpressionAST | undefined {
    return astOf(
      cxx.readAST(this.handle, CompoundAssignmentExpressionASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get opToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, CompoundAssignmentExpressionASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get leftExpression(): ExpressionAST | undefined {
    return astOf(
      cxx.readAST(this.handle, CompoundAssignmentExpressionASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get rightExpression(): ExpressionAST | undefined {
    return astOf(
      cxx.readAST(this.handle, CompoundAssignmentExpressionASTSlotBase + 3),
      this.modelOwner,
    );
  }
  get adjustExpression(): ExpressionAST | undefined {
    return astOf(
      cxx.readAST(this.handle, CompoundAssignmentExpressionASTSlotBase + 4),
      this.modelOwner,
    );
  }
  get op(): TokenKind {
    return tokenKindNames[
      cxx.readAST(this.handle, CompoundAssignmentExpressionASTSlotBase + 5)
    ]!;
  }
  get symbol(): FunctionSymbol | undefined {
    return symbolOf(
      cxx.readAST(this.handle, CompoundAssignmentExpressionASTSlotBase + 6),
      this.modelOwner,
    );
  }
  get isVirtualDispatch(): boolean {
    return (
      cxx.readAST(this.handle, CompoundAssignmentExpressionASTSlotBase + 7) !==
      0
    );
  }
}
/** @category AST Nodes */
export class PackExpansionExpressionAST extends ExpressionAST {
  get expression(): ExpressionAST | undefined {
    return astOf(
      cxx.readAST(this.handle, PackExpansionExpressionASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get ellipsisToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, PackExpansionExpressionASTSlotBase + 1),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class DesignatedInitializerClauseAST extends ExpressionAST {
  get designatorList(): Iterable<DesignatorAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, DesignatedInitializerClauseASTSlotBase + 0),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get initializer(): ExpressionAST | undefined {
    return astOf(
      cxx.readAST(this.handle, DesignatedInitializerClauseASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get constructorSymbol(): FunctionSymbol | undefined {
    return symbolOf(
      cxx.readAST(this.handle, DesignatedInitializerClauseASTSlotBase + 2),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class TypeTraitExpressionAST extends ExpressionAST {
  get typeTraitToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, TypeTraitExpressionASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get lparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, TypeTraitExpressionASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get typeIdList(): Iterable<TypeIdAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, TypeTraitExpressionASTSlotBase + 2),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get rparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, TypeTraitExpressionASTSlotBase + 3),
      this.modelOwner,
    );
  }
  get typeTrait(): BuiltinTypeTraitKind {
    return builtinTypeTraitKindNames[
      cxx.readAST(this.handle, TypeTraitExpressionASTSlotBase + 4)
    ]!;
  }
  get value(): bigint | undefined {
    return cxx.readASTVal(this.handle, TypeTraitExpressionASTSlotBase + 5) as
      bigint | undefined;
  }
}
/** @category AST Nodes */
export class ConditionExpressionAST extends ExpressionAST {
  get attributeList(): Iterable<AttributeSpecifierAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, ConditionExpressionASTSlotBase + 0),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get declSpecifierList(): Iterable<SpecifierAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, ConditionExpressionASTSlotBase + 1),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get declarator(): DeclaratorAST | undefined {
    return astOf(
      cxx.readAST(this.handle, ConditionExpressionASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get initializer(): ExpressionAST | undefined {
    return astOf(
      cxx.readAST(this.handle, ConditionExpressionASTSlotBase + 3),
      this.modelOwner,
    );
  }
  get symbol(): VariableSymbol | undefined {
    return symbolOf(
      cxx.readAST(this.handle, ConditionExpressionASTSlotBase + 4),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class EqualInitializerAST extends ExpressionAST {
  get equalToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, EqualInitializerASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get expression(): ExpressionAST | undefined {
    return astOf(
      cxx.readAST(this.handle, EqualInitializerASTSlotBase + 1),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class BracedInitListAST extends ExpressionAST {
  get lbraceToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, BracedInitListASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get expressionList(): Iterable<ExpressionAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, BracedInitListASTSlotBase + 1),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get commaToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, BracedInitListASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get rbraceToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, BracedInitListASTSlotBase + 3),
      this.modelOwner,
    );
  }
  get implicitElement(): VariableSymbol | undefined {
    return symbolOf(
      cxx.readAST(this.handle, BracedInitListASTSlotBase + 4),
      this.modelOwner,
    );
  }
  get initialization(): InitializerInfo {
    return decodeInitializerInfo(
      cxx.readASTVal(this.handle, BracedInitListASTSlotBase + 5),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class ParenInitializerAST extends ExpressionAST {
  get lparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, ParenInitializerASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get expressionList(): Iterable<ExpressionAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, ParenInitializerASTSlotBase + 1),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get rparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, ParenInitializerASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get initialization(): InitializerInfo {
    return decodeInitializerInfo(
      cxx.readASTVal(this.handle, ParenInitializerASTSlotBase + 3),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class ThreeWayComparisonExpressionAST extends ExpressionAST {
  get comparison(): BinaryExpressionAST | undefined {
    return astOf(
      cxx.readAST(this.handle, ThreeWayComparisonExpressionASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get lessResult(): Symbol | undefined {
    return symbolOf(
      cxx.readAST(this.handle, ThreeWayComparisonExpressionASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get equalResult(): Symbol | undefined {
    return symbolOf(
      cxx.readAST(this.handle, ThreeWayComparisonExpressionASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get greaterResult(): Symbol | undefined {
    return symbolOf(
      cxx.readAST(this.handle, ThreeWayComparisonExpressionASTSlotBase + 3),
      this.modelOwner,
    );
  }
  get unorderedResult(): Symbol | undefined {
    return symbolOf(
      cxx.readAST(this.handle, ThreeWayComparisonExpressionASTSlotBase + 4),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class DefaultGenericAssociationAST extends GenericAssociationAST {
  get defaultToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, DefaultGenericAssociationASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get colonToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, DefaultGenericAssociationASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get expression(): ExpressionAST | undefined {
    return astOf(
      cxx.readAST(this.handle, DefaultGenericAssociationASTSlotBase + 2),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class TypeGenericAssociationAST extends GenericAssociationAST {
  get typeId(): TypeIdAST | undefined {
    return astOf(
      cxx.readAST(this.handle, TypeGenericAssociationASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get colonToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, TypeGenericAssociationASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get expression(): ExpressionAST | undefined {
    return astOf(
      cxx.readAST(this.handle, TypeGenericAssociationASTSlotBase + 2),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class DotDesignatorAST extends DesignatorAST {
  get dotToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, DotDesignatorASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get identifierToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, DotDesignatorASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get identifier(): Identifier | undefined {
    return nameOf(
      cxx.readAST(this.handle, DotDesignatorASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get symbol(): FieldSymbol | undefined {
    return symbolOf(
      cxx.readAST(this.handle, DotDesignatorASTSlotBase + 3),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class SubscriptDesignatorAST extends DesignatorAST {
  get lbracketToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, SubscriptDesignatorASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get expression(): ExpressionAST | undefined {
    return astOf(
      cxx.readAST(this.handle, SubscriptDesignatorASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get ellipsisToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, SubscriptDesignatorASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get upperExpression(): ExpressionAST | undefined {
    return astOf(
      cxx.readAST(this.handle, SubscriptDesignatorASTSlotBase + 3),
      this.modelOwner,
    );
  }
  get rbracketToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, SubscriptDesignatorASTSlotBase + 4),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class TemplateTypeParameterAST extends TemplateParameterAST {
  get templateToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, TemplateTypeParameterASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get lessToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, TemplateTypeParameterASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get templateParameterList(): Iterable<TemplateParameterAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, TemplateTypeParameterASTSlotBase + 2),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get greaterToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, TemplateTypeParameterASTSlotBase + 3),
      this.modelOwner,
    );
  }
  get requiresClause(): RequiresClauseAST | undefined {
    return astOf(
      cxx.readAST(this.handle, TemplateTypeParameterASTSlotBase + 4),
      this.modelOwner,
    );
  }
  get classKeyToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, TemplateTypeParameterASTSlotBase + 5),
      this.modelOwner,
    );
  }
  get ellipsisToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, TemplateTypeParameterASTSlotBase + 6),
      this.modelOwner,
    );
  }
  get identifierToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, TemplateTypeParameterASTSlotBase + 7),
      this.modelOwner,
    );
  }
  get equalToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, TemplateTypeParameterASTSlotBase + 8),
      this.modelOwner,
    );
  }
  get idExpression(): IdExpressionAST | undefined {
    return astOf(
      cxx.readAST(this.handle, TemplateTypeParameterASTSlotBase + 9),
      this.modelOwner,
    );
  }
  get identifier(): Identifier | undefined {
    return nameOf(
      cxx.readAST(this.handle, TemplateTypeParameterASTSlotBase + 10),
      this.modelOwner,
    );
  }
  get isPack(): boolean {
    return (
      cxx.readAST(this.handle, TemplateTypeParameterASTSlotBase + 11) !== 0
    );
  }
}
/** @category AST Nodes */
export class NonTypeTemplateParameterAST extends TemplateParameterAST {
  get declaration(): ParameterDeclarationAST | undefined {
    return astOf(
      cxx.readAST(this.handle, NonTypeTemplateParameterASTSlotBase + 0),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class TypenameTypeParameterAST extends TemplateParameterAST {
  get classKeyToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, TypenameTypeParameterASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get ellipsisToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, TypenameTypeParameterASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get identifierToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, TypenameTypeParameterASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get equalToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, TypenameTypeParameterASTSlotBase + 3),
      this.modelOwner,
    );
  }
  get typeId(): TypeIdAST | undefined {
    return astOf(
      cxx.readAST(this.handle, TypenameTypeParameterASTSlotBase + 4),
      this.modelOwner,
    );
  }
  get identifier(): Identifier | undefined {
    return nameOf(
      cxx.readAST(this.handle, TypenameTypeParameterASTSlotBase + 5),
      this.modelOwner,
    );
  }
  get isPack(): boolean {
    return cxx.readAST(this.handle, TypenameTypeParameterASTSlotBase + 6) !== 0;
  }
  get isSynthesized(): boolean {
    return cxx.readAST(this.handle, TypenameTypeParameterASTSlotBase + 7) !== 0;
  }
}
/** @category AST Nodes */
export class ConstraintTypeParameterAST extends TemplateParameterAST {
  get typeConstraint(): TypeConstraintAST | undefined {
    return astOf(
      cxx.readAST(this.handle, ConstraintTypeParameterASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get ellipsisToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, ConstraintTypeParameterASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get identifierToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, ConstraintTypeParameterASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get equalToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, ConstraintTypeParameterASTSlotBase + 3),
      this.modelOwner,
    );
  }
  get typeId(): TypeIdAST | undefined {
    return astOf(
      cxx.readAST(this.handle, ConstraintTypeParameterASTSlotBase + 4),
      this.modelOwner,
    );
  }
  get identifier(): Identifier | undefined {
    return nameOf(
      cxx.readAST(this.handle, ConstraintTypeParameterASTSlotBase + 5),
      this.modelOwner,
    );
  }
  get isSynthesized(): boolean {
    return (
      cxx.readAST(this.handle, ConstraintTypeParameterASTSlotBase + 6) !== 0
    );
  }
}
/** @category AST Nodes */
export class TypedefSpecifierAST extends SpecifierAST {
  get typedefToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, TypedefSpecifierASTSlotBase + 0),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class FriendSpecifierAST extends SpecifierAST {
  get friendToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, FriendSpecifierASTSlotBase + 0),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class ConstevalSpecifierAST extends SpecifierAST {
  get constevalToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, ConstevalSpecifierASTSlotBase + 0),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class ConstinitSpecifierAST extends SpecifierAST {
  get constinitToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, ConstinitSpecifierASTSlotBase + 0),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class ConstexprSpecifierAST extends SpecifierAST {
  get constexprToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, ConstexprSpecifierASTSlotBase + 0),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class InlineSpecifierAST extends SpecifierAST {
  get inlineToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, InlineSpecifierASTSlotBase + 0),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class NoreturnSpecifierAST extends SpecifierAST {
  get noreturnToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, NoreturnSpecifierASTSlotBase + 0),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class StaticSpecifierAST extends SpecifierAST {
  get staticToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, StaticSpecifierASTSlotBase + 0),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class ExternSpecifierAST extends SpecifierAST {
  get externToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, ExternSpecifierASTSlotBase + 0),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class RegisterSpecifierAST extends SpecifierAST {
  get registerToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, RegisterSpecifierASTSlotBase + 0),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class ThreadLocalSpecifierAST extends SpecifierAST {
  get threadLocalToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, ThreadLocalSpecifierASTSlotBase + 0),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class ThreadSpecifierAST extends SpecifierAST {
  get threadToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, ThreadSpecifierASTSlotBase + 0),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class MutableSpecifierAST extends SpecifierAST {
  get mutableToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, MutableSpecifierASTSlotBase + 0),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class VirtualSpecifierAST extends SpecifierAST {
  get virtualToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, VirtualSpecifierASTSlotBase + 0),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class ExplicitSpecifierAST extends SpecifierAST {
  get explicitToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, ExplicitSpecifierASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get lparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, ExplicitSpecifierASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get expression(): ExpressionAST | undefined {
    return astOf(
      cxx.readAST(this.handle, ExplicitSpecifierASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get rparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, ExplicitSpecifierASTSlotBase + 3),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class AutoTypeSpecifierAST extends SpecifierAST {
  get autoToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, AutoTypeSpecifierASTSlotBase + 0),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class VoidTypeSpecifierAST extends SpecifierAST {
  get voidToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, VoidTypeSpecifierASTSlotBase + 0),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class SizeTypeSpecifierAST extends SpecifierAST {
  get specifierToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, SizeTypeSpecifierASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get specifier(): TokenKind {
    return tokenKindNames[
      cxx.readAST(this.handle, SizeTypeSpecifierASTSlotBase + 1)
    ]!;
  }
}
/** @category AST Nodes */
export class SignTypeSpecifierAST extends SpecifierAST {
  get specifierToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, SignTypeSpecifierASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get specifier(): TokenKind {
    return tokenKindNames[
      cxx.readAST(this.handle, SignTypeSpecifierASTSlotBase + 1)
    ]!;
  }
}
/** @category AST Nodes */
export class BuiltinTypeSpecifierAST extends SpecifierAST {
  get specifierToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, BuiltinTypeSpecifierASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get specifier(): TokenKind {
    return tokenKindNames[
      cxx.readAST(this.handle, BuiltinTypeSpecifierASTSlotBase + 1)
    ]!;
  }
}
/** @category AST Nodes */
export class UnaryBuiltinTypeSpecifierAST extends SpecifierAST {
  get builtinToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, UnaryBuiltinTypeSpecifierASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get lparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, UnaryBuiltinTypeSpecifierASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get typeId(): TypeIdAST | undefined {
    return astOf(
      cxx.readAST(this.handle, UnaryBuiltinTypeSpecifierASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get rparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, UnaryBuiltinTypeSpecifierASTSlotBase + 3),
      this.modelOwner,
    );
  }
  get builtinKind(): UnaryBuiltinTypeKind {
    return unaryBuiltinTypeKindNames[
      cxx.readAST(this.handle, UnaryBuiltinTypeSpecifierASTSlotBase + 4)
    ]!;
  }
}
/** @category AST Nodes */
export class BinaryBuiltinTypeSpecifierAST extends SpecifierAST {
  get builtinToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, BinaryBuiltinTypeSpecifierASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get lparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, BinaryBuiltinTypeSpecifierASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get leftTypeId(): TypeIdAST | undefined {
    return astOf(
      cxx.readAST(this.handle, BinaryBuiltinTypeSpecifierASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get commaToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, BinaryBuiltinTypeSpecifierASTSlotBase + 3),
      this.modelOwner,
    );
  }
  get rightTypeId(): TypeIdAST | undefined {
    return astOf(
      cxx.readAST(this.handle, BinaryBuiltinTypeSpecifierASTSlotBase + 4),
      this.modelOwner,
    );
  }
  get rparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, BinaryBuiltinTypeSpecifierASTSlotBase + 5),
      this.modelOwner,
    );
  }
  get builtinKind(): BinaryBuiltinTypeKind {
    return binaryBuiltinTypeKindNames[
      cxx.readAST(this.handle, BinaryBuiltinTypeSpecifierASTSlotBase + 6)
    ]!;
  }
}
/** @category AST Nodes */
export class IntegralTypeSpecifierAST extends SpecifierAST {
  get specifierToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, IntegralTypeSpecifierASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get specifier(): TokenKind {
    return tokenKindNames[
      cxx.readAST(this.handle, IntegralTypeSpecifierASTSlotBase + 1)
    ]!;
  }
}
/** @category AST Nodes */
export class FloatingPointTypeSpecifierAST extends SpecifierAST {
  get specifierToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, FloatingPointTypeSpecifierASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get specifier(): TokenKind {
    return tokenKindNames[
      cxx.readAST(this.handle, FloatingPointTypeSpecifierASTSlotBase + 1)
    ]!;
  }
}
/** @category AST Nodes */
export class ComplexTypeSpecifierAST extends SpecifierAST {
  get complexToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, ComplexTypeSpecifierASTSlotBase + 0),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class NamedTypeSpecifierAST extends SpecifierAST {
  get nestedNameSpecifier(): NestedNameSpecifierAST | undefined {
    return astOf(
      cxx.readAST(this.handle, NamedTypeSpecifierASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get templateToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, NamedTypeSpecifierASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get unqualifiedId(): UnqualifiedIdAST | undefined {
    return astOf(
      cxx.readAST(this.handle, NamedTypeSpecifierASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get isTemplateIntroduced(): boolean {
    return cxx.readAST(this.handle, NamedTypeSpecifierASTSlotBase + 3) !== 0;
  }
  get symbol(): Symbol | undefined {
    return symbolOf(
      cxx.readAST(this.handle, NamedTypeSpecifierASTSlotBase + 4),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class AtomicTypeSpecifierAST extends SpecifierAST {
  get atomicToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, AtomicTypeSpecifierASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get lparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, AtomicTypeSpecifierASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get typeId(): TypeIdAST | undefined {
    return astOf(
      cxx.readAST(this.handle, AtomicTypeSpecifierASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get rparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, AtomicTypeSpecifierASTSlotBase + 3),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class BitIntTypeSpecifierAST extends SpecifierAST {
  get bitintToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, BitIntTypeSpecifierASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get lparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, BitIntTypeSpecifierASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get sizeExpression(): ExpressionAST | undefined {
    return astOf(
      cxx.readAST(this.handle, BitIntTypeSpecifierASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get rparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, BitIntTypeSpecifierASTSlotBase + 3),
      this.modelOwner,
    );
  }
  get bitCount(): number {
    return cxx.readAST(this.handle, BitIntTypeSpecifierASTSlotBase + 4);
  }
}
/** @category AST Nodes */
export class UnderlyingTypeSpecifierAST extends SpecifierAST {
  get underlyingTypeToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, UnderlyingTypeSpecifierASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get lparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, UnderlyingTypeSpecifierASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get typeId(): TypeIdAST | undefined {
    return astOf(
      cxx.readAST(this.handle, UnderlyingTypeSpecifierASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get rparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, UnderlyingTypeSpecifierASTSlotBase + 3),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class PackIndexTypeSpecifierAST extends SpecifierAST {
  get packSpecifier(): NamedTypeSpecifierAST | undefined {
    return astOf(
      cxx.readAST(this.handle, PackIndexTypeSpecifierASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get ellipsisToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, PackIndexTypeSpecifierASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get lbracketToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, PackIndexTypeSpecifierASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get indexExpression(): ExpressionAST | undefined {
    return astOf(
      cxx.readAST(this.handle, PackIndexTypeSpecifierASTSlotBase + 3),
      this.modelOwner,
    );
  }
  get rbracketToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, PackIndexTypeSpecifierASTSlotBase + 4),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class ElaboratedTypeSpecifierAST extends SpecifierAST {
  get classToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, ElaboratedTypeSpecifierASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get attributeList(): Iterable<AttributeSpecifierAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, ElaboratedTypeSpecifierASTSlotBase + 1),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get nestedNameSpecifier(): NestedNameSpecifierAST | undefined {
    return astOf(
      cxx.readAST(this.handle, ElaboratedTypeSpecifierASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get templateToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, ElaboratedTypeSpecifierASTSlotBase + 3),
      this.modelOwner,
    );
  }
  get unqualifiedId(): UnqualifiedIdAST | undefined {
    return astOf(
      cxx.readAST(this.handle, ElaboratedTypeSpecifierASTSlotBase + 4),
      this.modelOwner,
    );
  }
  get classKey(): TokenKind {
    return tokenKindNames[
      cxx.readAST(this.handle, ElaboratedTypeSpecifierASTSlotBase + 5)
    ]!;
  }
  get isTemplateIntroduced(): boolean {
    return (
      cxx.readAST(this.handle, ElaboratedTypeSpecifierASTSlotBase + 6) !== 0
    );
  }
  get symbol(): Symbol | undefined {
    return symbolOf(
      cxx.readAST(this.handle, ElaboratedTypeSpecifierASTSlotBase + 7),
      this.modelOwner,
    );
  }
  get declaredSymbol(): ClassSymbol | undefined {
    return symbolOf(
      cxx.readAST(this.handle, ElaboratedTypeSpecifierASTSlotBase + 8),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class DecltypeAutoSpecifierAST extends SpecifierAST {
  get decltypeToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, DecltypeAutoSpecifierASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get lparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, DecltypeAutoSpecifierASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get autoToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, DecltypeAutoSpecifierASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get rparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, DecltypeAutoSpecifierASTSlotBase + 3),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class DecltypeSpecifierAST extends SpecifierAST {
  get decltypeToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, DecltypeSpecifierASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get lparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, DecltypeSpecifierASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get expression(): ExpressionAST | undefined {
    return astOf(
      cxx.readAST(this.handle, DecltypeSpecifierASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get rparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, DecltypeSpecifierASTSlotBase + 3),
      this.modelOwner,
    );
  }
  get type(): Type | undefined {
    return typeOf(
      cxx.readAST(this.handle, DecltypeSpecifierASTSlotBase + 4),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class PlaceholderTypeSpecifierAST extends SpecifierAST {
  get typeConstraint(): TypeConstraintAST | undefined {
    return astOf(
      cxx.readAST(this.handle, PlaceholderTypeSpecifierASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get specifier(): SpecifierAST | undefined {
    return astOf(
      cxx.readAST(this.handle, PlaceholderTypeSpecifierASTSlotBase + 1),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class ConstQualifierAST extends SpecifierAST {
  get constToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, ConstQualifierASTSlotBase + 0),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class VolatileQualifierAST extends SpecifierAST {
  get volatileToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, VolatileQualifierASTSlotBase + 0),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class AtomicQualifierAST extends SpecifierAST {
  get atomicToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, AtomicQualifierASTSlotBase + 0),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class RestrictQualifierAST extends SpecifierAST {
  get restrictToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, RestrictQualifierASTSlotBase + 0),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class NullabilityQualifierAST extends SpecifierAST {
  get nullabilityToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, NullabilityQualifierASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get nullability(): TokenKind {
    return tokenKindNames[
      cxx.readAST(this.handle, NullabilityQualifierASTSlotBase + 1)
    ]!;
  }
}
/** @category AST Nodes */
export class OpaqueEnumSpecifierAST extends SpecifierAST {
  get declaration(): OpaqueEnumDeclarationAST | undefined {
    return astOf(
      cxx.readAST(this.handle, OpaqueEnumSpecifierASTSlotBase + 0),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class EnumSpecifierAST extends SpecifierAST {
  get enumToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, EnumSpecifierASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get classToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, EnumSpecifierASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get attributeList(): Iterable<AttributeSpecifierAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, EnumSpecifierASTSlotBase + 2),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get nestedNameSpecifier(): NestedNameSpecifierAST | undefined {
    return astOf(
      cxx.readAST(this.handle, EnumSpecifierASTSlotBase + 3),
      this.modelOwner,
    );
  }
  get unqualifiedId(): NameIdAST | undefined {
    return astOf(
      cxx.readAST(this.handle, EnumSpecifierASTSlotBase + 4),
      this.modelOwner,
    );
  }
  get colonToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, EnumSpecifierASTSlotBase + 5),
      this.modelOwner,
    );
  }
  get typeSpecifierList(): Iterable<SpecifierAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, EnumSpecifierASTSlotBase + 6),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get lbraceToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, EnumSpecifierASTSlotBase + 7),
      this.modelOwner,
    );
  }
  get enumeratorList(): Iterable<EnumeratorAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, EnumSpecifierASTSlotBase + 8),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get commaToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, EnumSpecifierASTSlotBase + 9),
      this.modelOwner,
    );
  }
  get rbraceToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, EnumSpecifierASTSlotBase + 10),
      this.modelOwner,
    );
  }
  get symbol(): Symbol | undefined {
    return symbolOf(
      cxx.readAST(this.handle, EnumSpecifierASTSlotBase + 11),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class ClassSpecifierAST extends SpecifierAST {
  get classToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, ClassSpecifierASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get attributeList(): Iterable<AttributeSpecifierAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, ClassSpecifierASTSlotBase + 1),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get nestedNameSpecifier(): NestedNameSpecifierAST | undefined {
    return astOf(
      cxx.readAST(this.handle, ClassSpecifierASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get unqualifiedId(): UnqualifiedIdAST | undefined {
    return astOf(
      cxx.readAST(this.handle, ClassSpecifierASTSlotBase + 3),
      this.modelOwner,
    );
  }
  get finalToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, ClassSpecifierASTSlotBase + 4),
      this.modelOwner,
    );
  }
  get colonToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, ClassSpecifierASTSlotBase + 5),
      this.modelOwner,
    );
  }
  get baseSpecifierList(): Iterable<BaseSpecifierAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, ClassSpecifierASTSlotBase + 6),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get lbraceToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, ClassSpecifierASTSlotBase + 7),
      this.modelOwner,
    );
  }
  get declarationList(): Iterable<DeclarationAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, ClassSpecifierASTSlotBase + 8),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get rbraceToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, ClassSpecifierASTSlotBase + 9),
      this.modelOwner,
    );
  }
  get trailingAttributeList(): Iterable<AttributeSpecifierAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, ClassSpecifierASTSlotBase + 10),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get classKey(): TokenKind {
    return tokenKindNames[
      cxx.readAST(this.handle, ClassSpecifierASTSlotBase + 11)
    ]!;
  }
  get symbol(): ClassSymbol | undefined {
    return symbolOf(
      cxx.readAST(this.handle, ClassSpecifierASTSlotBase + 12),
      this.modelOwner,
    );
  }
  get isFinal(): boolean {
    return cxx.readAST(this.handle, ClassSpecifierASTSlotBase + 13) !== 0;
  }
}
/** @category AST Nodes */
export class TypenameSpecifierAST extends SpecifierAST {
  get typenameToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, TypenameSpecifierASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get nestedNameSpecifier(): NestedNameSpecifierAST | undefined {
    return astOf(
      cxx.readAST(this.handle, TypenameSpecifierASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get templateToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, TypenameSpecifierASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get unqualifiedId(): UnqualifiedIdAST | undefined {
    return astOf(
      cxx.readAST(this.handle, TypenameSpecifierASTSlotBase + 3),
      this.modelOwner,
    );
  }
  get isTemplateIntroduced(): boolean {
    return cxx.readAST(this.handle, TypenameSpecifierASTSlotBase + 4) !== 0;
  }
  get symbol(): Symbol | undefined {
    return symbolOf(
      cxx.readAST(this.handle, TypenameSpecifierASTSlotBase + 5),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class SplicerTypeSpecifierAST extends SpecifierAST {
  get typenameToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, SplicerTypeSpecifierASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get splicer(): SplicerAST | undefined {
    return astOf(
      cxx.readAST(this.handle, SplicerTypeSpecifierASTSlotBase + 1),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class PointerOperatorAST extends PtrOperatorAST {
  get starToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, PointerOperatorASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get attributeList(): Iterable<AttributeSpecifierAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, PointerOperatorASTSlotBase + 1),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get cvQualifierList(): Iterable<SpecifierAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, PointerOperatorASTSlotBase + 2),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
}
/** @category AST Nodes */
export class ReferenceOperatorAST extends PtrOperatorAST {
  get refToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, ReferenceOperatorASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get attributeList(): Iterable<AttributeSpecifierAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, ReferenceOperatorASTSlotBase + 1),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get restrictToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, ReferenceOperatorASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get refOp(): TokenKind {
    return tokenKindNames[
      cxx.readAST(this.handle, ReferenceOperatorASTSlotBase + 3)
    ]!;
  }
  get isRestrict(): boolean {
    return cxx.readAST(this.handle, ReferenceOperatorASTSlotBase + 4) !== 0;
  }
}
/** @category AST Nodes */
export class PtrToMemberOperatorAST extends PtrOperatorAST {
  get nestedNameSpecifier(): NestedNameSpecifierAST | undefined {
    return astOf(
      cxx.readAST(this.handle, PtrToMemberOperatorASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get starToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, PtrToMemberOperatorASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get attributeList(): Iterable<AttributeSpecifierAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, PtrToMemberOperatorASTSlotBase + 2),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get cvQualifierList(): Iterable<SpecifierAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, PtrToMemberOperatorASTSlotBase + 3),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
}
/** @category AST Nodes */
export class BlockPointerOperatorAST extends PtrOperatorAST {
  get caretToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, BlockPointerOperatorASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get attributeList(): Iterable<AttributeSpecifierAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, BlockPointerOperatorASTSlotBase + 1),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get cvQualifierList(): Iterable<SpecifierAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, BlockPointerOperatorASTSlotBase + 2),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
}
/** @category AST Nodes */
export class BitfieldDeclaratorAST extends CoreDeclaratorAST {
  get unqualifiedId(): NameIdAST | undefined {
    return astOf(
      cxx.readAST(this.handle, BitfieldDeclaratorASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get attributeList(): Iterable<AttributeSpecifierAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, BitfieldDeclaratorASTSlotBase + 1),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get colonToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, BitfieldDeclaratorASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get sizeExpression(): ExpressionAST | undefined {
    return astOf(
      cxx.readAST(this.handle, BitfieldDeclaratorASTSlotBase + 3),
      this.modelOwner,
    );
  }
  get trailingAttributeList(): Iterable<AttributeSpecifierAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, BitfieldDeclaratorASTSlotBase + 4),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
}
/** @category AST Nodes */
export class ParameterPackAST extends CoreDeclaratorAST {
  get ellipsisToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, ParameterPackASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get coreDeclarator(): CoreDeclaratorAST | undefined {
    return astOf(
      cxx.readAST(this.handle, ParameterPackASTSlotBase + 1),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class IdDeclaratorAST extends CoreDeclaratorAST {
  get nestedNameSpecifier(): NestedNameSpecifierAST | undefined {
    return astOf(
      cxx.readAST(this.handle, IdDeclaratorASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get templateToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, IdDeclaratorASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get unqualifiedId(): UnqualifiedIdAST | undefined {
    return astOf(
      cxx.readAST(this.handle, IdDeclaratorASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get attributeList(): Iterable<AttributeSpecifierAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, IdDeclaratorASTSlotBase + 3),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get isTemplateIntroduced(): boolean {
    return cxx.readAST(this.handle, IdDeclaratorASTSlotBase + 4) !== 0;
  }
}
/** @category AST Nodes */
export class NestedDeclaratorAST extends CoreDeclaratorAST {
  get lparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, NestedDeclaratorASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get declarator(): DeclaratorAST | undefined {
    return astOf(
      cxx.readAST(this.handle, NestedDeclaratorASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get rparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, NestedDeclaratorASTSlotBase + 2),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class FunctionDeclaratorChunkAST extends DeclaratorChunkAST {
  get lparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, FunctionDeclaratorChunkASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get parameterDeclarationClause(): ParameterDeclarationClauseAST | undefined {
    return astOf(
      cxx.readAST(this.handle, FunctionDeclaratorChunkASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get rparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, FunctionDeclaratorChunkASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get cvQualifierList(): Iterable<SpecifierAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, FunctionDeclaratorChunkASTSlotBase + 3),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get refToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, FunctionDeclaratorChunkASTSlotBase + 4),
      this.modelOwner,
    );
  }
  get exceptionSpecifier(): ExceptionSpecifierAST | undefined {
    return astOf(
      cxx.readAST(this.handle, FunctionDeclaratorChunkASTSlotBase + 5),
      this.modelOwner,
    );
  }
  get attributeList(): Iterable<AttributeSpecifierAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, FunctionDeclaratorChunkASTSlotBase + 6),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get trailingReturnType(): TrailingReturnTypeAST | undefined {
    return astOf(
      cxx.readAST(this.handle, FunctionDeclaratorChunkASTSlotBase + 7),
      this.modelOwner,
    );
  }
  get refOp(): TokenKind {
    return tokenKindNames[
      cxx.readAST(this.handle, FunctionDeclaratorChunkASTSlotBase + 8)
    ]!;
  }
  get isFinal(): boolean {
    return (
      cxx.readAST(this.handle, FunctionDeclaratorChunkASTSlotBase + 9) !== 0
    );
  }
  get isOverride(): boolean {
    return (
      cxx.readAST(this.handle, FunctionDeclaratorChunkASTSlotBase + 10) !== 0
    );
  }
  get isPure(): boolean {
    return (
      cxx.readAST(this.handle, FunctionDeclaratorChunkASTSlotBase + 11) !== 0
    );
  }
}
/** @category AST Nodes */
export class ArrayDeclaratorChunkAST extends DeclaratorChunkAST {
  get lbracketToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, ArrayDeclaratorChunkASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get typeQualifierList(): Iterable<SpecifierAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, ArrayDeclaratorChunkASTSlotBase + 1),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get expression(): ExpressionAST | undefined {
    return astOf(
      cxx.readAST(this.handle, ArrayDeclaratorChunkASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get evaluationScope(): ScopeSymbol | undefined {
    return symbolOf(
      cxx.readAST(this.handle, ArrayDeclaratorChunkASTSlotBase + 3),
      this.modelOwner,
    );
  }
  get rbracketToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, ArrayDeclaratorChunkASTSlotBase + 4),
      this.modelOwner,
    );
  }
  get attributeList(): Iterable<AttributeSpecifierAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, ArrayDeclaratorChunkASTSlotBase + 5),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
}
/** @category AST Nodes */
export class NameIdAST extends UnqualifiedIdAST {
  get identifierToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, NameIdASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get identifier(): Identifier | undefined {
    return nameOf(
      cxx.readAST(this.handle, NameIdASTSlotBase + 1),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class DestructorIdAST extends UnqualifiedIdAST {
  get tildeToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, DestructorIdASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get id(): UnqualifiedIdAST | undefined {
    return astOf(
      cxx.readAST(this.handle, DestructorIdASTSlotBase + 1),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class DecltypeIdAST extends UnqualifiedIdAST {
  get decltypeSpecifier(): DecltypeSpecifierAST | undefined {
    return astOf(
      cxx.readAST(this.handle, DecltypeIdASTSlotBase + 0),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class PackIndexIdAST extends UnqualifiedIdAST {
  get typeSpecifier(): SpecifierAST | undefined {
    return astOf(
      cxx.readAST(this.handle, PackIndexIdASTSlotBase + 0),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class OperatorFunctionIdAST extends UnqualifiedIdAST {
  get operatorToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, OperatorFunctionIdASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get opToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, OperatorFunctionIdASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get openToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, OperatorFunctionIdASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get closeToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, OperatorFunctionIdASTSlotBase + 3),
      this.modelOwner,
    );
  }
  get op(): TokenKind {
    return tokenKindNames[
      cxx.readAST(this.handle, OperatorFunctionIdASTSlotBase + 4)
    ]!;
  }
}
/** @category AST Nodes */
export class LiteralOperatorIdAST extends UnqualifiedIdAST {
  get operatorToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, LiteralOperatorIdASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get literalToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, LiteralOperatorIdASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get identifierToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, LiteralOperatorIdASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get literal(): Literal | undefined {
    return objOf(
      cxx.readAST(this.handle, LiteralOperatorIdASTSlotBase + 3),
      this.modelOwner,
      Literal,
    );
  }
  get identifier(): Identifier | undefined {
    return nameOf(
      cxx.readAST(this.handle, LiteralOperatorIdASTSlotBase + 4),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class ConversionFunctionIdAST extends UnqualifiedIdAST {
  get operatorToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, ConversionFunctionIdASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get typeId(): TypeIdAST | undefined {
    return astOf(
      cxx.readAST(this.handle, ConversionFunctionIdASTSlotBase + 1),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class SimpleTemplateIdAST extends UnqualifiedIdAST {
  get identifierToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, SimpleTemplateIdASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get lessToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, SimpleTemplateIdASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get templateArgumentList(): Iterable<TemplateArgumentAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, SimpleTemplateIdASTSlotBase + 2),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get greaterToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, SimpleTemplateIdASTSlotBase + 3),
      this.modelOwner,
    );
  }
  get identifier(): Identifier | undefined {
    return nameOf(
      cxx.readAST(this.handle, SimpleTemplateIdASTSlotBase + 4),
      this.modelOwner,
    );
  }
  get symbol(): Symbol | undefined {
    return symbolOf(
      cxx.readAST(this.handle, SimpleTemplateIdASTSlotBase + 5),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class LiteralOperatorTemplateIdAST extends UnqualifiedIdAST {
  get literalOperatorId(): LiteralOperatorIdAST | undefined {
    return astOf(
      cxx.readAST(this.handle, LiteralOperatorTemplateIdASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get lessToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, LiteralOperatorTemplateIdASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get templateArgumentList(): Iterable<TemplateArgumentAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, LiteralOperatorTemplateIdASTSlotBase + 2),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get greaterToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, LiteralOperatorTemplateIdASTSlotBase + 3),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class OperatorFunctionTemplateIdAST extends UnqualifiedIdAST {
  get operatorFunctionId(): OperatorFunctionIdAST | undefined {
    return astOf(
      cxx.readAST(this.handle, OperatorFunctionTemplateIdASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get lessToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, OperatorFunctionTemplateIdASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get templateArgumentList(): Iterable<TemplateArgumentAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, OperatorFunctionTemplateIdASTSlotBase + 2),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get greaterToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, OperatorFunctionTemplateIdASTSlotBase + 3),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class GlobalNestedNameSpecifierAST extends NestedNameSpecifierAST {
  get scopeToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, GlobalNestedNameSpecifierASTSlotBase + 0),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class SimpleNestedNameSpecifierAST extends NestedNameSpecifierAST {
  get nestedNameSpecifier(): NestedNameSpecifierAST | undefined {
    return astOf(
      cxx.readAST(this.handle, SimpleNestedNameSpecifierASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get identifierToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, SimpleNestedNameSpecifierASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get identifier(): Identifier | undefined {
    return nameOf(
      cxx.readAST(this.handle, SimpleNestedNameSpecifierASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get scopeToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, SimpleNestedNameSpecifierASTSlotBase + 3),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class DecltypeNestedNameSpecifierAST extends NestedNameSpecifierAST {
  get decltypeSpecifier(): DecltypeSpecifierAST | undefined {
    return astOf(
      cxx.readAST(this.handle, DecltypeNestedNameSpecifierASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get scopeToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, DecltypeNestedNameSpecifierASTSlotBase + 1),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class PackIndexNestedNameSpecifierAST extends NestedNameSpecifierAST {
  get typeSpecifier(): SpecifierAST | undefined {
    return astOf(
      cxx.readAST(this.handle, PackIndexNestedNameSpecifierASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get scopeToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, PackIndexNestedNameSpecifierASTSlotBase + 1),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class TemplateNestedNameSpecifierAST extends NestedNameSpecifierAST {
  get nestedNameSpecifier(): NestedNameSpecifierAST | undefined {
    return astOf(
      cxx.readAST(this.handle, TemplateNestedNameSpecifierASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get templateToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, TemplateNestedNameSpecifierASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get templateId(): SimpleTemplateIdAST | undefined {
    return astOf(
      cxx.readAST(this.handle, TemplateNestedNameSpecifierASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get scopeToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, TemplateNestedNameSpecifierASTSlotBase + 3),
      this.modelOwner,
    );
  }
  get isTemplateIntroduced(): boolean {
    return (
      cxx.readAST(this.handle, TemplateNestedNameSpecifierASTSlotBase + 4) !== 0
    );
  }
}
/** @category AST Nodes */
export class DefaultFunctionBodyAST extends FunctionBodyAST {
  get equalToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, DefaultFunctionBodyASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get defaultToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, DefaultFunctionBodyASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get semicolonToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, DefaultFunctionBodyASTSlotBase + 2),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class CompoundStatementFunctionBodyAST extends FunctionBodyAST {
  get colonToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, CompoundStatementFunctionBodyASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get memInitializerList(): Iterable<MemInitializerAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, CompoundStatementFunctionBodyASTSlotBase + 1),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get statement(): CompoundStatementAST | undefined {
    return astOf(
      cxx.readAST(this.handle, CompoundStatementFunctionBodyASTSlotBase + 2),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class TryStatementFunctionBodyAST extends FunctionBodyAST {
  get tryToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, TryStatementFunctionBodyASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get colonToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, TryStatementFunctionBodyASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get memInitializerList(): Iterable<MemInitializerAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, TryStatementFunctionBodyASTSlotBase + 2),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get statement(): CompoundStatementAST | undefined {
    return astOf(
      cxx.readAST(this.handle, TryStatementFunctionBodyASTSlotBase + 3),
      this.modelOwner,
    );
  }
  get handlerList(): Iterable<HandlerAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, TryStatementFunctionBodyASTSlotBase + 4),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
}
/** @category AST Nodes */
export class DeleteFunctionBodyAST extends FunctionBodyAST {
  get equalToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, DeleteFunctionBodyASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get deleteToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, DeleteFunctionBodyASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get semicolonToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, DeleteFunctionBodyASTSlotBase + 2),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class TypeTemplateArgumentAST extends TemplateArgumentAST {
  get typeId(): TypeIdAST | undefined {
    return astOf(
      cxx.readAST(this.handle, TypeTemplateArgumentASTSlotBase + 0),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class ExpressionTemplateArgumentAST extends TemplateArgumentAST {
  get expression(): ExpressionAST | undefined {
    return astOf(
      cxx.readAST(this.handle, ExpressionTemplateArgumentASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get evaluationScope(): ScopeSymbol | undefined {
    return symbolOf(
      cxx.readAST(this.handle, ExpressionTemplateArgumentASTSlotBase + 1),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class ThrowExceptionSpecifierAST extends ExceptionSpecifierAST {
  get throwToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, ThrowExceptionSpecifierASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get lparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, ThrowExceptionSpecifierASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get rparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, ThrowExceptionSpecifierASTSlotBase + 2),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class NoexceptSpecifierAST extends ExceptionSpecifierAST {
  get noexceptToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, NoexceptSpecifierASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get lparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, NoexceptSpecifierASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get expression(): ExpressionAST | undefined {
    return astOf(
      cxx.readAST(this.handle, NoexceptSpecifierASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get rparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, NoexceptSpecifierASTSlotBase + 3),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class SimpleRequirementAST extends RequirementAST {
  get expression(): ExpressionAST | undefined {
    return astOf(
      cxx.readAST(this.handle, SimpleRequirementASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get semicolonToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, SimpleRequirementASTSlotBase + 1),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class CompoundRequirementAST extends RequirementAST {
  get lbraceToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, CompoundRequirementASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get expression(): ExpressionAST | undefined {
    return astOf(
      cxx.readAST(this.handle, CompoundRequirementASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get rbraceToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, CompoundRequirementASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get noexceptToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, CompoundRequirementASTSlotBase + 3),
      this.modelOwner,
    );
  }
  get minusGreaterToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, CompoundRequirementASTSlotBase + 4),
      this.modelOwner,
    );
  }
  get typeConstraint(): TypeConstraintAST | undefined {
    return astOf(
      cxx.readAST(this.handle, CompoundRequirementASTSlotBase + 5),
      this.modelOwner,
    );
  }
  get semicolonToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, CompoundRequirementASTSlotBase + 6),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class TypeRequirementAST extends RequirementAST {
  get typenameToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, TypeRequirementASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get typeId(): TypeIdAST | undefined {
    return astOf(
      cxx.readAST(this.handle, TypeRequirementASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get semicolonToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, TypeRequirementASTSlotBase + 2),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class NestedRequirementAST extends RequirementAST {
  get requiresToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, NestedRequirementASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get expression(): ExpressionAST | undefined {
    return astOf(
      cxx.readAST(this.handle, NestedRequirementASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get semicolonToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, NestedRequirementASTSlotBase + 2),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class NewParenInitializerAST extends NewInitializerAST {
  get lparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, NewParenInitializerASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get expressionList(): Iterable<ExpressionAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, NewParenInitializerASTSlotBase + 1),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get rparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, NewParenInitializerASTSlotBase + 2),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class NewBracedInitializerAST extends NewInitializerAST {
  get bracedInitList(): BracedInitListAST | undefined {
    return astOf(
      cxx.readAST(this.handle, NewBracedInitializerASTSlotBase + 0),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class ParenMemInitializerAST extends MemInitializerAST {
  get nestedNameSpecifier(): NestedNameSpecifierAST | undefined {
    return astOf(
      cxx.readAST(this.handle, ParenMemInitializerASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get unqualifiedId(): UnqualifiedIdAST | undefined {
    return astOf(
      cxx.readAST(this.handle, ParenMemInitializerASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get lparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, ParenMemInitializerASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get expressionList(): Iterable<ExpressionAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, ParenMemInitializerASTSlotBase + 3),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get rparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, ParenMemInitializerASTSlotBase + 4),
      this.modelOwner,
    );
  }
  get ellipsisToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, ParenMemInitializerASTSlotBase + 5),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class BracedMemInitializerAST extends MemInitializerAST {
  get nestedNameSpecifier(): NestedNameSpecifierAST | undefined {
    return astOf(
      cxx.readAST(this.handle, BracedMemInitializerASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get unqualifiedId(): UnqualifiedIdAST | undefined {
    return astOf(
      cxx.readAST(this.handle, BracedMemInitializerASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get bracedInitList(): BracedInitListAST | undefined {
    return astOf(
      cxx.readAST(this.handle, BracedMemInitializerASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get ellipsisToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, BracedMemInitializerASTSlotBase + 3),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class ThisLambdaCaptureAST extends LambdaCaptureAST {
  get thisToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, ThisLambdaCaptureASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get initializer(): ExpressionAST | undefined {
    return astOf(
      cxx.readAST(this.handle, ThisLambdaCaptureASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get symbol(): FieldSymbol | undefined {
    return symbolOf(
      cxx.readAST(this.handle, ThisLambdaCaptureASTSlotBase + 2),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class DerefThisLambdaCaptureAST extends LambdaCaptureAST {
  get starToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, DerefThisLambdaCaptureASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get thisToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, DerefThisLambdaCaptureASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get initializer(): ExpressionAST | undefined {
    return astOf(
      cxx.readAST(this.handle, DerefThisLambdaCaptureASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get symbol(): FieldSymbol | undefined {
    return symbolOf(
      cxx.readAST(this.handle, DerefThisLambdaCaptureASTSlotBase + 3),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class SimpleLambdaCaptureAST extends LambdaCaptureAST {
  get identifierToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, SimpleLambdaCaptureASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get ellipsisToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, SimpleLambdaCaptureASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get identifier(): Identifier | undefined {
    return nameOf(
      cxx.readAST(this.handle, SimpleLambdaCaptureASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get initializer(): ExpressionAST | undefined {
    return astOf(
      cxx.readAST(this.handle, SimpleLambdaCaptureASTSlotBase + 3),
      this.modelOwner,
    );
  }
  get symbol(): FieldSymbol | undefined {
    return symbolOf(
      cxx.readAST(this.handle, SimpleLambdaCaptureASTSlotBase + 4),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class RefLambdaCaptureAST extends LambdaCaptureAST {
  get ampToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, RefLambdaCaptureASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get identifierToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, RefLambdaCaptureASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get ellipsisToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, RefLambdaCaptureASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get identifier(): Identifier | undefined {
    return nameOf(
      cxx.readAST(this.handle, RefLambdaCaptureASTSlotBase + 3),
      this.modelOwner,
    );
  }
  get initializer(): ExpressionAST | undefined {
    return astOf(
      cxx.readAST(this.handle, RefLambdaCaptureASTSlotBase + 4),
      this.modelOwner,
    );
  }
  get symbol(): FieldSymbol | undefined {
    return symbolOf(
      cxx.readAST(this.handle, RefLambdaCaptureASTSlotBase + 5),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class RefInitLambdaCaptureAST extends LambdaCaptureAST {
  get ampToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, RefInitLambdaCaptureASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get ellipsisToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, RefInitLambdaCaptureASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get identifierToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, RefInitLambdaCaptureASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get initializer(): ExpressionAST | undefined {
    return astOf(
      cxx.readAST(this.handle, RefInitLambdaCaptureASTSlotBase + 3),
      this.modelOwner,
    );
  }
  get identifier(): Identifier | undefined {
    return nameOf(
      cxx.readAST(this.handle, RefInitLambdaCaptureASTSlotBase + 4),
      this.modelOwner,
    );
  }
  get symbol(): FieldSymbol | undefined {
    return symbolOf(
      cxx.readAST(this.handle, RefInitLambdaCaptureASTSlotBase + 5),
      this.modelOwner,
    );
  }
  get variable(): VariableSymbol | undefined {
    return symbolOf(
      cxx.readAST(this.handle, RefInitLambdaCaptureASTSlotBase + 6),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class InitLambdaCaptureAST extends LambdaCaptureAST {
  get ellipsisToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, InitLambdaCaptureASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get identifierToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, InitLambdaCaptureASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get initializer(): ExpressionAST | undefined {
    return astOf(
      cxx.readAST(this.handle, InitLambdaCaptureASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get identifier(): Identifier | undefined {
    return nameOf(
      cxx.readAST(this.handle, InitLambdaCaptureASTSlotBase + 3),
      this.modelOwner,
    );
  }
  get symbol(): FieldSymbol | undefined {
    return symbolOf(
      cxx.readAST(this.handle, InitLambdaCaptureASTSlotBase + 4),
      this.modelOwner,
    );
  }
  get variable(): VariableSymbol | undefined {
    return symbolOf(
      cxx.readAST(this.handle, InitLambdaCaptureASTSlotBase + 5),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class EllipsisExceptionDeclarationAST extends ExceptionDeclarationAST {
  get ellipsisToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, EllipsisExceptionDeclarationASTSlotBase + 0),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class TypeExceptionDeclarationAST extends ExceptionDeclarationAST {
  get attributeList(): Iterable<AttributeSpecifierAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, TypeExceptionDeclarationASTSlotBase + 0),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get typeSpecifierList(): Iterable<SpecifierAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, TypeExceptionDeclarationASTSlotBase + 1),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get declarator(): DeclaratorAST | undefined {
    return astOf(
      cxx.readAST(this.handle, TypeExceptionDeclarationASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get symbol(): VariableSymbol | undefined {
    return symbolOf(
      cxx.readAST(this.handle, TypeExceptionDeclarationASTSlotBase + 3),
      this.modelOwner,
    );
  }
  get exceptionObject(): VariableSymbol | undefined {
    return symbolOf(
      cxx.readAST(this.handle, TypeExceptionDeclarationASTSlotBase + 4),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class CxxAttributeAST extends AttributeSpecifierAST {
  get lbracketToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, CxxAttributeASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get lbracket2Token(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, CxxAttributeASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get attributeUsingPrefix(): AttributeUsingPrefixAST | undefined {
    return astOf(
      cxx.readAST(this.handle, CxxAttributeASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get attributeList(): Iterable<AttributeAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, CxxAttributeASTSlotBase + 3),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get rbracketToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, CxxAttributeASTSlotBase + 4),
      this.modelOwner,
    );
  }
  get rbracket2Token(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, CxxAttributeASTSlotBase + 5),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class GccAttributeAST extends AttributeSpecifierAST {
  get attributeToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, GccAttributeASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get lparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, GccAttributeASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get lparen2Token(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, GccAttributeASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get attributeList(): Iterable<AttributeAST | undefined> {
    return listOf(
      this.modelOwner,
      cxx.readAST(this.handle, GccAttributeASTSlotBase + 3),
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get rparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, GccAttributeASTSlotBase + 4),
      this.modelOwner,
    );
  }
  get rparen2Token(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, GccAttributeASTSlotBase + 5),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class AlignasAttributeAST extends AttributeSpecifierAST {
  get alignasToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, AlignasAttributeASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get lparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, AlignasAttributeASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get expression(): ExpressionAST | undefined {
    return astOf(
      cxx.readAST(this.handle, AlignasAttributeASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get ellipsisToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, AlignasAttributeASTSlotBase + 3),
      this.modelOwner,
    );
  }
  get rparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, AlignasAttributeASTSlotBase + 4),
      this.modelOwner,
    );
  }
  get isPack(): boolean {
    return cxx.readAST(this.handle, AlignasAttributeASTSlotBase + 5) !== 0;
  }
}
/** @category AST Nodes */
export class AlignasTypeAttributeAST extends AttributeSpecifierAST {
  get alignasToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, AlignasTypeAttributeASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get lparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, AlignasTypeAttributeASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get typeId(): TypeIdAST | undefined {
    return astOf(
      cxx.readAST(this.handle, AlignasTypeAttributeASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get ellipsisToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, AlignasTypeAttributeASTSlotBase + 3),
      this.modelOwner,
    );
  }
  get rparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, AlignasTypeAttributeASTSlotBase + 4),
      this.modelOwner,
    );
  }
  get isPack(): boolean {
    return cxx.readAST(this.handle, AlignasTypeAttributeASTSlotBase + 5) !== 0;
  }
}
/** @category AST Nodes */
export class AsmAttributeAST extends AttributeSpecifierAST {
  get asmToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, AsmAttributeASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get lparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, AsmAttributeASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get literalToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, AsmAttributeASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get rparenToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, AsmAttributeASTSlotBase + 3),
      this.modelOwner,
    );
  }
  get literal(): Literal | undefined {
    return objOf(
      cxx.readAST(this.handle, AsmAttributeASTSlotBase + 4),
      this.modelOwner,
      Literal,
    );
  }
}
/** @category AST Nodes */
export class ScopedAttributeTokenAST extends AttributeTokenAST {
  get attributeNamespaceToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, ScopedAttributeTokenASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get scopeToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, ScopedAttributeTokenASTSlotBase + 1),
      this.modelOwner,
    );
  }
  get identifierToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, ScopedAttributeTokenASTSlotBase + 2),
      this.modelOwner,
    );
  }
  get attributeNamespace(): Identifier | undefined {
    return nameOf(
      cxx.readAST(this.handle, ScopedAttributeTokenASTSlotBase + 3),
      this.modelOwner,
    );
  }
  get identifier(): Identifier | undefined {
    return nameOf(
      cxx.readAST(this.handle, ScopedAttributeTokenASTSlotBase + 4),
      this.modelOwner,
    );
  }
}
/** @category AST Nodes */
export class SimpleAttributeTokenAST extends AttributeTokenAST {
  get identifierToken(): Token | undefined {
    return Token.from(
      cxx.readAST(this.handle, SimpleAttributeTokenASTSlotBase + 0),
      this.modelOwner,
    );
  }
  get identifier(): Identifier | undefined {
    return nameOf(
      cxx.readAST(this.handle, SimpleAttributeTokenASTSlotBase + 1),
      this.modelOwner,
    );
  }
}
/** @category Literals */
export class Literal extends ModelObject {
  get value(): string {
    return cxx.readLiteralString(this.handle, LiteralSlotBase + 0) as string;
  }
  get hashCode(): number {
    return cxx.readLiteral(this.handle, LiteralSlotBase + 1);
  }
}
/** @category Literals */
export class IntegerLiteral extends Literal {
  get integerValue(): bigint {
    return cxx.readLiteralBigInt(
      this.handle,
      IntegerLiteralSlotBase + 0,
    ) as bigint;
  }
  get components(): IntegerLiteral_Components {
    return decodeIntegerLiteral_Components(
      cxx.readLiteralVal(this.handle, IntegerLiteralSlotBase + 1),
      this.modelOwner,
    );
  }
}
/** @category Literals */
export class FloatLiteral extends Literal {
  get floatValue(): number {
    return cxx.readLiteral(this.handle, FloatLiteralSlotBase + 0);
  }
  get longDoubleValue(): number {
    return cxx.readLiteral(this.handle, FloatLiteralSlotBase + 1);
  }
  get components(): FloatLiteral_Components {
    return decodeFloatLiteral_Components(
      cxx.readLiteralVal(this.handle, FloatLiteralSlotBase + 2),
      this.modelOwner,
    );
  }
}
/** @category Literals */
export class StringLiteral extends Literal {
  get encoding(): StringLiteralEncoding {
    return stringLiteralEncodingNames[
      cxx.readLiteral(this.handle, StringLiteralSlotBase + 0)
    ]!;
  }
  get isRaw(): boolean {
    return cxx.readLiteral(this.handle, StringLiteralSlotBase + 1) !== 0;
  }
  get stringValue(): string {
    return cxx.readLiteralString(
      this.handle,
      StringLiteralSlotBase + 2,
    ) as string;
  }
  get codeUnitSize(): number {
    return cxx.readLiteral(this.handle, StringLiteralSlotBase + 3);
  }
  get charCount(): number {
    return cxx.readLiteral(this.handle, StringLiteralSlotBase + 4);
  }
  get utf16CodeUnits(): Iterable<number> {
    return literalItems(
      this.modelOwner,
      this.handle,
      StringLiteralSlotBase + 5,
      (item: any) => item,
    );
  }
  get components(): StringLiteral_Components {
    return decodeStringLiteral_Components(
      cxx.readLiteralVal(this.handle, StringLiteralSlotBase + 6),
      this.modelOwner,
    );
  }
}
/** @category Literals */
export class CharLiteral extends Literal {
  get charValue(): number {
    return cxx.readLiteral(this.handle, CharLiteralSlotBase + 0);
  }
  get isMultiCharacter(): boolean {
    return cxx.readLiteral(this.handle, CharLiteralSlotBase + 1) !== 0;
  }
  get components(): CharLiteral_Components {
    return decodeCharLiteral_Components(
      cxx.readLiteralVal(this.handle, CharLiteralSlotBase + 2),
      this.modelOwner,
    );
  }
  get encoding(): StringLiteralEncoding {
    return stringLiteralEncodingNames[
      cxx.readLiteral(this.handle, CharLiteralSlotBase + 3)
    ]!;
  }
}
/** @category Literals */
export class CommentLiteral extends Literal {}
/** @category Names */
export abstract class Name extends ModelObject {
  readonly kind: NameKind;
  constructor(handle: number, owner: ModelOwner, kind: NameKind) {
    super(handle, owner);
    this.kind = kind;
  }
  get hashValue(): number {
    return cxx.readName(this.handle, NameSlotBase + 0);
  }
  get text(): string {
    return cxx.readNameString(this.handle, NameSlotBase + 1) as string;
  }
}
/** @category Names */
export class Identifier extends Name {
  get isAnonymous(): boolean {
    return cxx.readName(this.handle, IdentifierSlotBase + 0) !== 0;
  }
  get name(): string {
    return cxx.readNameString(this.handle, IdentifierSlotBase + 1) as string;
  }
  get value(): string {
    return cxx.readNameString(this.handle, IdentifierSlotBase + 2) as string;
  }
  get isBuiltinTypeTrait(): boolean {
    return cxx.readName(this.handle, IdentifierSlotBase + 3) !== 0;
  }
  get builtinTypeTrait(): BuiltinTypeTraitKind {
    return builtinTypeTraitKindNames[
      cxx.readName(this.handle, IdentifierSlotBase + 4)
    ]!;
  }
  get builtinFunction(): BuiltinFunctionKind {
    return builtinFunctionKindNames[
      cxx.readName(this.handle, IdentifierSlotBase + 5)
    ]!;
  }
  get builtinTemplate(): BuiltinTemplateKind {
    return builtinTemplateKindNames[
      cxx.readName(this.handle, IdentifierSlotBase + 6)
    ]!;
  }
  get wellKnownName(): WellKnownName {
    return wellKnownNameNames[
      cxx.readName(this.handle, IdentifierSlotBase + 7)
    ]!;
  }
}
/** @category Names */
export class OperatorId extends Name {
  get op(): TokenKind {
    return tokenKindNames[cxx.readName(this.handle, OperatorIdSlotBase + 0)]!;
  }
}
/** @category Names */
export class DestructorId extends Name {
  get name(): Name | undefined {
    return nameOf(
      cxx.readName(this.handle, DestructorIdSlotBase + 0),
      this.modelOwner,
    );
  }
}
/** @category Names */
export class LiteralOperatorId extends Name {
  get name(): string {
    return cxx.readNameString(
      this.handle,
      LiteralOperatorIdSlotBase + 0,
    ) as string;
  }
}
/** @category Names */
export class ConversionFunctionId extends Name {
  get type(): Type | undefined {
    return typeOf(
      cxx.readName(this.handle, ConversionFunctionIdSlotBase + 0),
      this.modelOwner,
    );
  }
}
/** @category Names */
export class TemplateId extends Name {
  get name(): Name | undefined {
    return nameOf(
      cxx.readName(this.handle, TemplateIdSlotBase + 0),
      this.modelOwner,
    );
  }
  get arguments(): Iterable<TemplateArgument> {
    return nameValItems(
      this.modelOwner,
      this.handle,
      TemplateIdSlotBase + 1,
      (item: any) => decodeTemplateArgument(item, this.modelOwner),
    );
  }
}
/** @category Symbols */
export abstract class Symbol extends ModelObject {
  readonly kind: SymbolKind;
  constructor(handle: number, owner: ModelOwner, kind: SymbolKind) {
    super(handle, owner);
    this.kind = kind;
  }
  get name(): Name | undefined {
    return nameOf(
      cxx.readSymbol(this.handle, SymbolSlotBase + 0),
      this.modelOwner,
    );
  }
  get type(): Type | undefined {
    return typeOf(
      cxx.readSymbol(this.handle, SymbolSlotBase + 1),
      this.modelOwner,
    );
  }
  get location(): SourceLocation | undefined {
    return Token.from(
      cxx.readSymbol(this.handle, SymbolSlotBase + 2),
      this.modelOwner,
    )?.location;
  }
  get parent(): ScopeSymbol | undefined {
    return symbolOf(
      cxx.readSymbol(this.handle, SymbolSlotBase + 3),
      this.modelOwner,
    );
  }
  get enclosingNamespace(): NamespaceSymbol | undefined {
    return symbolOf(
      cxx.readSymbol(this.handle, SymbolSlotBase + 4),
      this.modelOwner,
    );
  }
  get enclosingClass(): ClassSymbol | undefined {
    return symbolOf(
      cxx.readSymbol(this.handle, SymbolSlotBase + 5),
      this.modelOwner,
    );
  }
  get enclosingFunction(): FunctionSymbol | undefined {
    return symbolOf(
      cxx.readSymbol(this.handle, SymbolSlotBase + 6),
      this.modelOwner,
    );
  }
  get enclosingFunctionOrSelf(): FunctionSymbol | undefined {
    return symbolOf(
      cxx.readSymbol(this.handle, SymbolSlotBase + 7),
      this.modelOwner,
    );
  }
  get next(): Symbol | undefined {
    return symbolOf(
      cxx.readSymbol(this.handle, SymbolSlotBase + 8),
      this.modelOwner,
    );
  }
  get isHidden(): boolean {
    return cxx.readSymbol(this.handle, SymbolSlotBase + 9) !== 0;
  }
  get accessSpecifier(): AccessSpecifier {
    return accessSpecifierNames[
      cxx.readSymbol(this.handle, SymbolSlotBase + 10)
    ]!;
  }
  get abiTags(): Iterable<Identifier | undefined> {
    return symbolItems(
      this.modelOwner,
      this.handle,
      SymbolSlotBase + 11,
      (item: any) => nameOf(item, this.modelOwner),
    );
  }
  get abiTagList(): ReadonlyArray<Identifier | undefined> | undefined {
    return optionalOf(
      cxx.readSymbolVal(this.handle, SymbolSlotBase + 12),
      (item: any) =>
        (item as any[]).map((element: any) => nameOf(element, this.modelOwner)),
    );
  }
  get isWeak(): boolean {
    return cxx.readSymbol(this.handle, SymbolSlotBase + 13) !== 0;
  }
  get isNoInline(): boolean {
    return cxx.readSymbol(this.handle, SymbolSlotBase + 14) !== 0;
  }
  get isAlwaysInline(): boolean {
    return cxx.readSymbol(this.handle, SymbolSlotBase + 15) !== 0;
  }
  get attributes(): ReadonlyArray<Attribute> | undefined {
    return optionalOf(
      cxx.readSymbolVal(this.handle, SymbolSlotBase + 16),
      (item: any) =>
        (item as any[]).map((element: any) =>
          decodeAttribute(element, this.modelOwner),
        ),
    );
  }
  get isNodiscard(): boolean {
    return cxx.readSymbol(this.handle, SymbolSlotBase + 17) !== 0;
  }
  get isUsed(): boolean {
    return cxx.readSymbol(this.handle, SymbolSlotBase + 18) !== 0;
  }
  get isExcludedFromExplicitInstantiation(): boolean {
    return cxx.readSymbol(this.handle, SymbolSlotBase + 19) !== 0;
  }
  get isTrivialAbi(): boolean {
    return cxx.readSymbol(this.handle, SymbolSlotBase + 20) !== 0;
  }
  get placeholderDeduction(): PlaceholderDeduction {
    return placeholderDeductionNames[
      cxx.readSymbol(this.handle, SymbolSlotBase + 21)
    ]!;
  }
  get discriminator(): number {
    return cxx.readSymbol(this.handle, SymbolSlotBase + 22);
  }
  get canonical(): Symbol | undefined {
    return symbolOf(
      cxx.readSymbol(this.handle, SymbolSlotBase + 23),
      this.modelOwner,
    );
  }
  get definition(): Symbol | undefined {
    return symbolOf(
      cxx.readSymbol(this.handle, SymbolSlotBase + 24),
      this.modelOwner,
    );
  }
  get instantiationPattern(): Symbol | undefined {
    return symbolOf(
      cxx.readSymbol(this.handle, SymbolSlotBase + 25),
      this.modelOwner,
    );
  }
  get isNamespace(): boolean {
    return cxx.readSymbol(this.handle, SymbolSlotBase + 26) !== 0;
  }
  get isNamespaceAlias(): boolean {
    return cxx.readSymbol(this.handle, SymbolSlotBase + 27) !== 0;
  }
  get isConcept(): boolean {
    return cxx.readSymbol(this.handle, SymbolSlotBase + 28) !== 0;
  }
  get isDeductionGuide(): boolean {
    return cxx.readSymbol(this.handle, SymbolSlotBase + 29) !== 0;
  }
  get isClass(): boolean {
    return cxx.readSymbol(this.handle, SymbolSlotBase + 30) !== 0;
  }
  get isEnum(): boolean {
    return cxx.readSymbol(this.handle, SymbolSlotBase + 31) !== 0;
  }
  get isScopedEnum(): boolean {
    return cxx.readSymbol(this.handle, SymbolSlotBase + 32) !== 0;
  }
  get isFunction(): boolean {
    return cxx.readSymbol(this.handle, SymbolSlotBase + 33) !== 0;
  }
  get isTypeAlias(): boolean {
    return cxx.readSymbol(this.handle, SymbolSlotBase + 34) !== 0;
  }
  get isVariable(): boolean {
    return cxx.readSymbol(this.handle, SymbolSlotBase + 35) !== 0;
  }
  get isField(): boolean {
    return cxx.readSymbol(this.handle, SymbolSlotBase + 36) !== 0;
  }
  get isParameter(): boolean {
    return cxx.readSymbol(this.handle, SymbolSlotBase + 37) !== 0;
  }
  get isParameterPack(): boolean {
    return cxx.readSymbol(this.handle, SymbolSlotBase + 38) !== 0;
  }
  get isEnumerator(): boolean {
    return cxx.readSymbol(this.handle, SymbolSlotBase + 39) !== 0;
  }
  get isFunctionParameters(): boolean {
    return cxx.readSymbol(this.handle, SymbolSlotBase + 40) !== 0;
  }
  get isTemplateParameters(): boolean {
    return cxx.readSymbol(this.handle, SymbolSlotBase + 41) !== 0;
  }
  get isBlock(): boolean {
    return cxx.readSymbol(this.handle, SymbolSlotBase + 42) !== 0;
  }
  get isLambda(): boolean {
    return cxx.readSymbol(this.handle, SymbolSlotBase + 43) !== 0;
  }
  get isBlockLiteral(): boolean {
    return cxx.readSymbol(this.handle, SymbolSlotBase + 44) !== 0;
  }
  get isTypeParameter(): boolean {
    return cxx.readSymbol(this.handle, SymbolSlotBase + 45) !== 0;
  }
  get isNonTypeParameter(): boolean {
    return cxx.readSymbol(this.handle, SymbolSlotBase + 46) !== 0;
  }
  get isTemplateTypeParameter(): boolean {
    return cxx.readSymbol(this.handle, SymbolSlotBase + 47) !== 0;
  }
  get isConstraintTypeParameter(): boolean {
    return cxx.readSymbol(this.handle, SymbolSlotBase + 48) !== 0;
  }
  get isOverloadSet(): boolean {
    return cxx.readSymbol(this.handle, SymbolSlotBase + 49) !== 0;
  }
  get isBaseClass(): boolean {
    return cxx.readSymbol(this.handle, SymbolSlotBase + 50) !== 0;
  }
  get isInjectedClassName(): boolean {
    return cxx.readSymbol(this.handle, SymbolSlotBase + 51) !== 0;
  }
  get isUnresolved(): boolean {
    return cxx.readSymbol(this.handle, SymbolSlotBase + 52) !== 0;
  }
  get isUsingDeclaration(): boolean {
    return cxx.readSymbol(this.handle, SymbolSlotBase + 53) !== 0;
  }
  get isClassOrNamespace(): boolean {
    return cxx.readSymbol(this.handle, SymbolSlotBase + 54) !== 0;
  }
  get isNamespaceName(): boolean {
    return cxx.readSymbol(this.handle, SymbolSlotBase + 55) !== 0;
  }
  get isEnumOrScopedEnum(): boolean {
    return cxx.readSymbol(this.handle, SymbolSlotBase + 56) !== 0;
  }
  get internalId(): number {
    return cxx.readSymbol(this.handle, SymbolSlotBase + 57);
  }
  get text(): string {
    return cxx.readSymbolString(this.handle, SymbolSlotBase + 58) as string;
  }
  get isType(): boolean {
    return cxx.readSymbol(this.handle, SymbolSlotBase + 59) !== 0;
  }
}
/** @category Symbols */
export abstract class ScopeSymbol extends Symbol {
  get empty(): boolean {
    return cxx.readSymbol(this.handle, ScopeSymbolSlotBase + 0) !== 0;
  }
  get hasAnonymousObjectMembers(): boolean {
    return cxx.readSymbol(this.handle, ScopeSymbolSlotBase + 1) !== 0;
  }
  get members(): Iterable<Symbol | undefined> {
    return symbolItems(
      this.modelOwner,
      this.handle,
      ScopeSymbolSlotBase + 2,
      (item: any) => symbolOf(item, this.modelOwner),
    );
  }
  get usingDirectives(): ReadonlyArray<ScopeSymbol | undefined> {
    return (
      cxx.readSymbolVal(this.handle, ScopeSymbolSlotBase + 3) as any[]
    ).map((element: any) => symbolOf(element, this.modelOwner));
  }
  get isTransparent(): boolean {
    return cxx.readSymbol(this.handle, ScopeSymbolSlotBase + 4) !== 0;
  }
}
/** @category Symbols */
export class NamespaceSymbol extends ScopeSymbol {
  get isInline(): boolean {
    return cxx.readSymbol(this.handle, NamespaceSymbolSlotBase + 0) !== 0;
  }
  get hasInlineNamespaces(): boolean {
    return cxx.readSymbol(this.handle, NamespaceSymbolSlotBase + 1) !== 0;
  }
  get unnamedNamespace(): NamespaceSymbol | undefined {
    return symbolOf(
      cxx.readSymbol(this.handle, NamespaceSymbolSlotBase + 2),
      this.modelOwner,
    );
  }
  get anonNamespaceIndex(): number | undefined {
    return cxx.readSymbolVal(this.handle, NamespaceSymbolSlotBase + 3) as
      number | undefined;
  }
}
/** @category Symbols */
export class ConceptSymbol extends Symbol {
  get declaration(): ConceptDefinitionAST | undefined {
    return astOf(
      cxx.readSymbol(this.handle, ConceptSymbolSlotBase + 0),
      this.modelOwner,
    );
  }
  get templateDeclaration(): TemplateDeclarationAST | undefined {
    return astOf(
      cxx.readSymbol(this.handle, ConceptSymbolSlotBase + 1),
      this.modelOwner,
    );
  }
  get templateParameters(): TemplateParametersSymbol | undefined {
    return symbolOf(
      cxx.readSymbol(this.handle, ConceptSymbolSlotBase + 2),
      this.modelOwner,
    );
  }
  get primaryTemplateSymbol(): ConceptSymbol | undefined {
    return symbolOf(
      cxx.readSymbol(this.handle, ConceptSymbolSlotBase + 3),
      this.modelOwner,
    );
  }
  get templateSpecializationIndex(): number {
    return cxx.readSymbol(this.handle, ConceptSymbolSlotBase + 4);
  }
  get isSpecialization(): boolean {
    return cxx.readSymbol(this.handle, ConceptSymbolSlotBase + 5) !== 0;
  }
  get isTemplatePattern(): boolean {
    return cxx.readSymbol(this.handle, ConceptSymbolSlotBase + 6) !== 0;
  }
  get isExplicitSpecialization(): boolean {
    return cxx.readSymbol(this.handle, ConceptSymbolSlotBase + 7) !== 0;
  }
  get templateArguments(): Iterable<TemplateArgument> {
    return symbolValItems(
      this.modelOwner,
      this.handle,
      ConceptSymbolSlotBase + 8,
      (item: any) => decodeTemplateArgument(item, this.modelOwner),
    );
  }
  get specializations(): Iterable<TemplateSpecialization> {
    return symbolValItems(
      this.modelOwner,
      this.handle,
      ConceptSymbolSlotBase + 9,
      (item: any) => decodeTemplateSpecialization(item, this.modelOwner),
    );
  }
  get externInstantiationDeclarations(): Iterable<
    ReadonlyArray<TemplateArgument>
  > {
    return symbolValItems(
      this.modelOwner,
      this.handle,
      ConceptSymbolSlotBase + 10,
      (item: any) =>
        (item as any[]).map((element: any) =>
          decodeTemplateArgument(element, this.modelOwner),
        ),
    );
  }
}
/** @category Symbols */
export class DeductionGuideSymbol extends Symbol {
  get declaration(): DeductionGuideAST | undefined {
    return astOf(
      cxx.readSymbol(this.handle, DeductionGuideSymbolSlotBase + 0),
      this.modelOwner,
    );
  }
  get templateDeclaration(): TemplateDeclarationAST | undefined {
    return astOf(
      cxx.readSymbol(this.handle, DeductionGuideSymbolSlotBase + 1),
      this.modelOwner,
    );
  }
  get templateParameters(): TemplateParametersSymbol | undefined {
    return symbolOf(
      cxx.readSymbol(this.handle, DeductionGuideSymbolSlotBase + 2),
      this.modelOwner,
    );
  }
  get primaryTemplateSymbol(): DeductionGuideSymbol | undefined {
    return symbolOf(
      cxx.readSymbol(this.handle, DeductionGuideSymbolSlotBase + 3),
      this.modelOwner,
    );
  }
  get templateSpecializationIndex(): number {
    return cxx.readSymbol(this.handle, DeductionGuideSymbolSlotBase + 4);
  }
  get isSpecialization(): boolean {
    return cxx.readSymbol(this.handle, DeductionGuideSymbolSlotBase + 5) !== 0;
  }
  get isTemplatePattern(): boolean {
    return cxx.readSymbol(this.handle, DeductionGuideSymbolSlotBase + 6) !== 0;
  }
  get isExplicitSpecialization(): boolean {
    return cxx.readSymbol(this.handle, DeductionGuideSymbolSlotBase + 7) !== 0;
  }
  get templateArguments(): Iterable<TemplateArgument> {
    return symbolValItems(
      this.modelOwner,
      this.handle,
      DeductionGuideSymbolSlotBase + 8,
      (item: any) => decodeTemplateArgument(item, this.modelOwner),
    );
  }
  get specializations(): Iterable<TemplateSpecialization> {
    return symbolValItems(
      this.modelOwner,
      this.handle,
      DeductionGuideSymbolSlotBase + 9,
      (item: any) => decodeTemplateSpecialization(item, this.modelOwner),
    );
  }
  get externInstantiationDeclarations(): Iterable<
    ReadonlyArray<TemplateArgument>
  > {
    return symbolValItems(
      this.modelOwner,
      this.handle,
      DeductionGuideSymbolSlotBase + 10,
      (item: any) =>
        (item as any[]).map((element: any) =>
          decodeTemplateArgument(element, this.modelOwner),
        ),
    );
  }
  get isExplicit(): boolean {
    return cxx.readSymbol(this.handle, DeductionGuideSymbolSlotBase + 11) !== 0;
  }
}
/** @category Symbols */
export class BaseClassSymbol extends Symbol {
  get isVirtual(): boolean {
    return cxx.readSymbol(this.handle, BaseClassSymbolSlotBase + 0) !== 0;
  }
  get symbol(): Symbol | undefined {
    return symbolOf(
      cxx.readSymbol(this.handle, BaseClassSymbolSlotBase + 1),
      this.modelOwner,
    );
  }
}
/** @category Symbols */
export class InjectedClassNameSymbol extends Symbol {
  get classSymbol(): ClassSymbol | undefined {
    return symbolOf(
      cxx.readSymbol(this.handle, InjectedClassNameSymbolSlotBase + 0),
      this.modelOwner,
    );
  }
}
/** @category Symbols */
export class UnresolvedSymbol extends Symbol {}
/** @category Symbols */
export class ClassSymbol extends ScopeSymbol {
  get canonical(): ClassSymbol | undefined {
    return symbolOf(
      cxx.readSymbol(this.handle, ClassSymbolSlotBase + 0),
      this.modelOwner,
    );
  }
  get definition(): ClassSymbol | undefined {
    return symbolOf(
      cxx.readSymbol(this.handle, ClassSymbolSlotBase + 1),
      this.modelOwner,
    );
  }
  get declaration(): AST | undefined {
    return astOf(
      cxx.readSymbol(this.handle, ClassSymbolSlotBase + 2),
      this.modelOwner,
    );
  }
  get templateDeclaration(): TemplateDeclarationAST | undefined {
    return astOf(
      cxx.readSymbol(this.handle, ClassSymbolSlotBase + 3),
      this.modelOwner,
    );
  }
  get templateParameters(): TemplateParametersSymbol | undefined {
    return symbolOf(
      cxx.readSymbol(this.handle, ClassSymbolSlotBase + 4),
      this.modelOwner,
    );
  }
  get primaryTemplateSymbol(): ClassSymbol | undefined {
    return symbolOf(
      cxx.readSymbol(this.handle, ClassSymbolSlotBase + 5),
      this.modelOwner,
    );
  }
  get templateSpecializationIndex(): number {
    return cxx.readSymbol(this.handle, ClassSymbolSlotBase + 6);
  }
  get isSpecialization(): boolean {
    return cxx.readSymbol(this.handle, ClassSymbolSlotBase + 7) !== 0;
  }
  get isTemplatePattern(): boolean {
    return cxx.readSymbol(this.handle, ClassSymbolSlotBase + 8) !== 0;
  }
  get isExplicitSpecialization(): boolean {
    return cxx.readSymbol(this.handle, ClassSymbolSlotBase + 9) !== 0;
  }
  get templateArguments(): Iterable<TemplateArgument> {
    return symbolValItems(
      this.modelOwner,
      this.handle,
      ClassSymbolSlotBase + 10,
      (item: any) => decodeTemplateArgument(item, this.modelOwner),
    );
  }
  get specializations(): Iterable<TemplateSpecialization> {
    return symbolValItems(
      this.modelOwner,
      this.handle,
      ClassSymbolSlotBase + 11,
      (item: any) => decodeTemplateSpecialization(item, this.modelOwner),
    );
  }
  get externInstantiationDeclarations(): Iterable<
    ReadonlyArray<TemplateArgument>
  > {
    return symbolValItems(
      this.modelOwner,
      this.handle,
      ClassSymbolSlotBase + 12,
      (item: any) =>
        (item as any[]).map((element: any) =>
          decodeTemplateArgument(element, this.modelOwner),
        ),
    );
  }
  get canonicalOrNull(): ClassSymbol | undefined {
    return symbolOf(
      cxx.readSymbol(this.handle, ClassSymbolSlotBase + 13),
      this.modelOwner,
    );
  }
  get resolvedDefinition(): ClassSymbol | undefined {
    return symbolOf(
      cxx.readSymbol(this.handle, ClassSymbolSlotBase + 14),
      this.modelOwner,
    );
  }
  get redeclarations(): Iterable<ClassSymbol | undefined> {
    return symbolItems(
      this.modelOwner,
      this.handle,
      ClassSymbolSlotBase + 15,
      (item: any) => symbolOf(item, this.modelOwner),
    );
  }
  get declarations(): Iterable<ClassSymbol | undefined> {
    return symbolItems(
      this.modelOwner,
      this.handle,
      ClassSymbolSlotBase + 16,
      (item: any) => symbolOf(item, this.modelOwner),
    );
  }
  get instantiationSubstitutionDepth(): number {
    return cxx.readSymbol(this.handle, ClassSymbolSlotBase + 17);
  }
  get instantiationSubstitutionArguments(): Iterable<TemplateArgument> {
    return symbolValItems(
      this.modelOwner,
      this.handle,
      ClassSymbolSlotBase + 18,
      (item: any) => decodeTemplateArgument(item, this.modelOwner),
    );
  }
  get firstNonFriendDeclarationLocation(): Token | undefined {
    return Token.from(
      cxx.readSymbol(this.handle, ClassSymbolSlotBase + 19),
      this.modelOwner,
    );
  }
  get isUnion(): boolean {
    return cxx.readSymbol(this.handle, ClassSymbolSlotBase + 20) !== 0;
  }
  get anonymousVariable(): VariableSymbol | undefined {
    return symbolOf(
      cxx.readSymbol(this.handle, ClassSymbolSlotBase + 21),
      this.modelOwner,
    );
  }
  get baseClasses(): Iterable<BaseClassSymbol | undefined> {
    return symbolItems(
      this.modelOwner,
      this.handle,
      ClassSymbolSlotBase + 22,
      (item: any) => symbolOf(item, this.modelOwner),
    );
  }
  get constructors(): Iterable<FunctionSymbol | undefined> {
    return symbolItems(
      this.modelOwner,
      this.handle,
      ClassSymbolSlotBase + 23,
      (item: any) => symbolOf(item, this.modelOwner),
    );
  }
  get declaredConstructors(): Iterable<FunctionSymbol | undefined> {
    return symbolItems(
      this.modelOwner,
      this.handle,
      ClassSymbolSlotBase + 24,
      (item: any) => symbolOf(item, this.modelOwner),
    );
  }
  get constructorOverloadSet(): OverloadSetSymbol | undefined {
    return symbolOf(
      cxx.readSymbol(this.handle, ClassSymbolSlotBase + 25),
      this.modelOwner,
    );
  }
  get deductionGuides(): Iterable<DeductionGuideSymbol | undefined> {
    return symbolItems(
      this.modelOwner,
      this.handle,
      ClassSymbolSlotBase + 26,
      (item: any) => symbolOf(item, this.modelOwner),
    );
  }
  get conversionFunctions(): Iterable<FunctionSymbol | undefined> {
    return symbolItems(
      this.modelOwner,
      this.handle,
      ClassSymbolSlotBase + 27,
      (item: any) => symbolOf(item, this.modelOwner),
    );
  }
  get implicitConversionFunctions(): Iterable<FunctionSymbol | undefined> {
    return symbolItems(
      this.modelOwner,
      this.handle,
      ClassSymbolSlotBase + 28,
      (item: any) => symbolOf(item, this.modelOwner),
    );
  }
  get visibleConversionFunctions(): Iterable<FunctionSymbol | undefined> {
    return symbolItems(
      this.modelOwner,
      this.handle,
      ClassSymbolSlotBase + 29,
      (item: any) => symbolOf(item, this.modelOwner),
    );
  }
  get destructor(): FunctionSymbol | undefined {
    return symbolOf(
      cxx.readSymbol(this.handle, ClassSymbolSlotBase + 30),
      this.modelOwner,
    );
  }
  get prospectiveDestructors(): Iterable<FunctionSymbol | undefined> {
    return symbolItems(
      this.modelOwner,
      this.handle,
      ClassSymbolSlotBase + 31,
      (item: any) => symbolOf(item, this.modelOwner),
    );
  }
  get selectedDestructor(): FunctionSymbol | undefined {
    return symbolOf(
      cxx.readSymbol(this.handle, ClassSymbolSlotBase + 32),
      this.modelOwner,
    );
  }
  get defaultConstructor(): FunctionSymbol | undefined {
    return symbolOf(
      cxx.readSymbol(this.handle, ClassSymbolSlotBase + 33),
      this.modelOwner,
    );
  }
  get copyConstructor(): FunctionSymbol | undefined {
    return symbolOf(
      cxx.readSymbol(this.handle, ClassSymbolSlotBase + 34),
      this.modelOwner,
    );
  }
  get moveConstructor(): FunctionSymbol | undefined {
    return symbolOf(
      cxx.readSymbol(this.handle, ClassSymbolSlotBase + 35),
      this.modelOwner,
    );
  }
  get copyAssignmentOperator(): FunctionSymbol | undefined {
    return symbolOf(
      cxx.readSymbol(this.handle, ClassSymbolSlotBase + 36),
      this.modelOwner,
    );
  }
  get moveAssignmentOperator(): FunctionSymbol | undefined {
    return symbolOf(
      cxx.readSymbol(this.handle, ClassSymbolSlotBase + 37),
      this.modelOwner,
    );
  }
  get hasUserDeclaredConstructors(): boolean {
    return cxx.readSymbol(this.handle, ClassSymbolSlotBase + 38) !== 0;
  }
  get hasInheritedConstructors(): boolean {
    return cxx.readSymbol(this.handle, ClassSymbolSlotBase + 39) !== 0;
  }
  get hasVirtualFunctions(): boolean {
    return cxx.readSymbol(this.handle, ClassSymbolSlotBase + 40) !== 0;
  }
  get hasVirtualBaseClasses(): boolean {
    return cxx.readSymbol(this.handle, ClassSymbolSlotBase + 41) !== 0;
  }
  get convertingConstructors(): Iterable<FunctionSymbol | undefined> {
    return symbolItems(
      this.modelOwner,
      this.handle,
      ClassSymbolSlotBase + 42,
      (item: any) => symbolOf(item, this.modelOwner),
    );
  }
  get isFinal(): boolean {
    return cxx.readSymbol(this.handle, ClassSymbolSlotBase + 43) !== 0;
  }
  get isComplete(): boolean {
    return cxx.readSymbol(this.handle, ClassSymbolSlotBase + 44) !== 0;
  }
  get isFriend(): boolean {
    return cxx.readSymbol(this.handle, ClassSymbolSlotBase + 45) !== 0;
  }
  get isPolymorphic(): boolean {
    return cxx.readSymbol(this.handle, ClassSymbolSlotBase + 46) !== 0;
  }
  get isAbstract(): boolean {
    return cxx.readSymbol(this.handle, ClassSymbolSlotBase + 47) !== 0;
  }
  get hasVirtualDestructor(): boolean {
    return cxx.readSymbol(this.handle, ClassSymbolSlotBase + 48) !== 0;
  }
  get hasNonDependentFriendDeclaration(): boolean {
    return cxx.readSymbol(this.handle, ClassSymbolSlotBase + 49) !== 0;
  }
  get sizeInBytes(): number {
    return cxx.readSymbol(this.handle, ClassSymbolSlotBase + 50);
  }
  get alignment(): number {
    return cxx.readSymbol(this.handle, ClassSymbolSlotBase + 51);
  }
  get explicitAlignment(): number {
    return cxx.readSymbol(this.handle, ClassSymbolSlotBase + 52);
  }
  get packAlignment(): number {
    return cxx.readSymbol(this.handle, ClassSymbolSlotBase + 53);
  }
  get friends(): Iterable<Friend> {
    return symbolValItems(
      this.modelOwner,
      this.handle,
      ClassSymbolSlotBase + 54,
      (item: any) => decodeFriend(item, this.modelOwner),
    );
  }
  get baseClassRepetition(): ClassSymbol_BaseClassRepetition {
    return decodeClassSymbol_BaseClassRepetition(
      cxx.readSymbolVal(this.handle, ClassSymbolSlotBase + 55),
      this.modelOwner,
    );
  }
  get flags(): number {
    return cxx.readSymbol(this.handle, ClassSymbolSlotBase + 56);
  }
  get hasVirtualBaseSubobjects(): boolean {
    return cxx.readSymbol(this.handle, ClassSymbolSlotBase + 57) !== 0;
  }
  get vtableLayout(): VTableLayout | undefined {
    return optionalOf(
      cxx.readSymbolVal(this.handle, ClassSymbolSlotBase + 58),
      (item: any) => decodeVTableLayout(item, this.modelOwner),
    );
  }
  get isClosureType(): boolean {
    return cxx.readSymbol(this.handle, ClassSymbolSlotBase + 59) !== 0;
  }
  get isConstevalBlockClosure(): boolean {
    return cxx.readSymbol(this.handle, ClassSymbolSlotBase + 60) !== 0;
  }
  get hasLambdaCapture(): boolean {
    return cxx.readSymbol(this.handle, ClassSymbolSlotBase + 61) !== 0;
  }
  get capturedThisField(): FieldSymbol | undefined {
    return symbolOf(
      cxx.readSymbol(this.handle, ClassSymbolSlotBase + 62),
      this.modelOwner,
    );
  }
  get functionCallOperator(): FunctionSymbol | undefined {
    return symbolOf(
      cxx.readSymbol(this.handle, ClassSymbolSlotBase + 63),
      this.modelOwner,
    );
  }
  get closureLambda(): LambdaSymbol | undefined {
    return symbolOf(
      cxx.readSymbol(this.handle, ClassSymbolSlotBase + 64),
      this.modelOwner,
    );
  }
  get isLocalClass(): boolean {
    return cxx.readSymbol(this.handle, ClassSymbolSlotBase + 65) !== 0;
  }
  get definingPattern(): ClassSymbol | undefined {
    return symbolOf(
      cxx.readSymbol(this.handle, ClassSymbolSlotBase + 66),
      this.modelOwner,
    );
  }
  get instantiationTemplate(): ClassSymbol | undefined {
    return symbolOf(
      cxx.readSymbol(this.handle, ClassSymbolSlotBase + 67),
      this.modelOwner,
    );
  }
  get templatePattern(): ClassSymbol | undefined {
    return symbolOf(
      cxx.readSymbol(this.handle, ClassSymbolSlotBase + 68),
      this.modelOwner,
    );
  }
  get expandedTemplateArguments(): Iterable<TemplateArgument> {
    return symbolValItems(
      this.modelOwner,
      this.handle,
      ClassSymbolSlotBase + 69,
      (item: any) => decodeTemplateArgument(item, this.modelOwner),
    );
  }
  get expandedTemplateArgumentTexts(): Iterable<string> {
    return symbolStringItems(
      this.modelOwner,
      this.handle,
      ClassSymbolSlotBase + 70,
      (item: any) => item,
    );
  }
}
/** @category Symbols */
export class EnumSymbol extends ScopeSymbol {
  get declaration(): EnumSpecifierAST | undefined {
    return astOf(
      cxx.readSymbol(this.handle, EnumSymbolSlotBase + 0),
      this.modelOwner,
    );
  }
  get templateDeclaration(): TemplateDeclarationAST | undefined {
    return astOf(
      cxx.readSymbol(this.handle, EnumSymbolSlotBase + 1),
      this.modelOwner,
    );
  }
  get templateParameters(): TemplateParametersSymbol | undefined {
    return symbolOf(
      cxx.readSymbol(this.handle, EnumSymbolSlotBase + 2),
      this.modelOwner,
    );
  }
  get primaryTemplateSymbol(): EnumSymbol | undefined {
    return symbolOf(
      cxx.readSymbol(this.handle, EnumSymbolSlotBase + 3),
      this.modelOwner,
    );
  }
  get templateSpecializationIndex(): number {
    return cxx.readSymbol(this.handle, EnumSymbolSlotBase + 4);
  }
  get isSpecialization(): boolean {
    return cxx.readSymbol(this.handle, EnumSymbolSlotBase + 5) !== 0;
  }
  get isTemplatePattern(): boolean {
    return cxx.readSymbol(this.handle, EnumSymbolSlotBase + 6) !== 0;
  }
  get isExplicitSpecialization(): boolean {
    return cxx.readSymbol(this.handle, EnumSymbolSlotBase + 7) !== 0;
  }
  get templateArguments(): Iterable<TemplateArgument> {
    return symbolValItems(
      this.modelOwner,
      this.handle,
      EnumSymbolSlotBase + 8,
      (item: any) => decodeTemplateArgument(item, this.modelOwner),
    );
  }
  get specializations(): Iterable<TemplateSpecialization> {
    return symbolValItems(
      this.modelOwner,
      this.handle,
      EnumSymbolSlotBase + 9,
      (item: any) => decodeTemplateSpecialization(item, this.modelOwner),
    );
  }
  get externInstantiationDeclarations(): Iterable<
    ReadonlyArray<TemplateArgument>
  > {
    return symbolValItems(
      this.modelOwner,
      this.handle,
      EnumSymbolSlotBase + 10,
      (item: any) =>
        (item as any[]).map((element: any) =>
          decodeTemplateArgument(element, this.modelOwner),
        ),
    );
  }
  get hasFixedUnderlyingType(): boolean {
    return cxx.readSymbol(this.handle, EnumSymbolSlotBase + 11) !== 0;
  }
  get isDefined(): boolean {
    return cxx.readSymbol(this.handle, EnumSymbolSlotBase + 12) !== 0;
  }
  get underlyingType(): Type | undefined {
    return typeOf(
      cxx.readSymbol(this.handle, EnumSymbolSlotBase + 13),
      this.modelOwner,
    );
  }
  get promotionType(): Type | undefined {
    return typeOf(
      cxx.readSymbol(this.handle, EnumSymbolSlotBase + 14),
      this.modelOwner,
    );
  }
}
/** @category Symbols */
export class ScopedEnumSymbol extends ScopeSymbol {
  get declaration(): EnumSpecifierAST | undefined {
    return astOf(
      cxx.readSymbol(this.handle, ScopedEnumSymbolSlotBase + 0),
      this.modelOwner,
    );
  }
  get templateDeclaration(): TemplateDeclarationAST | undefined {
    return astOf(
      cxx.readSymbol(this.handle, ScopedEnumSymbolSlotBase + 1),
      this.modelOwner,
    );
  }
  get templateParameters(): TemplateParametersSymbol | undefined {
    return symbolOf(
      cxx.readSymbol(this.handle, ScopedEnumSymbolSlotBase + 2),
      this.modelOwner,
    );
  }
  get primaryTemplateSymbol(): ScopedEnumSymbol | undefined {
    return symbolOf(
      cxx.readSymbol(this.handle, ScopedEnumSymbolSlotBase + 3),
      this.modelOwner,
    );
  }
  get templateSpecializationIndex(): number {
    return cxx.readSymbol(this.handle, ScopedEnumSymbolSlotBase + 4);
  }
  get isSpecialization(): boolean {
    return cxx.readSymbol(this.handle, ScopedEnumSymbolSlotBase + 5) !== 0;
  }
  get isTemplatePattern(): boolean {
    return cxx.readSymbol(this.handle, ScopedEnumSymbolSlotBase + 6) !== 0;
  }
  get isExplicitSpecialization(): boolean {
    return cxx.readSymbol(this.handle, ScopedEnumSymbolSlotBase + 7) !== 0;
  }
  get templateArguments(): Iterable<TemplateArgument> {
    return symbolValItems(
      this.modelOwner,
      this.handle,
      ScopedEnumSymbolSlotBase + 8,
      (item: any) => decodeTemplateArgument(item, this.modelOwner),
    );
  }
  get specializations(): Iterable<TemplateSpecialization> {
    return symbolValItems(
      this.modelOwner,
      this.handle,
      ScopedEnumSymbolSlotBase + 9,
      (item: any) => decodeTemplateSpecialization(item, this.modelOwner),
    );
  }
  get externInstantiationDeclarations(): Iterable<
    ReadonlyArray<TemplateArgument>
  > {
    return symbolValItems(
      this.modelOwner,
      this.handle,
      ScopedEnumSymbolSlotBase + 10,
      (item: any) =>
        (item as any[]).map((element: any) =>
          decodeTemplateArgument(element, this.modelOwner),
        ),
    );
  }
  get underlyingType(): Type | undefined {
    return typeOf(
      cxx.readSymbol(this.handle, ScopedEnumSymbolSlotBase + 11),
      this.modelOwner,
    );
  }
  get isDefined(): boolean {
    return cxx.readSymbol(this.handle, ScopedEnumSymbolSlotBase + 12) !== 0;
  }
}
/** @category Symbols */
export class FunctionSymbol extends ScopeSymbol {
  get canonical(): FunctionSymbol | undefined {
    return symbolOf(
      cxx.readSymbol(this.handle, FunctionSymbolSlotBase + 0),
      this.modelOwner,
    );
  }
  get definition(): FunctionSymbol | undefined {
    return symbolOf(
      cxx.readSymbol(this.handle, FunctionSymbolSlotBase + 1),
      this.modelOwner,
    );
  }
  get declaration(): FunctionDefinitionAST | undefined {
    return astOf(
      cxx.readSymbol(this.handle, FunctionSymbolSlotBase + 2),
      this.modelOwner,
    );
  }
  get templateDeclaration(): TemplateDeclarationAST | undefined {
    return astOf(
      cxx.readSymbol(this.handle, FunctionSymbolSlotBase + 3),
      this.modelOwner,
    );
  }
  get templateParameters(): TemplateParametersSymbol | undefined {
    return symbolOf(
      cxx.readSymbol(this.handle, FunctionSymbolSlotBase + 4),
      this.modelOwner,
    );
  }
  get primaryTemplateSymbol(): FunctionSymbol | undefined {
    return symbolOf(
      cxx.readSymbol(this.handle, FunctionSymbolSlotBase + 5),
      this.modelOwner,
    );
  }
  get templateSpecializationIndex(): number {
    return cxx.readSymbol(this.handle, FunctionSymbolSlotBase + 6);
  }
  get isSpecialization(): boolean {
    return cxx.readSymbol(this.handle, FunctionSymbolSlotBase + 7) !== 0;
  }
  get isTemplatePattern(): boolean {
    return cxx.readSymbol(this.handle, FunctionSymbolSlotBase + 8) !== 0;
  }
  get isExplicitSpecialization(): boolean {
    return cxx.readSymbol(this.handle, FunctionSymbolSlotBase + 9) !== 0;
  }
  get templateArguments(): Iterable<TemplateArgument> {
    return symbolValItems(
      this.modelOwner,
      this.handle,
      FunctionSymbolSlotBase + 10,
      (item: any) => decodeTemplateArgument(item, this.modelOwner),
    );
  }
  get specializations(): Iterable<TemplateSpecialization> {
    return symbolValItems(
      this.modelOwner,
      this.handle,
      FunctionSymbolSlotBase + 11,
      (item: any) => decodeTemplateSpecialization(item, this.modelOwner),
    );
  }
  get externInstantiationDeclarations(): Iterable<
    ReadonlyArray<TemplateArgument>
  > {
    return symbolValItems(
      this.modelOwner,
      this.handle,
      FunctionSymbolSlotBase + 12,
      (item: any) =>
        (item as any[]).map((element: any) =>
          decodeTemplateArgument(element, this.modelOwner),
        ),
    );
  }
  get canonicalOrNull(): FunctionSymbol | undefined {
    return symbolOf(
      cxx.readSymbol(this.handle, FunctionSymbolSlotBase + 13),
      this.modelOwner,
    );
  }
  get resolvedDefinition(): FunctionSymbol | undefined {
    return symbolOf(
      cxx.readSymbol(this.handle, FunctionSymbolSlotBase + 14),
      this.modelOwner,
    );
  }
  get redeclarations(): Iterable<FunctionSymbol | undefined> {
    return symbolItems(
      this.modelOwner,
      this.handle,
      FunctionSymbolSlotBase + 15,
      (item: any) => symbolOf(item, this.modelOwner),
    );
  }
  get declarations(): Iterable<FunctionSymbol | undefined> {
    return symbolItems(
      this.modelOwner,
      this.handle,
      FunctionSymbolSlotBase + 16,
      (item: any) => symbolOf(item, this.modelOwner),
    );
  }
  get functionParameters(): FunctionParametersSymbol | undefined {
    return symbolOf(
      cxx.readSymbol(this.handle, FunctionSymbolSlotBase + 17),
      this.modelOwner,
    );
  }
  get returnTypeSyntax(): AST | undefined {
    return astOf(
      cxx.readSymbol(this.handle, FunctionSymbolSlotBase + 18),
      this.modelOwner,
    );
  }
  get isDefined(): boolean {
    return cxx.readSymbol(this.handle, FunctionSymbolSlotBase + 19) !== 0;
  }
  get isStatic(): boolean {
    return cxx.readSymbol(this.handle, FunctionSymbolSlotBase + 20) !== 0;
  }
  get isExtern(): boolean {
    return cxx.readSymbol(this.handle, FunctionSymbolSlotBase + 21) !== 0;
  }
  get isFriend(): boolean {
    return cxx.readSymbol(this.handle, FunctionSymbolSlotBase + 22) !== 0;
  }
  get isImplicitObjectMemberFunction(): boolean {
    return cxx.readSymbol(this.handle, FunctionSymbolSlotBase + 23) !== 0;
  }
  get isNonStaticMemberFunction(): boolean {
    return cxx.readSymbol(this.handle, FunctionSymbolSlotBase + 24) !== 0;
  }
  get hasImplicitObjectParameter(): boolean {
    return cxx.readSymbol(this.handle, FunctionSymbolSlotBase + 25) !== 0;
  }
  get hasExplicitObjectParameter(): boolean {
    return cxx.readSymbol(this.handle, FunctionSymbolSlotBase + 26) !== 0;
  }
  get explicitObjectParameter(): ParameterSymbol | undefined {
    return symbolOf(
      cxx.readSymbol(this.handle, FunctionSymbolSlotBase + 27),
      this.modelOwner,
    );
  }
  get parameters(): Iterable<ParameterSymbol | undefined> {
    return symbolItems(
      this.modelOwner,
      this.handle,
      FunctionSymbolSlotBase + 28,
      (item: any) => symbolOf(item, this.modelOwner),
    );
  }
  get kernelWorkgroupSize(): KernelWorkgroupSize | undefined {
    return cxx.readSymbolVal(this.handle, FunctionSymbolSlotBase + 29) as
      KernelWorkgroupSize | undefined;
  }
  get isConstexpr(): boolean {
    return cxx.readSymbol(this.handle, FunctionSymbolSlotBase + 30) !== 0;
  }
  get isConsteval(): boolean {
    return cxx.readSymbol(this.handle, FunctionSymbolSlotBase + 31) !== 0;
  }
  get isInline(): boolean {
    return cxx.readSymbol(this.handle, FunctionSymbolSlotBase + 32) !== 0;
  }
  get isVirtual(): boolean {
    return cxx.readSymbol(this.handle, FunctionSymbolSlotBase + 33) !== 0;
  }
  get isExplicit(): boolean {
    return cxx.readSymbol(this.handle, FunctionSymbolSlotBase + 34) !== 0;
  }
  get isDeleted(): boolean {
    return cxx.readSymbol(this.handle, FunctionSymbolSlotBase + 35) !== 0;
  }
  get isDefaulted(): boolean {
    return cxx.readSymbol(this.handle, FunctionSymbolSlotBase + 36) !== 0;
  }
  get isImplicitlyDeclared(): boolean {
    return cxx.readSymbol(this.handle, FunctionSymbolSlotBase + 37) !== 0;
  }
  get isPure(): boolean {
    return cxx.readSymbol(this.handle, FunctionSymbolSlotBase + 38) !== 0;
  }
  get isOverride(): boolean {
    return cxx.readSymbol(this.handle, FunctionSymbolSlotBase + 39) !== 0;
  }
  get isFinal(): boolean {
    return cxx.readSymbol(this.handle, FunctionSymbolSlotBase + 40) !== 0;
  }
  get hasNoPrototype(): boolean {
    return cxx.readSymbol(this.handle, FunctionSymbolSlotBase + 41) !== 0;
  }
  get hasExceptionSpecifier(): boolean {
    return cxx.readSymbol(this.handle, FunctionSymbolSlotBase + 42) !== 0;
  }
  get isDefinitionRequired(): boolean {
    return cxx.readSymbol(this.handle, FunctionSymbolSlotBase + 43) !== 0;
  }
  get isNoReturn(): boolean {
    return cxx.readSymbol(this.handle, FunctionSymbolSlotBase + 44) !== 0;
  }
  get builtinKind(): BuiltinFunctionKind {
    return builtinFunctionKindNames[
      cxx.readSymbol(this.handle, FunctionSymbolSlotBase + 45)
    ]!;
  }
  get trailingRequiresClause(): RequiresClauseAST | undefined {
    return astOf(
      cxx.readSymbol(this.handle, FunctionSymbolSlotBase + 46),
      this.modelOwner,
    );
  }
  get enableIfConditions(): Iterable<ExpressionAST | undefined> {
    return symbolItems(
      this.modelOwner,
      this.handle,
      FunctionSymbolSlotBase + 47,
      (item: any) => astOf(item, this.modelOwner),
    );
  }
  get isConstructor(): boolean {
    return cxx.readSymbol(this.handle, FunctionSymbolSlotBase + 48) !== 0;
  }
  get isDestructor(): boolean {
    return cxx.readSymbol(this.handle, FunctionSymbolSlotBase + 49) !== 0;
  }
  get languageLinkage(): LanguageKind {
    return languageKindNames[
      cxx.readSymbol(this.handle, FunctionSymbolSlotBase + 50)
    ]!;
  }
  get hasCLinkage(): boolean {
    return cxx.readSymbol(this.handle, FunctionSymbolSlotBase + 51) !== 0;
  }
  get externalName(): Identifier | undefined {
    return nameOf(
      cxx.readSymbol(this.handle, FunctionSymbolSlotBase + 52),
      this.modelOwner,
    );
  }
  get aliasName(): Identifier | undefined {
    return nameOf(
      cxx.readSymbol(this.handle, FunctionSymbolSlotBase + 53),
      this.modelOwner,
    );
  }
  get hasHiddenVisibility(): boolean {
    return cxx.readSymbol(this.handle, FunctionSymbolSlotBase + 54) !== 0;
  }
  get importModule(): Identifier | undefined {
    return nameOf(
      cxx.readSymbol(this.handle, FunctionSymbolSlotBase + 55),
      this.modelOwner,
    );
  }
  get importName(): Identifier | undefined {
    return nameOf(
      cxx.readSymbol(this.handle, FunctionSymbolSlotBase + 56),
      this.modelOwner,
    );
  }
  get exportName(): Identifier | undefined {
    return nameOf(
      cxx.readSymbol(this.handle, FunctionSymbolSlotBase + 57),
      this.modelOwner,
    );
  }
  get hasPendingBody(): boolean {
    return cxx.readSymbol(this.handle, FunctionSymbolSlotBase + 58) !== 0;
  }
  get hasUninstantiatedBody(): boolean {
    return cxx.readSymbol(this.handle, FunctionSymbolSlotBase + 59) !== 0;
  }
  get isExplicitlySpecialized(): boolean {
    return cxx.readSymbol(this.handle, FunctionSymbolSlotBase + 60) !== 0;
  }
  get pendingBody(): PendingInstantiation | undefined {
    return optionalOf(
      cxx.readSymbolVal(this.handle, FunctionSymbolSlotBase + 61),
      (item: any) => decodePendingInstantiation(item, this.modelOwner),
    );
  }
  get hasDeferredImplicitExceptionSpecification(): boolean {
    return cxx.readSymbol(this.handle, FunctionSymbolSlotBase + 62) !== 0;
  }
  get hasDeferredDeletion(): boolean {
    return cxx.readSymbol(this.handle, FunctionSymbolSlotBase + 63) !== 0;
  }
  get pendingExceptionSpecification(): PendingInstantiation | undefined {
    return optionalOf(
      cxx.readSymbolVal(this.handle, FunctionSymbolSlotBase + 64),
      (item: any) => decodePendingInstantiation(item, this.modelOwner),
    );
  }
  get vtableSlotIndex(): number {
    return cxx.readSymbol(this.handle, FunctionSymbolSlotBase + 65);
  }
  get constructorPriority(): number | undefined {
    return cxx.readSymbolVal(this.handle, FunctionSymbolSlotBase + 66) as
      number | undefined;
  }
  get destructorPriority(): number | undefined {
    return cxx.readSymbolVal(this.handle, FunctionSymbolSlotBase + 67) as
      number | undefined;
  }
  get overriddenFunctions(): Iterable<FunctionSymbol | undefined> {
    return symbolItems(
      this.modelOwner,
      this.handle,
      FunctionSymbolSlotBase + 68,
      (item: any) => symbolOf(item, this.modelOwner),
    );
  }
  get constructorInitializers():
    Iterable<MemInitializerAST | undefined> | undefined {
    return optionalOf(
      cxx.readSymbolVal(this.handle, FunctionSymbolSlotBase + 69),
      (item: any) =>
        listOf(this.modelOwner, item, (item: any) =>
          astOf(item, this.modelOwner),
        ),
    );
  }
  get delegatingConstructor(): FunctionSymbol | undefined {
    return symbolOf(
      cxx.readSymbol(this.handle, FunctionSymbolSlotBase + 70),
      this.modelOwner,
    );
  }
  get completeObjectVariant(): FunctionSymbol | undefined {
    return symbolOf(
      cxx.readSymbol(this.handle, FunctionSymbolSlotBase + 71),
      this.modelOwner,
    );
  }
  get deletingDtorVariant(): FunctionSymbol | undefined {
    return symbolOf(
      cxx.readSymbol(this.handle, FunctionSymbolSlotBase + 72),
      this.modelOwner,
    );
  }
  get structorPrincipal(): FunctionSymbol | undefined {
    return symbolOf(
      cxx.readSymbol(this.handle, FunctionSymbolSlotBase + 73),
      this.modelOwner,
    );
  }
  get isStructorVariant(): boolean {
    return cxx.readSymbol(this.handle, FunctionSymbolSlotBase + 74) !== 0;
  }
  get isStructor(): boolean {
    return cxx.readSymbol(this.handle, FunctionSymbolSlotBase + 75) !== 0;
  }
  get hasBaseObjectVariant(): boolean {
    return cxx.readSymbol(this.handle, FunctionSymbolSlotBase + 76) !== 0;
  }
  get inheritedConstructor(): FunctionSymbol | undefined {
    return symbolOf(
      cxx.readSymbol(this.handle, FunctionSymbolSlotBase + 77),
      this.modelOwner,
    );
  }
  get inheritedConstructorOrigin(): FunctionSymbol | undefined {
    return symbolOf(
      cxx.readSymbol(this.handle, FunctionSymbolSlotBase + 78),
      this.modelOwner,
    );
  }
  get omitsInheritedConstructorInvocation(): boolean {
    return cxx.readSymbol(this.handle, FunctionSymbolSlotBase + 79) !== 0;
  }
  get isDeletingDtorVariant(): boolean {
    return cxx.readSymbol(this.handle, FunctionSymbolSlotBase + 80) !== 0;
  }
  get hostScope(): ScopeSymbol | undefined {
    return symbolOf(
      cxx.readSymbol(this.handle, FunctionSymbolSlotBase + 81),
      this.modelOwner,
    );
  }
  get hasFriendDefaultArgument(): boolean {
    return cxx.readSymbol(this.handle, FunctionSymbolSlotBase + 82) !== 0;
  }
  get hasFriendDefaultTemplateArgument(): boolean {
    return cxx.readSymbol(this.handle, FunctionSymbolSlotBase + 83) !== 0;
  }
}
/** @category Symbols */
export class OverloadSetSymbol extends Symbol {
  get functions(): Iterable<FunctionSymbol | undefined> {
    return symbolItems(
      this.modelOwner,
      this.handle,
      OverloadSetSymbolSlotBase + 0,
      (item: any) => symbolOf(item, this.modelOwner),
    );
  }
  get declaredFunctions(): Iterable<FunctionSymbol | undefined> {
    return symbolItems(
      this.modelOwner,
      this.handle,
      OverloadSetSymbolSlotBase + 1,
      (item: any) => symbolOf(item, this.modelOwner),
    );
  }
  get usingDeclarations(): Iterable<UsingDeclarationSymbol | undefined> {
    return symbolItems(
      this.modelOwner,
      this.handle,
      OverloadSetSymbolSlotBase + 2,
      (item: any) => symbolOf(item, this.modelOwner),
    );
  }
  get hasUnresolvedUsingDeclaration(): boolean {
    return cxx.readSymbol(this.handle, OverloadSetSymbolSlotBase + 3) !== 0;
  }
}
/** @category Symbols */
export class LambdaSymbol extends ScopeSymbol {
  get declaration(): LambdaExpressionAST | undefined {
    return astOf(
      cxx.readSymbol(this.handle, LambdaSymbolSlotBase + 0),
      this.modelOwner,
    );
  }
  get isConstexpr(): boolean {
    return cxx.readSymbol(this.handle, LambdaSymbolSlotBase + 1) !== 0;
  }
  get isConsteval(): boolean {
    return cxx.readSymbol(this.handle, LambdaSymbolSlotBase + 2) !== 0;
  }
  get isMutable(): boolean {
    return cxx.readSymbol(this.handle, LambdaSymbolSlotBase + 3) !== 0;
  }
  get isStatic(): boolean {
    return cxx.readSymbol(this.handle, LambdaSymbolSlotBase + 4) !== 0;
  }
  get isTemplate(): boolean {
    return cxx.readSymbol(this.handle, LambdaSymbolSlotBase + 5) !== 0;
  }
  get isInTemplate(): boolean {
    return cxx.readSymbol(this.handle, LambdaSymbolSlotBase + 6) !== 0;
  }
  get closureType(): ClassSymbol | undefined {
    return symbolOf(
      cxx.readSymbol(this.handle, LambdaSymbolSlotBase + 7),
      this.modelOwner,
    );
  }
  get containingFunction(): FunctionSymbol | undefined {
    return symbolOf(
      cxx.readSymbol(this.handle, LambdaSymbolSlotBase + 8),
      this.modelOwner,
    );
  }
  get thisType(): Type | undefined {
    return typeOf(
      cxx.readSymbol(this.handle, LambdaSymbolSlotBase + 9),
      this.modelOwner,
    );
  }
  get initializerOwner(): Symbol | undefined {
    return symbolOf(
      cxx.readSymbol(this.handle, LambdaSymbolSlotBase + 10),
      this.modelOwner,
    );
  }
  get manglingContext(): Symbol | undefined {
    return symbolOf(
      cxx.readSymbol(this.handle, LambdaSymbolSlotBase + 11),
      this.modelOwner,
    );
  }
  get isThisOdrUsable(): boolean {
    return cxx.readSymbol(this.handle, LambdaSymbolSlotBase + 12) !== 0;
  }
}
/** @category Symbols */
export class BlockLiteralSymbol extends ScopeSymbol {
  get declaration(): BlockLiteralExpressionAST | undefined {
    return astOf(
      cxx.readSymbol(this.handle, BlockLiteralSymbolSlotBase + 0),
      this.modelOwner,
    );
  }
  get functionParameters(): FunctionParametersSymbol | undefined {
    return symbolOf(
      cxx.readSymbol(this.handle, BlockLiteralSymbolSlotBase + 1),
      this.modelOwner,
    );
  }
  get capturedEntities(): Iterable<Symbol | undefined> {
    return symbolItems(
      this.modelOwner,
      this.handle,
      BlockLiteralSymbolSlotBase + 2,
      (item: any) => symbolOf(item, this.modelOwner),
    );
  }
  get capturesThis(): boolean {
    return cxx.readSymbol(this.handle, BlockLiteralSymbolSlotBase + 3) !== 0;
  }
}
/** @category Symbols */
export class FunctionParametersSymbol extends ScopeSymbol {
  get cvQualifiers(): CvQualifiers {
    return cvQualifiersNames[
      cxx.readSymbol(this.handle, FunctionParametersSymbolSlotBase + 0)
    ]!;
  }
  get declaresImplicitObjectMemberFunction(): boolean {
    return (
      cxx.readSymbol(this.handle, FunctionParametersSymbolSlotBase + 1) !== 0
    );
  }
}
/** @category Symbols */
export class TemplateParametersSymbol extends ScopeSymbol {
  get isExplicitTemplateSpecialization(): boolean {
    return (
      cxx.readSymbol(this.handle, TemplateParametersSymbolSlotBase + 0) !== 0
    );
  }
}
/** @category Symbols */
export class BlockSymbol extends ScopeSymbol {
  get isOutermostBlockScope(): boolean {
    return cxx.readSymbol(this.handle, BlockSymbolSlotBase + 0) !== 0;
  }
  get tryBlockScope(): TryBlockScope {
    return tryBlockScopeNames[
      cxx.readSymbol(this.handle, BlockSymbolSlotBase + 1)
    ]!;
  }
}
/** @category Symbols */
export class TypeAliasSymbol extends Symbol {
  get canonical(): TypeAliasSymbol | undefined {
    return symbolOf(
      cxx.readSymbol(this.handle, TypeAliasSymbolSlotBase + 0),
      this.modelOwner,
    );
  }
  get definition(): TypeAliasSymbol | undefined {
    return symbolOf(
      cxx.readSymbol(this.handle, TypeAliasSymbolSlotBase + 1),
      this.modelOwner,
    );
  }
  get declaration(): AliasDeclarationAST | undefined {
    return astOf(
      cxx.readSymbol(this.handle, TypeAliasSymbolSlotBase + 2),
      this.modelOwner,
    );
  }
  get templateDeclaration(): TemplateDeclarationAST | undefined {
    return astOf(
      cxx.readSymbol(this.handle, TypeAliasSymbolSlotBase + 3),
      this.modelOwner,
    );
  }
  get templateParameters(): TemplateParametersSymbol | undefined {
    return symbolOf(
      cxx.readSymbol(this.handle, TypeAliasSymbolSlotBase + 4),
      this.modelOwner,
    );
  }
  get primaryTemplateSymbol(): TypeAliasSymbol | undefined {
    return symbolOf(
      cxx.readSymbol(this.handle, TypeAliasSymbolSlotBase + 5),
      this.modelOwner,
    );
  }
  get templateSpecializationIndex(): number {
    return cxx.readSymbol(this.handle, TypeAliasSymbolSlotBase + 6);
  }
  get isSpecialization(): boolean {
    return cxx.readSymbol(this.handle, TypeAliasSymbolSlotBase + 7) !== 0;
  }
  get isTemplatePattern(): boolean {
    return cxx.readSymbol(this.handle, TypeAliasSymbolSlotBase + 8) !== 0;
  }
  get isExplicitSpecialization(): boolean {
    return cxx.readSymbol(this.handle, TypeAliasSymbolSlotBase + 9) !== 0;
  }
  get templateArguments(): Iterable<TemplateArgument> {
    return symbolValItems(
      this.modelOwner,
      this.handle,
      TypeAliasSymbolSlotBase + 10,
      (item: any) => decodeTemplateArgument(item, this.modelOwner),
    );
  }
  get specializations(): Iterable<TemplateSpecialization> {
    return symbolValItems(
      this.modelOwner,
      this.handle,
      TypeAliasSymbolSlotBase + 11,
      (item: any) => decodeTemplateSpecialization(item, this.modelOwner),
    );
  }
  get externInstantiationDeclarations(): Iterable<
    ReadonlyArray<TemplateArgument>
  > {
    return symbolValItems(
      this.modelOwner,
      this.handle,
      TypeAliasSymbolSlotBase + 12,
      (item: any) =>
        (item as any[]).map((element: any) =>
          decodeTemplateArgument(element, this.modelOwner),
        ),
    );
  }
  get canonicalOrNull(): TypeAliasSymbol | undefined {
    return symbolOf(
      cxx.readSymbol(this.handle, TypeAliasSymbolSlotBase + 13),
      this.modelOwner,
    );
  }
  get resolvedDefinition(): TypeAliasSymbol | undefined {
    return symbolOf(
      cxx.readSymbol(this.handle, TypeAliasSymbolSlotBase + 14),
      this.modelOwner,
    );
  }
  get redeclarations(): Iterable<TypeAliasSymbol | undefined> {
    return symbolItems(
      this.modelOwner,
      this.handle,
      TypeAliasSymbolSlotBase + 15,
      (item: any) => symbolOf(item, this.modelOwner),
    );
  }
  get declarations(): Iterable<TypeAliasSymbol | undefined> {
    return symbolItems(
      this.modelOwner,
      this.handle,
      TypeAliasSymbolSlotBase + 16,
      (item: any) => symbolOf(item, this.modelOwner),
    );
  }
  get writtenTypeId(): TypeIdAST | undefined {
    return astOf(
      cxx.readSymbol(this.handle, TypeAliasSymbolSlotBase + 17),
      this.modelOwner,
    );
  }
}
/** @category Symbols */
export class VariableSymbol extends Symbol {
  get canonical(): VariableSymbol | undefined {
    return symbolOf(
      cxx.readSymbol(this.handle, VariableSymbolSlotBase + 0),
      this.modelOwner,
    );
  }
  get definition(): VariableSymbol | undefined {
    return symbolOf(
      cxx.readSymbol(this.handle, VariableSymbolSlotBase + 1),
      this.modelOwner,
    );
  }
  get typeSpecifier(): SpecifierAST | undefined {
    return astOf(
      cxx.readSymbol(this.handle, VariableSymbolSlotBase + 2),
      this.modelOwner,
    );
  }
  get declaration(): DeclarationAST | undefined {
    return astOf(
      cxx.readSymbol(this.handle, VariableSymbolSlotBase + 3),
      this.modelOwner,
    );
  }
  get templateDeclaration(): TemplateDeclarationAST | undefined {
    return astOf(
      cxx.readSymbol(this.handle, VariableSymbolSlotBase + 4),
      this.modelOwner,
    );
  }
  get templateParameters(): TemplateParametersSymbol | undefined {
    return symbolOf(
      cxx.readSymbol(this.handle, VariableSymbolSlotBase + 5),
      this.modelOwner,
    );
  }
  get primaryTemplateSymbol(): VariableSymbol | undefined {
    return symbolOf(
      cxx.readSymbol(this.handle, VariableSymbolSlotBase + 6),
      this.modelOwner,
    );
  }
  get templateSpecializationIndex(): number {
    return cxx.readSymbol(this.handle, VariableSymbolSlotBase + 7);
  }
  get isSpecialization(): boolean {
    return cxx.readSymbol(this.handle, VariableSymbolSlotBase + 8) !== 0;
  }
  get isTemplatePattern(): boolean {
    return cxx.readSymbol(this.handle, VariableSymbolSlotBase + 9) !== 0;
  }
  get isExplicitSpecialization(): boolean {
    return cxx.readSymbol(this.handle, VariableSymbolSlotBase + 10) !== 0;
  }
  get templateArguments(): Iterable<TemplateArgument> {
    return symbolValItems(
      this.modelOwner,
      this.handle,
      VariableSymbolSlotBase + 11,
      (item: any) => decodeTemplateArgument(item, this.modelOwner),
    );
  }
  get specializations(): Iterable<TemplateSpecialization> {
    return symbolValItems(
      this.modelOwner,
      this.handle,
      VariableSymbolSlotBase + 12,
      (item: any) => decodeTemplateSpecialization(item, this.modelOwner),
    );
  }
  get externInstantiationDeclarations(): Iterable<
    ReadonlyArray<TemplateArgument>
  > {
    return symbolValItems(
      this.modelOwner,
      this.handle,
      VariableSymbolSlotBase + 13,
      (item: any) =>
        (item as any[]).map((element: any) =>
          decodeTemplateArgument(element, this.modelOwner),
        ),
    );
  }
  get canonicalOrNull(): VariableSymbol | undefined {
    return symbolOf(
      cxx.readSymbol(this.handle, VariableSymbolSlotBase + 14),
      this.modelOwner,
    );
  }
  get resolvedDefinition(): VariableSymbol | undefined {
    return symbolOf(
      cxx.readSymbol(this.handle, VariableSymbolSlotBase + 15),
      this.modelOwner,
    );
  }
  get redeclarations(): Iterable<VariableSymbol | undefined> {
    return symbolItems(
      this.modelOwner,
      this.handle,
      VariableSymbolSlotBase + 16,
      (item: any) => symbolOf(item, this.modelOwner),
    );
  }
  get declarations(): Iterable<VariableSymbol | undefined> {
    return symbolItems(
      this.modelOwner,
      this.handle,
      VariableSymbolSlotBase + 17,
      (item: any) => symbolOf(item, this.modelOwner),
    );
  }
  get isStatic(): boolean {
    return cxx.readSymbol(this.handle, VariableSymbolSlotBase + 18) !== 0;
  }
  get isThreadLocal(): boolean {
    return cxx.readSymbol(this.handle, VariableSymbolSlotBase + 19) !== 0;
  }
  get threadLocalKind(): ThreadLocalKind {
    return threadLocalKindNames[
      cxx.readSymbol(this.handle, VariableSymbolSlotBase + 20)
    ]!;
  }
  get isExtern(): boolean {
    return cxx.readSymbol(this.handle, VariableSymbolSlotBase + 21) !== 0;
  }
  get isConstexpr(): boolean {
    return cxx.readSymbol(this.handle, VariableSymbolSlotBase + 22) !== 0;
  }
  get isTemplateParameterObject(): boolean {
    return cxx.readSymbol(this.handle, VariableSymbolSlotBase + 23) !== 0;
  }
  get isConstinit(): boolean {
    return cxx.readSymbol(this.handle, VariableSymbolSlotBase + 24) !== 0;
  }
  get isInline(): boolean {
    return cxx.readSymbol(this.handle, VariableSymbolSlotBase + 25) !== 0;
  }
  get isFunctionLocalPredefined(): boolean {
    return cxx.readSymbol(this.handle, VariableSymbolSlotBase + 26) !== 0;
  }
  get languageLinkage(): LanguageKind {
    return languageKindNames[
      cxx.readSymbol(this.handle, VariableSymbolSlotBase + 27)
    ]!;
  }
  get hasCLinkage(): boolean {
    return cxx.readSymbol(this.handle, VariableSymbolSlotBase + 28) !== 0;
  }
  get isStructuredBindingAlias(): boolean {
    return cxx.readSymbol(this.handle, VariableSymbolSlotBase + 29) !== 0;
  }
  get structuredBindingKind(): StructuredBindingKind {
    return structuredBindingKindNames[
      cxx.readSymbol(this.handle, VariableSymbolSlotBase + 30)
    ]!;
  }
  get isStructuredBinding(): boolean {
    return cxx.readSymbol(this.handle, VariableSymbolSlotBase + 31) !== 0;
  }
  get lifetimeExtendingDeclaration(): Symbol | undefined {
    return symbolOf(
      cxx.readSymbol(this.handle, VariableSymbolSlotBase + 32),
      this.modelOwner,
    );
  }
  get initializer(): ExpressionAST | undefined {
    return astOf(
      cxx.readSymbol(this.handle, VariableSymbolSlotBase + 33),
      this.modelOwner,
    );
  }
  get constructorSymbol(): FunctionSymbol | undefined {
    return symbolOf(
      cxx.readSymbol(this.handle, VariableSymbolSlotBase + 34),
      this.modelOwner,
    );
  }
  get constValue(): ConstValue | undefined {
    return optionalOf(
      cxx.readSymbolVal(this.handle, VariableSymbolSlotBase + 35),
      (item: any) => decodeConstValue(item, this.modelOwner),
    );
  }
  get explicitAlignment(): number {
    return cxx.readSymbol(this.handle, VariableSymbolSlotBase + 36);
  }
  get hasPendingInitializer(): boolean {
    return cxx.readSymbol(this.handle, VariableSymbolSlotBase + 37) !== 0;
  }
  get pendingInitializer(): PendingInstantiation | undefined {
    return optionalOf(
      cxx.readSymbolVal(this.handle, VariableSymbolSlotBase + 38),
      (item: any) => decodePendingInstantiation(item, this.modelOwner),
    );
  }
}
/** @category Symbols */
export class FieldSymbol extends Symbol {
  get definition(): VariableSymbol | undefined {
    return symbolOf(
      cxx.readSymbol(this.handle, FieldSymbolSlotBase + 0),
      this.modelOwner,
    );
  }
  get typeSpecifier(): SpecifierAST | undefined {
    return astOf(
      cxx.readSymbol(this.handle, FieldSymbolSlotBase + 1),
      this.modelOwner,
    );
  }
  get capturedEntity(): Symbol | undefined {
    return symbolOf(
      cxx.readSymbol(this.handle, FieldSymbolSlotBase + 2),
      this.modelOwner,
    );
  }
  get isBitField(): boolean {
    return cxx.readSymbol(this.handle, FieldSymbolSlotBase + 3) !== 0;
  }
  get bitFieldOffset(): number {
    return cxx.readSymbol(this.handle, FieldSymbolSlotBase + 4);
  }
  get bitFieldWidth(): ConstValue | undefined {
    return optionalOf(
      cxx.readSymbolVal(this.handle, FieldSymbolSlotBase + 5),
      (item: any) => decodeConstValue(item, this.modelOwner),
    );
  }
  get isExtern(): boolean {
    return cxx.readSymbol(this.handle, FieldSymbolSlotBase + 6) !== 0;
  }
  get isStatic(): boolean {
    return cxx.readSymbol(this.handle, FieldSymbolSlotBase + 7) !== 0;
  }
  get isThreadLocal(): boolean {
    return cxx.readSymbol(this.handle, FieldSymbolSlotBase + 8) !== 0;
  }
  get threadLocalKind(): ThreadLocalKind {
    return threadLocalKindNames[
      cxx.readSymbol(this.handle, FieldSymbolSlotBase + 9)
    ]!;
  }
  get isConstexpr(): boolean {
    return cxx.readSymbol(this.handle, FieldSymbolSlotBase + 10) !== 0;
  }
  get isConstinit(): boolean {
    return cxx.readSymbol(this.handle, FieldSymbolSlotBase + 11) !== 0;
  }
  get isInline(): boolean {
    return cxx.readSymbol(this.handle, FieldSymbolSlotBase + 12) !== 0;
  }
  get isMutable(): boolean {
    return cxx.readSymbol(this.handle, FieldSymbolSlotBase + 13) !== 0;
  }
  get isNoUniqueAddress(): boolean {
    return cxx.readSymbol(this.handle, FieldSymbolSlotBase + 14) !== 0;
  }
  get offsetInClass(): bigint | undefined {
    return cxx.readSymbolVal(this.handle, FieldSymbolSlotBase + 15) as
      bigint | undefined;
  }
  get localOffset(): number {
    return cxx.readSymbol(this.handle, FieldSymbolSlotBase + 16);
  }
  get alignment(): number {
    return cxx.readSymbol(this.handle, FieldSymbolSlotBase + 17);
  }
  get explicitAlignment(): number {
    return cxx.readSymbol(this.handle, FieldSymbolSlotBase + 18);
  }
  get isPacked(): boolean {
    return cxx.readSymbol(this.handle, FieldSymbolSlotBase + 19) !== 0;
  }
  get effectiveAlignment(): number {
    return cxx.readSymbol(this.handle, FieldSymbolSlotBase + 20);
  }
  get initializer(): ExpressionAST | undefined {
    return astOf(
      cxx.readSymbol(this.handle, FieldSymbolSlotBase + 21),
      this.modelOwner,
    );
  }
  get constructorSymbol(): FunctionSymbol | undefined {
    return symbolOf(
      cxx.readSymbol(this.handle, FieldSymbolSlotBase + 22),
      this.modelOwner,
    );
  }
  get constValue(): ConstValue | undefined {
    return optionalOf(
      cxx.readSymbolVal(this.handle, FieldSymbolSlotBase + 23),
      (item: any) => decodeConstValue(item, this.modelOwner),
    );
  }
  get isDefinitionRequired(): boolean {
    return cxx.readSymbol(this.handle, FieldSymbolSlotBase + 24) !== 0;
  }
  get hasPendingInitializer(): boolean {
    return cxx.readSymbol(this.handle, FieldSymbolSlotBase + 25) !== 0;
  }
  get hasInitializer(): boolean {
    return cxx.readSymbol(this.handle, FieldSymbolSlotBase + 26) !== 0;
  }
  get hasImmediateEscalatingInitializer(): boolean {
    return cxx.readSymbol(this.handle, FieldSymbolSlotBase + 27) !== 0;
  }
  get pendingInitializer(): PendingInstantiation | undefined {
    return optionalOf(
      cxx.readSymbolVal(this.handle, FieldSymbolSlotBase + 28),
      (item: any) => decodePendingInstantiation(item, this.modelOwner),
    );
  }
}
/** @category Symbols */
export class ParameterSymbol extends Symbol {
  get isParameterPack(): boolean {
    return cxx.readSymbol(this.handle, ParameterSymbolSlotBase + 0) !== 0;
  }
  get declaration(): ParameterDeclarationAST | undefined {
    return astOf(
      cxx.readSymbol(this.handle, ParameterSymbolSlotBase + 1),
      this.modelOwner,
    );
  }
  get kernelParameterBinding(): KernelParameterBinding | undefined {
    return optionalOf(
      cxx.readSymbolVal(this.handle, ParameterSymbolSlotBase + 2),
      (item: any) => decodeKernelParameterBinding(item, this.modelOwner),
    );
  }
  get defaultArgument(): ExpressionAST | undefined {
    return astOf(
      cxx.readSymbol(this.handle, ParameterSymbolSlotBase + 3),
      this.modelOwner,
    );
  }
  get hasDefaultArgument(): boolean {
    return cxx.readSymbol(this.handle, ParameterSymbolSlotBase + 4) !== 0;
  }
  get pendingDefaultArgument(): PendingInstantiation | undefined {
    return optionalOf(
      cxx.readSymbolVal(this.handle, ParameterSymbolSlotBase + 5),
      (item: any) => decodePendingInstantiation(item, this.modelOwner),
    );
  }
  get defaultArgumentSource(): ParameterSymbol | undefined {
    return symbolOf(
      cxx.readSymbol(this.handle, ParameterSymbolSlotBase + 6),
      this.modelOwner,
    );
  }
  get isExplicitObject(): boolean {
    return cxx.readSymbol(this.handle, ParameterSymbolSlotBase + 7) !== 0;
  }
  get hasImmediateEscalatingDefaultArgument(): boolean {
    return cxx.readSymbol(this.handle, ParameterSymbolSlotBase + 8) !== 0;
  }
  get hasIllFormedDefaultArgument(): boolean {
    return cxx.readSymbol(this.handle, ParameterSymbolSlotBase + 9) !== 0;
  }
}
/** @category Symbols */
export class ParameterPackSymbol extends Symbol {
  get elements(): Iterable<Symbol | undefined> {
    return symbolItems(
      this.modelOwner,
      this.handle,
      ParameterPackSymbolSlotBase + 0,
      (item: any) => symbolOf(item, this.modelOwner),
    );
  }
}
/** @category Symbols */
export class TypeParameterSymbol extends Symbol {
  get defaultArgument(): TemplateParameterAST | undefined {
    return astOf(
      cxx.readSymbol(this.handle, TypeParameterSymbolSlotBase + 0),
      this.modelOwner,
    );
  }
}
/** @category Symbols */
export class NonTypeParameterSymbol extends Symbol {
  get isParameterPack(): boolean {
    return (
      cxx.readSymbol(this.handle, NonTypeParameterSymbolSlotBase + 0) !== 0
    );
  }
  get defaultArgument(): TemplateParameterAST | undefined {
    return astOf(
      cxx.readSymbol(this.handle, NonTypeParameterSymbolSlotBase + 1),
      this.modelOwner,
    );
  }
  get index(): number {
    return cxx.readSymbol(this.handle, NonTypeParameterSymbolSlotBase + 2);
  }
  get depth(): number {
    return cxx.readSymbol(this.handle, NonTypeParameterSymbolSlotBase + 3);
  }
  get objectType(): Type | undefined {
    return typeOf(
      cxx.readSymbol(this.handle, NonTypeParameterSymbolSlotBase + 4),
      this.modelOwner,
    );
  }
}
/** @category Symbols */
export class TemplateTypeParameterSymbol extends Symbol {
  get defaultArgument(): TemplateParameterAST | undefined {
    return astOf(
      cxx.readSymbol(this.handle, TemplateTypeParameterSymbolSlotBase + 0),
      this.modelOwner,
    );
  }
  get declaration(): TemplateTypeParameterAST | undefined {
    return astOf(
      cxx.readSymbol(this.handle, TemplateTypeParameterSymbolSlotBase + 1),
      this.modelOwner,
    );
  }
}
/** @category Symbols */
export class ConstraintTypeParameterSymbol extends Symbol {
  get isParameterPack(): boolean {
    return (
      cxx.readSymbol(this.handle, ConstraintTypeParameterSymbolSlotBase + 0) !==
      0
    );
  }
  get defaultArgument(): TemplateParameterAST | undefined {
    return astOf(
      cxx.readSymbol(this.handle, ConstraintTypeParameterSymbolSlotBase + 1),
      this.modelOwner,
    );
  }
  get index(): number {
    return cxx.readSymbol(
      this.handle,
      ConstraintTypeParameterSymbolSlotBase + 2,
    );
  }
  get depth(): number {
    return cxx.readSymbol(
      this.handle,
      ConstraintTypeParameterSymbolSlotBase + 3,
    );
  }
  get typeConstraint(): TypeConstraintAST | undefined {
    return astOf(
      cxx.readSymbol(this.handle, ConstraintTypeParameterSymbolSlotBase + 4),
      this.modelOwner,
    );
  }
  get constraintExpression(): ExpressionAST | undefined {
    return astOf(
      cxx.readSymbol(this.handle, ConstraintTypeParameterSymbolSlotBase + 5),
      this.modelOwner,
    );
  }
}
/** @category Symbols */
export class EnumeratorSymbol extends Symbol {
  get value(): ConstValue | undefined {
    return optionalOf(
      cxx.readSymbolVal(this.handle, EnumeratorSymbolSlotBase + 0),
      (item: any) => decodeConstValue(item, this.modelOwner),
    );
  }
}
/** @category Symbols */
export class NamespaceAliasSymbol extends Symbol {
  get namespaceSymbol(): NamespaceSymbol | undefined {
    return symbolOf(
      cxx.readSymbol(this.handle, NamespaceAliasSymbolSlotBase + 0),
      this.modelOwner,
    );
  }
}
/** @category Symbols */
export class UsingDeclarationSymbol extends Symbol {
  get isUnresolved(): boolean {
    return (
      cxx.readSymbol(this.handle, UsingDeclarationSymbolSlotBase + 0) !== 0
    );
  }
  get declarator(): UsingDeclaratorAST | undefined {
    return astOf(
      cxx.readSymbol(this.handle, UsingDeclarationSymbolSlotBase + 1),
      this.modelOwner,
    );
  }
  get target(): Symbol | undefined {
    return symbolOf(
      cxx.readSymbol(this.handle, UsingDeclarationSymbolSlotBase + 2),
      this.modelOwner,
    );
  }
  get introducedFunctions(): Iterable<FunctionSymbol | undefined> {
    return symbolItems(
      this.modelOwner,
      this.handle,
      UsingDeclarationSymbolSlotBase + 3,
      (item: any) => symbolOf(item, this.modelOwner),
    );
  }
  get isUsingIfExists(): boolean {
    return (
      cxx.readSymbol(this.handle, UsingDeclarationSymbolSlotBase + 4) !== 0
    );
  }
}
/** @category Types */
export abstract class Type extends ModelObject {
  readonly kind: TypeKind;
  constructor(handle: number, owner: ModelOwner, kind: TypeKind) {
    super(handle, owner);
    this.kind = kind;
  }
  get dependence(): Dependence {
    return dependenceNames[cxx.readType(this.handle, TypeSlotBase + 0)]!;
  }
  get isComparedByIdentity(): boolean {
    return cxx.readType(this.handle, TypeSlotBase + 1) !== 0;
  }
  get text(): string {
    return cxx.readTypeString(this.handle, TypeSlotBase + 2) as string;
  }
}
/** @category Types */
export class BuiltinVaListType extends Type {}
/** @category Types */
export class BuiltinMetaInfoType extends Type {}
/** @category Types */
export class VoidType extends Type {}
/** @category Types */
export class NullptrType extends Type {}
/** @category Types */
export class DecltypeAutoType extends Type {}
/** @category Types */
export class AutoType extends Type {}
/** @category Types */
export class BoolType extends Type {}
/** @category Types */
export class SignedCharType extends Type {}
/** @category Types */
export class ShortIntType extends Type {}
/** @category Types */
export class IntType extends Type {}
/** @category Types */
export class LongIntType extends Type {}
/** @category Types */
export class LongLongIntType extends Type {}
/** @category Types */
export class Int128Type extends Type {}
/** @category Types */
export class UnsignedCharType extends Type {}
/** @category Types */
export class UnsignedShortIntType extends Type {}
/** @category Types */
export class UnsignedIntType extends Type {}
/** @category Types */
export class UnsignedLongIntType extends Type {}
/** @category Types */
export class UnsignedLongLongIntType extends Type {}
/** @category Types */
export class UnsignedInt128Type extends Type {}
/** @category Types */
export class CharType extends Type {}
/** @category Types */
export class Char8Type extends Type {}
/** @category Types */
export class Char16Type extends Type {}
/** @category Types */
export class Char32Type extends Type {}
/** @category Types */
export class WideCharType extends Type {}
/** @category Types */
export class FloatType extends Type {}
/** @category Types */
export class DoubleType extends Type {}
/** @category Types */
export class LongDoubleType extends Type {}
/** @category Types */
export class HalfType extends Type {}
/** @category Types */
export class Float16Type extends Type {}
/** @category Types */
export class Float128Type extends Type {}
/** @category Types */
export class QualType extends Type {
  get elementType(): Type | undefined {
    return typeOf(
      cxx.readType(this.handle, QualTypeSlotBase + 0),
      this.modelOwner,
    );
  }
  get cvQualifiers(): CvQualifiers {
    return cvQualifiersNames[cxx.readType(this.handle, QualTypeSlotBase + 1)]!;
  }
  get addressSpace(): number | undefined {
    return cxx.readTypeVal(this.handle, QualTypeSlotBase + 2) as
      number | undefined;
  }
  get isConst(): boolean {
    return cxx.readType(this.handle, QualTypeSlotBase + 3) !== 0;
  }
  get isVolatile(): boolean {
    return cxx.readType(this.handle, QualTypeSlotBase + 4) !== 0;
  }
}
/** @category Types */
export class BoundedArrayType extends Type {
  get elementType(): Type | undefined {
    return typeOf(
      cxx.readType(this.handle, BoundedArrayTypeSlotBase + 0),
      this.modelOwner,
    );
  }
  get size(): number {
    return cxx.readType(this.handle, BoundedArrayTypeSlotBase + 1);
  }
}
/** @category Types */
export class UnboundedArrayType extends Type {
  get elementType(): Type | undefined {
    return typeOf(
      cxx.readType(this.handle, UnboundedArrayTypeSlotBase + 0),
      this.modelOwner,
    );
  }
}
/** @category Types */
export class PointerType extends Type {
  get elementType(): Type | undefined {
    return typeOf(
      cxx.readType(this.handle, PointerTypeSlotBase + 0),
      this.modelOwner,
    );
  }
}
/** @category Types */
export class LvalueReferenceType extends Type {
  get elementType(): Type | undefined {
    return typeOf(
      cxx.readType(this.handle, LvalueReferenceTypeSlotBase + 0),
      this.modelOwner,
    );
  }
}
/** @category Types */
export class RvalueReferenceType extends Type {
  get elementType(): Type | undefined {
    return typeOf(
      cxx.readType(this.handle, RvalueReferenceTypeSlotBase + 0),
      this.modelOwner,
    );
  }
}
/** @category Types */
export class OverloadSetType extends Type {
  get symbol(): OverloadSetSymbol | undefined {
    return symbolOf(
      cxx.readType(this.handle, OverloadSetTypeSlotBase + 0),
      this.modelOwner,
    );
  }
}
/** @category Types */
export class FunctionType extends Type {
  get returnType(): Type | undefined {
    return typeOf(
      cxx.readType(this.handle, FunctionTypeSlotBase + 0),
      this.modelOwner,
    );
  }
  get parameterTypes(): Iterable<Type | undefined> {
    return typeItems(
      this.modelOwner,
      this.handle,
      FunctionTypeSlotBase + 1,
      (item: any) => typeOf(item, this.modelOwner),
    );
  }
  get isVariadic(): boolean {
    return cxx.readType(this.handle, FunctionTypeSlotBase + 2) !== 0;
  }
  get isEllipsisOnly(): boolean {
    return cxx.readType(this.handle, FunctionTypeSlotBase + 3) !== 0;
  }
  get cvQualifiers(): CvQualifiers {
    return cvQualifiersNames[
      cxx.readType(this.handle, FunctionTypeSlotBase + 4)
    ]!;
  }
  get refQualifier(): RefQualifier {
    return refQualifierNames[
      cxx.readType(this.handle, FunctionTypeSlotBase + 5)
    ]!;
  }
  get exceptionSpecification(): ExceptionSpecification {
    return decodeExceptionSpecification(
      cxx.readTypeVal(this.handle, FunctionTypeSlotBase + 6),
      this.modelOwner,
    );
  }
  get isNoexcept(): boolean {
    return cxx.readType(this.handle, FunctionTypeSlotBase + 7) !== 0;
  }
  get noexceptExpression(): ExpressionAST | undefined {
    return astOf(
      cxx.readType(this.handle, FunctionTypeSlotBase + 8),
      this.modelOwner,
    );
  }
}
/** @category Types */
export class ClassType extends Type {
  get symbol(): ClassSymbol | undefined {
    return symbolOf(
      cxx.readType(this.handle, ClassTypeSlotBase + 0),
      this.modelOwner,
    );
  }
  get definition(): ClassSymbol | undefined {
    return symbolOf(
      cxx.readType(this.handle, ClassTypeSlotBase + 1),
      this.modelOwner,
    );
  }
  get isComplete(): boolean {
    return cxx.readType(this.handle, ClassTypeSlotBase + 2) !== 0;
  }
  get isUnion(): boolean {
    return cxx.readType(this.handle, ClassTypeSlotBase + 3) !== 0;
  }
}
/** @category Types */
export class EnumType extends Type {
  get symbol(): EnumSymbol | undefined {
    return symbolOf(
      cxx.readType(this.handle, EnumTypeSlotBase + 0),
      this.modelOwner,
    );
  }
  get underlyingType(): Type | undefined {
    return typeOf(
      cxx.readType(this.handle, EnumTypeSlotBase + 1),
      this.modelOwner,
    );
  }
}
/** @category Types */
export class ScopedEnumType extends Type {
  get symbol(): ScopedEnumSymbol | undefined {
    return symbolOf(
      cxx.readType(this.handle, ScopedEnumTypeSlotBase + 0),
      this.modelOwner,
    );
  }
  get underlyingType(): Type | undefined {
    return typeOf(
      cxx.readType(this.handle, ScopedEnumTypeSlotBase + 1),
      this.modelOwner,
    );
  }
}
/** @category Types */
export class MemberObjectPointerType extends Type {
  get classType(): Type | undefined {
    return typeOf(
      cxx.readType(this.handle, MemberObjectPointerTypeSlotBase + 0),
      this.modelOwner,
    );
  }
  get elementType(): Type | undefined {
    return typeOf(
      cxx.readType(this.handle, MemberObjectPointerTypeSlotBase + 1),
      this.modelOwner,
    );
  }
}
/** @category Types */
export class MemberFunctionPointerType extends Type {
  get classType(): Type | undefined {
    return typeOf(
      cxx.readType(this.handle, MemberFunctionPointerTypeSlotBase + 0),
      this.modelOwner,
    );
  }
  get functionType(): FunctionType | undefined {
    return typeOf(
      cxx.readType(this.handle, MemberFunctionPointerTypeSlotBase + 1),
      this.modelOwner,
    );
  }
}
/** @category Types */
export class BlockPointerType extends Type {
  get functionType(): FunctionType | undefined {
    return typeOf(
      cxx.readType(this.handle, BlockPointerTypeSlotBase + 0),
      this.modelOwner,
    );
  }
}
/** @category Types */
export class NamespaceType extends Type {
  get symbol(): NamespaceSymbol | undefined {
    return symbolOf(
      cxx.readType(this.handle, NamespaceTypeSlotBase + 0),
      this.modelOwner,
    );
  }
}
/** @category Types */
export class TypeParameterType extends Type {
  get index(): number {
    return cxx.readType(this.handle, TypeParameterTypeSlotBase + 0);
  }
  get depth(): number {
    return cxx.readType(this.handle, TypeParameterTypeSlotBase + 1);
  }
  get isParameterPack(): boolean {
    return cxx.readType(this.handle, TypeParameterTypeSlotBase + 2) !== 0;
  }
}
/** @category Types */
export class TemplateTypeParameterType extends Type {
  get index(): number {
    return cxx.readType(this.handle, TemplateTypeParameterTypeSlotBase + 0);
  }
  get depth(): number {
    return cxx.readType(this.handle, TemplateTypeParameterTypeSlotBase + 1);
  }
  get isParameterPack(): boolean {
    return (
      cxx.readType(this.handle, TemplateTypeParameterTypeSlotBase + 2) !== 0
    );
  }
  get templateParameters(): Iterable<Type | undefined> {
    return typeItems(
      this.modelOwner,
      this.handle,
      TemplateTypeParameterTypeSlotBase + 3,
      (item: any) => typeOf(item, this.modelOwner),
    );
  }
}
/** @category Types */
export class TemplateTypeParameterSpecializationType extends Type {
  get templateParameter(): TemplateTypeParameterType | undefined {
    return typeOf(
      cxx.readType(
        this.handle,
        TemplateTypeParameterSpecializationTypeSlotBase + 0,
      ),
      this.modelOwner,
    );
  }
  get templateArguments(): Iterable<TemplateArgument> {
    return typeValItems(
      this.modelOwner,
      this.handle,
      TemplateTypeParameterSpecializationTypeSlotBase + 1,
      (item: any) => decodeTemplateArgument(item, this.modelOwner),
    );
  }
}
/** @category Types */
export class PackExpansionType extends Type {
  get pattern(): Type | undefined {
    return typeOf(
      cxx.readType(this.handle, PackExpansionTypeSlotBase + 0),
      this.modelOwner,
    );
  }
}
/** @category Types */
export class DecltypeType extends Type {
  get expression(): ExpressionAST | undefined {
    return astOf(
      cxx.readType(this.handle, DecltypeTypeSlotBase + 0),
      this.modelOwner,
    );
  }
}
/** @category Types */
export class UnresolvedNameType extends Type {
  get nestedNameSpecifier(): NestedNameSpecifierAST | undefined {
    return astOf(
      cxx.readType(this.handle, UnresolvedNameTypeSlotBase + 0),
      this.modelOwner,
    );
  }
  get unqualifiedId(): UnqualifiedIdAST | undefined {
    return astOf(
      cxx.readType(this.handle, UnresolvedNameTypeSlotBase + 1),
      this.modelOwner,
    );
  }
  get sourceLocationRange(): SourceLocationRange {
    return decodeSourceLocationRange(
      cxx.readTypeVal(this.handle, UnresolvedNameTypeSlotBase + 2),
      this.modelOwner,
    );
  }
}
/** @category Types */
export class UnresolvedBoundedArrayType extends Type {
  get elementType(): Type | undefined {
    return typeOf(
      cxx.readType(this.handle, UnresolvedBoundedArrayTypeSlotBase + 0),
      this.modelOwner,
    );
  }
  get size(): ExpressionAST | undefined {
    return astOf(
      cxx.readType(this.handle, UnresolvedBoundedArrayTypeSlotBase + 1),
      this.modelOwner,
    );
  }
}
/** @category Types */
export class UnresolvedUnderlyingType extends Type {
  get typeId(): TypeIdAST | undefined {
    return astOf(
      cxx.readType(this.handle, UnresolvedUnderlyingTypeSlotBase + 0),
      this.modelOwner,
    );
  }
}
/** @category Types */
export class UnresolvedPackIndexType extends Type {
  get pack(): Type | undefined {
    return typeOf(
      cxx.readType(this.handle, UnresolvedPackIndexTypeSlotBase + 0),
      this.modelOwner,
    );
  }
  get index(): ExpressionAST | undefined {
    return astOf(
      cxx.readType(this.handle, UnresolvedPackIndexTypeSlotBase + 1),
      this.modelOwner,
    );
  }
}
/** @category Types */
export class UnresolvedBuiltinType extends Type {
  get builtinKind(): UnaryBuiltinTypeKind {
    return unaryBuiltinTypeKindNames[
      cxx.readType(this.handle, UnresolvedBuiltinTypeSlotBase + 0)
    ]!;
  }
  get typeId(): TypeIdAST | undefined {
    return astOf(
      cxx.readType(this.handle, UnresolvedBuiltinTypeSlotBase + 1),
      this.modelOwner,
    );
  }
}
/** @category Types */
export class BitIntType extends Type {
  get numBits(): number {
    return cxx.readType(this.handle, BitIntTypeSlotBase + 0);
  }
}
/** @category Types */
export class UnsignedBitIntType extends Type {
  get numBits(): number {
    return cxx.readType(this.handle, UnsignedBitIntTypeSlotBase + 0);
  }
}
/** @category Types */
export class UnresolvedBitIntType extends Type {
  get sizeExpression(): ExpressionAST | undefined {
    return astOf(
      cxx.readType(this.handle, UnresolvedBitIntTypeSlotBase + 0),
      this.modelOwner,
    );
  }
  get isUnsigned(): boolean {
    return cxx.readType(this.handle, UnresolvedBitIntTypeSlotBase + 1) !== 0;
  }
}
/** @category Types */
export class VectorType extends Type {
  get elementType(): Type | undefined {
    return typeOf(
      cxx.readType(this.handle, VectorTypeSlotBase + 0),
      this.modelOwner,
    );
  }
  get elementCount(): number {
    return cxx.readType(this.handle, VectorTypeSlotBase + 1);
  }
  get vectorKind(): VectorKind {
    return vectorKindNames[cxx.readType(this.handle, VectorTypeSlotBase + 2)]!;
  }
}
/** @category Types */
export class UnresolvedVectorType extends Type {
  get elementType(): Type | undefined {
    return typeOf(
      cxx.readType(this.handle, UnresolvedVectorTypeSlotBase + 0),
      this.modelOwner,
    );
  }
  get sizeExpression(): ExpressionAST | undefined {
    return astOf(
      cxx.readType(this.handle, UnresolvedVectorTypeSlotBase + 1),
      this.modelOwner,
    );
  }
  get vectorKind(): VectorKind {
    return vectorKindNames[
      cxx.readType(this.handle, UnresolvedVectorTypeSlotBase + 2)
    ]!;
  }
  get sizeKind(): VectorSizeKind {
    return vectorSizeKindNames[
      cxx.readType(this.handle, UnresolvedVectorTypeSlotBase + 3)
    ]!;
  }
}
/** @category Types */
export class ComplexType extends Type {
  get elementType(): Type | undefined {
    return typeOf(
      cxx.readType(this.handle, ComplexTypeSlotBase + 0),
      this.modelOwner,
    );
  }
}
/** @category Types */
export class AtomicType extends Type {
  get elementType(): Type | undefined {
    return typeOf(
      cxx.readType(this.handle, AtomicTypeSlotBase + 0),
      this.modelOwner,
    );
  }
}
/** @category Types */
export class SveType extends Type {
  get sveKind(): SveTypeKind {
    return sveTypeKindNames[cxx.readType(this.handle, SveTypeSlotBase + 0)]!;
  }
}
/** @category Enumerations */
export type ASTKind =
  | "TranslationUnit"
  | "ModuleUnit"
  | "SimpleDeclaration"
  | "AsmDeclaration"
  | "NamespaceAliasDefinition"
  | "UsingDeclaration"
  | "UsingEnumDeclaration"
  | "UsingDirective"
  | "StaticAssertDeclaration"
  | "ConstevalBlockDeclaration"
  | "AliasDeclaration"
  | "OpaqueEnumDeclaration"
  | "FunctionDefinition"
  | "TemplateDeclaration"
  | "ConceptDefinition"
  | "DeductionGuide"
  | "ExplicitInstantiation"
  | "ExportDeclaration"
  | "ExportCompoundDeclaration"
  | "LinkageSpecification"
  | "NamespaceDefinition"
  | "EmptyDeclaration"
  | "AttributeDeclaration"
  | "ModuleImportDeclaration"
  | "ParameterDeclaration"
  | "AccessDeclaration"
  | "ForRangeDeclaration"
  | "StructuredBindingDeclaration"
  | "AsmOperand"
  | "AsmQualifier"
  | "AsmClobber"
  | "AsmGotoLabel"
  | "Splicer"
  | "GlobalModuleFragment"
  | "PrivateModuleFragment"
  | "ModuleDeclaration"
  | "ModuleName"
  | "ModuleQualifier"
  | "ModulePartition"
  | "ImportName"
  | "InitDeclarator"
  | "Declarator"
  | "UsingDeclarator"
  | "Enumerator"
  | "TypeId"
  | "Handler"
  | "BaseSpecifier"
  | "RequiresClause"
  | "ParameterDeclarationClause"
  | "TrailingReturnType"
  | "LambdaSpecifier"
  | "TypeConstraint"
  | "AttributeArgumentClause"
  | "Attribute"
  | "AttributeUsingPrefix"
  | "NewPlacement"
  | "NestedNamespaceSpecifier"
  | "LabeledStatement"
  | "CaseStatement"
  | "DefaultStatement"
  | "ExpressionStatement"
  | "CompoundStatement"
  | "IfStatement"
  | "ConstevalIfStatement"
  | "SwitchStatement"
  | "WhileStatement"
  | "DoStatement"
  | "ForRangeStatement"
  | "ForStatement"
  | "BreakStatement"
  | "ContinueStatement"
  | "ReturnStatement"
  | "CoroutineReturnStatement"
  | "GotoStatement"
  | "DeclarationStatement"
  | "TryBlockStatement"
  | "CharLiteralExpression"
  | "BoolLiteralExpression"
  | "IntLiteralExpression"
  | "FloatLiteralExpression"
  | "NullptrLiteralExpression"
  | "StringLiteralExpression"
  | "UserDefinedStringLiteralExpression"
  | "ObjectLiteralExpression"
  | "ThisExpression"
  | "PackIndexExpression"
  | "GenericSelectionExpression"
  | "NestedStatementExpression"
  | "DefaultInitializerExpression"
  | "NestedExpression"
  | "IdExpression"
  | "LambdaExpression"
  | "BlockLiteralExpression"
  | "FoldExpression"
  | "RightFoldExpression"
  | "LeftFoldExpression"
  | "RequiresExpression"
  | "VaArgExpression"
  | "SubscriptExpression"
  | "CallExpression"
  | "TypeConstruction"
  | "BracedTypeConstruction"
  | "SpliceMemberExpression"
  | "MemberExpression"
  | "PostIncrExpression"
  | "CppCastExpression"
  | "BuiltinBitCastExpression"
  | "BuiltinConvertVectorExpression"
  | "BuiltinOffsetofExpression"
  | "TypeidExpression"
  | "TypeidOfTypeExpression"
  | "SpliceExpression"
  | "GlobalScopeReflectExpression"
  | "NamespaceReflectExpression"
  | "TypeIdReflectExpression"
  | "ReflectExpression"
  | "LabelAddressExpression"
  | "UnaryExpression"
  | "AwaitExpression"
  | "SizeofExpression"
  | "SizeofTypeExpression"
  | "SizeofPackExpression"
  | "AlignofTypeExpression"
  | "AlignofExpression"
  | "NoexceptExpression"
  | "NewExpression"
  | "DeleteExpression"
  | "CastExpression"
  | "ImplicitCastExpression"
  | "ConstExpression"
  | "BinaryExpression"
  | "ConditionalExpression"
  | "YieldExpression"
  | "ThrowExpression"
  | "AssignmentExpression"
  | "TargetExpression"
  | "RightExpression"
  | "CompoundAssignmentExpression"
  | "PackExpansionExpression"
  | "DesignatedInitializerClause"
  | "TypeTraitExpression"
  | "ConditionExpression"
  | "EqualInitializer"
  | "BracedInitList"
  | "ParenInitializer"
  | "ThreeWayComparisonExpression"
  | "DefaultGenericAssociation"
  | "TypeGenericAssociation"
  | "DotDesignator"
  | "SubscriptDesignator"
  | "TemplateTypeParameter"
  | "NonTypeTemplateParameter"
  | "TypenameTypeParameter"
  | "ConstraintTypeParameter"
  | "TypedefSpecifier"
  | "FriendSpecifier"
  | "ConstevalSpecifier"
  | "ConstinitSpecifier"
  | "ConstexprSpecifier"
  | "InlineSpecifier"
  | "NoreturnSpecifier"
  | "StaticSpecifier"
  | "ExternSpecifier"
  | "RegisterSpecifier"
  | "ThreadLocalSpecifier"
  | "ThreadSpecifier"
  | "MutableSpecifier"
  | "VirtualSpecifier"
  | "ExplicitSpecifier"
  | "AutoTypeSpecifier"
  | "VoidTypeSpecifier"
  | "SizeTypeSpecifier"
  | "SignTypeSpecifier"
  | "BuiltinTypeSpecifier"
  | "UnaryBuiltinTypeSpecifier"
  | "BinaryBuiltinTypeSpecifier"
  | "IntegralTypeSpecifier"
  | "FloatingPointTypeSpecifier"
  | "ComplexTypeSpecifier"
  | "NamedTypeSpecifier"
  | "AtomicTypeSpecifier"
  | "BitIntTypeSpecifier"
  | "UnderlyingTypeSpecifier"
  | "PackIndexTypeSpecifier"
  | "ElaboratedTypeSpecifier"
  | "DecltypeAutoSpecifier"
  | "DecltypeSpecifier"
  | "PlaceholderTypeSpecifier"
  | "ConstQualifier"
  | "VolatileQualifier"
  | "AtomicQualifier"
  | "RestrictQualifier"
  | "NullabilityQualifier"
  | "OpaqueEnumSpecifier"
  | "EnumSpecifier"
  | "ClassSpecifier"
  | "TypenameSpecifier"
  | "SplicerTypeSpecifier"
  | "PointerOperator"
  | "ReferenceOperator"
  | "PtrToMemberOperator"
  | "BlockPointerOperator"
  | "BitfieldDeclarator"
  | "ParameterPack"
  | "IdDeclarator"
  | "NestedDeclarator"
  | "FunctionDeclaratorChunk"
  | "ArrayDeclaratorChunk"
  | "NameId"
  | "DestructorId"
  | "DecltypeId"
  | "PackIndexId"
  | "OperatorFunctionId"
  | "LiteralOperatorId"
  | "ConversionFunctionId"
  | "SimpleTemplateId"
  | "LiteralOperatorTemplateId"
  | "OperatorFunctionTemplateId"
  | "GlobalNestedNameSpecifier"
  | "SimpleNestedNameSpecifier"
  | "DecltypeNestedNameSpecifier"
  | "PackIndexNestedNameSpecifier"
  | "TemplateNestedNameSpecifier"
  | "DefaultFunctionBody"
  | "CompoundStatementFunctionBody"
  | "TryStatementFunctionBody"
  | "DeleteFunctionBody"
  | "TypeTemplateArgument"
  | "ExpressionTemplateArgument"
  | "ThrowExceptionSpecifier"
  | "NoexceptSpecifier"
  | "SimpleRequirement"
  | "CompoundRequirement"
  | "TypeRequirement"
  | "NestedRequirement"
  | "NewParenInitializer"
  | "NewBracedInitializer"
  | "ParenMemInitializer"
  | "BracedMemInitializer"
  | "ThisLambdaCapture"
  | "DerefThisLambdaCapture"
  | "SimpleLambdaCapture"
  | "RefLambdaCapture"
  | "RefInitLambdaCapture"
  | "InitLambdaCapture"
  | "EllipsisExceptionDeclaration"
  | "TypeExceptionDeclaration"
  | "CxxAttribute"
  | "GccAttribute"
  | "AlignasAttribute"
  | "AlignasTypeAttribute"
  | "AsmAttribute"
  | "ScopedAttributeToken"
  | "SimpleAttributeToken";
const astKindNames: Record<number, ASTKind> = {
  0: "TranslationUnit",
  1: "ModuleUnit",
  2: "SimpleDeclaration",
  3: "AsmDeclaration",
  4: "NamespaceAliasDefinition",
  5: "UsingDeclaration",
  6: "UsingEnumDeclaration",
  7: "UsingDirective",
  8: "StaticAssertDeclaration",
  9: "ConstevalBlockDeclaration",
  10: "AliasDeclaration",
  11: "OpaqueEnumDeclaration",
  12: "FunctionDefinition",
  13: "TemplateDeclaration",
  14: "ConceptDefinition",
  15: "DeductionGuide",
  16: "ExplicitInstantiation",
  17: "ExportDeclaration",
  18: "ExportCompoundDeclaration",
  19: "LinkageSpecification",
  20: "NamespaceDefinition",
  21: "EmptyDeclaration",
  22: "AttributeDeclaration",
  23: "ModuleImportDeclaration",
  24: "ParameterDeclaration",
  25: "AccessDeclaration",
  26: "ForRangeDeclaration",
  27: "StructuredBindingDeclaration",
  28: "AsmOperand",
  29: "AsmQualifier",
  30: "AsmClobber",
  31: "AsmGotoLabel",
  32: "Splicer",
  33: "GlobalModuleFragment",
  34: "PrivateModuleFragment",
  35: "ModuleDeclaration",
  36: "ModuleName",
  37: "ModuleQualifier",
  38: "ModulePartition",
  39: "ImportName",
  40: "InitDeclarator",
  41: "Declarator",
  42: "UsingDeclarator",
  43: "Enumerator",
  44: "TypeId",
  45: "Handler",
  46: "BaseSpecifier",
  47: "RequiresClause",
  48: "ParameterDeclarationClause",
  49: "TrailingReturnType",
  50: "LambdaSpecifier",
  51: "TypeConstraint",
  52: "AttributeArgumentClause",
  53: "Attribute",
  54: "AttributeUsingPrefix",
  55: "NewPlacement",
  56: "NestedNamespaceSpecifier",
  57: "LabeledStatement",
  58: "CaseStatement",
  59: "DefaultStatement",
  60: "ExpressionStatement",
  61: "CompoundStatement",
  62: "IfStatement",
  63: "ConstevalIfStatement",
  64: "SwitchStatement",
  65: "WhileStatement",
  66: "DoStatement",
  67: "ForRangeStatement",
  68: "ForStatement",
  69: "BreakStatement",
  70: "ContinueStatement",
  71: "ReturnStatement",
  72: "CoroutineReturnStatement",
  73: "GotoStatement",
  74: "DeclarationStatement",
  75: "TryBlockStatement",
  76: "CharLiteralExpression",
  77: "BoolLiteralExpression",
  78: "IntLiteralExpression",
  79: "FloatLiteralExpression",
  80: "NullptrLiteralExpression",
  81: "StringLiteralExpression",
  82: "UserDefinedStringLiteralExpression",
  83: "ObjectLiteralExpression",
  84: "ThisExpression",
  85: "PackIndexExpression",
  86: "GenericSelectionExpression",
  87: "NestedStatementExpression",
  88: "DefaultInitializerExpression",
  89: "NestedExpression",
  90: "IdExpression",
  91: "LambdaExpression",
  92: "BlockLiteralExpression",
  93: "FoldExpression",
  94: "RightFoldExpression",
  95: "LeftFoldExpression",
  96: "RequiresExpression",
  97: "VaArgExpression",
  98: "SubscriptExpression",
  99: "CallExpression",
  100: "TypeConstruction",
  101: "BracedTypeConstruction",
  102: "SpliceMemberExpression",
  103: "MemberExpression",
  104: "PostIncrExpression",
  105: "CppCastExpression",
  106: "BuiltinBitCastExpression",
  107: "BuiltinConvertVectorExpression",
  108: "BuiltinOffsetofExpression",
  109: "TypeidExpression",
  110: "TypeidOfTypeExpression",
  111: "SpliceExpression",
  112: "GlobalScopeReflectExpression",
  113: "NamespaceReflectExpression",
  114: "TypeIdReflectExpression",
  115: "ReflectExpression",
  116: "LabelAddressExpression",
  117: "UnaryExpression",
  118: "AwaitExpression",
  119: "SizeofExpression",
  120: "SizeofTypeExpression",
  121: "SizeofPackExpression",
  122: "AlignofTypeExpression",
  123: "AlignofExpression",
  124: "NoexceptExpression",
  125: "NewExpression",
  126: "DeleteExpression",
  127: "CastExpression",
  128: "ImplicitCastExpression",
  129: "ConstExpression",
  130: "BinaryExpression",
  131: "ConditionalExpression",
  132: "YieldExpression",
  133: "ThrowExpression",
  134: "AssignmentExpression",
  135: "TargetExpression",
  136: "RightExpression",
  137: "CompoundAssignmentExpression",
  138: "PackExpansionExpression",
  139: "DesignatedInitializerClause",
  140: "TypeTraitExpression",
  141: "ConditionExpression",
  142: "EqualInitializer",
  143: "BracedInitList",
  144: "ParenInitializer",
  145: "ThreeWayComparisonExpression",
  146: "DefaultGenericAssociation",
  147: "TypeGenericAssociation",
  148: "DotDesignator",
  149: "SubscriptDesignator",
  150: "TemplateTypeParameter",
  151: "NonTypeTemplateParameter",
  152: "TypenameTypeParameter",
  153: "ConstraintTypeParameter",
  154: "TypedefSpecifier",
  155: "FriendSpecifier",
  156: "ConstevalSpecifier",
  157: "ConstinitSpecifier",
  158: "ConstexprSpecifier",
  159: "InlineSpecifier",
  160: "NoreturnSpecifier",
  161: "StaticSpecifier",
  162: "ExternSpecifier",
  163: "RegisterSpecifier",
  164: "ThreadLocalSpecifier",
  165: "ThreadSpecifier",
  166: "MutableSpecifier",
  167: "VirtualSpecifier",
  168: "ExplicitSpecifier",
  169: "AutoTypeSpecifier",
  170: "VoidTypeSpecifier",
  171: "SizeTypeSpecifier",
  172: "SignTypeSpecifier",
  173: "BuiltinTypeSpecifier",
  174: "UnaryBuiltinTypeSpecifier",
  175: "BinaryBuiltinTypeSpecifier",
  176: "IntegralTypeSpecifier",
  177: "FloatingPointTypeSpecifier",
  178: "ComplexTypeSpecifier",
  179: "NamedTypeSpecifier",
  180: "AtomicTypeSpecifier",
  181: "BitIntTypeSpecifier",
  182: "UnderlyingTypeSpecifier",
  183: "PackIndexTypeSpecifier",
  184: "ElaboratedTypeSpecifier",
  185: "DecltypeAutoSpecifier",
  186: "DecltypeSpecifier",
  187: "PlaceholderTypeSpecifier",
  188: "ConstQualifier",
  189: "VolatileQualifier",
  190: "AtomicQualifier",
  191: "RestrictQualifier",
  192: "NullabilityQualifier",
  193: "OpaqueEnumSpecifier",
  194: "EnumSpecifier",
  195: "ClassSpecifier",
  196: "TypenameSpecifier",
  197: "SplicerTypeSpecifier",
  198: "PointerOperator",
  199: "ReferenceOperator",
  200: "PtrToMemberOperator",
  201: "BlockPointerOperator",
  202: "BitfieldDeclarator",
  203: "ParameterPack",
  204: "IdDeclarator",
  205: "NestedDeclarator",
  206: "FunctionDeclaratorChunk",
  207: "ArrayDeclaratorChunk",
  208: "NameId",
  209: "DestructorId",
  210: "DecltypeId",
  211: "PackIndexId",
  212: "OperatorFunctionId",
  213: "LiteralOperatorId",
  214: "ConversionFunctionId",
  215: "SimpleTemplateId",
  216: "LiteralOperatorTemplateId",
  217: "OperatorFunctionTemplateId",
  218: "GlobalNestedNameSpecifier",
  219: "SimpleNestedNameSpecifier",
  220: "DecltypeNestedNameSpecifier",
  221: "PackIndexNestedNameSpecifier",
  222: "TemplateNestedNameSpecifier",
  223: "DefaultFunctionBody",
  224: "CompoundStatementFunctionBody",
  225: "TryStatementFunctionBody",
  226: "DeleteFunctionBody",
  227: "TypeTemplateArgument",
  228: "ExpressionTemplateArgument",
  229: "ThrowExceptionSpecifier",
  230: "NoexceptSpecifier",
  231: "SimpleRequirement",
  232: "CompoundRequirement",
  233: "TypeRequirement",
  234: "NestedRequirement",
  235: "NewParenInitializer",
  236: "NewBracedInitializer",
  237: "ParenMemInitializer",
  238: "BracedMemInitializer",
  239: "ThisLambdaCapture",
  240: "DerefThisLambdaCapture",
  241: "SimpleLambdaCapture",
  242: "RefLambdaCapture",
  243: "RefInitLambdaCapture",
  244: "InitLambdaCapture",
  245: "EllipsisExceptionDeclaration",
  246: "TypeExceptionDeclaration",
  247: "CxxAttribute",
  248: "GccAttribute",
  249: "AlignasAttribute",
  250: "AlignasTypeAttribute",
  251: "AsmAttribute",
  252: "ScopedAttributeToken",
  253: "SimpleAttributeToken",
};
/** @category Enumerations */
export type SymbolKind =
  | "Namespace"
  | "NamespaceAlias"
  | "Concept"
  | "DeductionGuide"
  | "Class"
  | "Enum"
  | "ScopedEnum"
  | "Function"
  | "TypeAlias"
  | "Variable"
  | "Field"
  | "Parameter"
  | "ParameterPack"
  | "Enumerator"
  | "FunctionParameters"
  | "TemplateParameters"
  | "Block"
  | "Lambda"
  | "BlockLiteral"
  | "TypeParameter"
  | "NonTypeParameter"
  | "TemplateTypeParameter"
  | "ConstraintTypeParameter"
  | "OverloadSet"
  | "BaseClass"
  | "InjectedClassName"
  | "Unresolved"
  | "UsingDeclaration";
const symbolKindNames: Record<number, SymbolKind> = {
  0: "Namespace",
  1: "NamespaceAlias",
  2: "Concept",
  3: "DeductionGuide",
  4: "Class",
  5: "Enum",
  6: "ScopedEnum",
  7: "Function",
  8: "TypeAlias",
  9: "Variable",
  10: "Field",
  11: "Parameter",
  12: "ParameterPack",
  13: "Enumerator",
  14: "FunctionParameters",
  15: "TemplateParameters",
  16: "Block",
  17: "Lambda",
  18: "BlockLiteral",
  19: "TypeParameter",
  20: "NonTypeParameter",
  21: "TemplateTypeParameter",
  22: "ConstraintTypeParameter",
  23: "OverloadSet",
  24: "BaseClass",
  25: "InjectedClassName",
  26: "Unresolved",
  27: "UsingDeclaration",
};
/** @category Enumerations */
export type TypeKind =
  | "Void"
  | "Nullptr"
  | "DecltypeAuto"
  | "Auto"
  | "Bool"
  | "SignedChar"
  | "ShortInt"
  | "Int"
  | "LongInt"
  | "LongLongInt"
  | "Int128"
  | "UnsignedChar"
  | "UnsignedShortInt"
  | "UnsignedInt"
  | "UnsignedLongInt"
  | "UnsignedLongLongInt"
  | "UnsignedInt128"
  | "Char"
  | "Char8"
  | "Char16"
  | "Char32"
  | "WideChar"
  | "Float"
  | "Double"
  | "LongDouble"
  | "Half"
  | "Float16"
  | "Float128"
  | "Qual"
  | "BoundedArray"
  | "UnboundedArray"
  | "Pointer"
  | "LvalueReference"
  | "RvalueReference"
  | "Function"
  | "Class"
  | "Enum"
  | "ScopedEnum"
  | "MemberObjectPointer"
  | "MemberFunctionPointer"
  | "BlockPointer"
  | "Namespace"
  | "TypeParameter"
  | "TemplateTypeParameter"
  | "TemplateTypeParameterSpecialization"
  | "PackExpansion"
  | "Decltype"
  | "UnresolvedName"
  | "UnresolvedBoundedArray"
  | "UnresolvedUnderlying"
  | "UnresolvedPackIndex"
  | "UnresolvedBuiltin"
  | "OverloadSet"
  | "BuiltinVaList"
  | "BuiltinMetaInfo"
  | "BitInt"
  | "UnsignedBitInt"
  | "UnresolvedBitInt"
  | "Vector"
  | "UnresolvedVector"
  | "Complex"
  | "Atomic"
  | "Sve";
const typeKindNames: Record<number, TypeKind> = {
  0: "Void",
  1: "Nullptr",
  2: "DecltypeAuto",
  3: "Auto",
  4: "Bool",
  5: "SignedChar",
  6: "ShortInt",
  7: "Int",
  8: "LongInt",
  9: "LongLongInt",
  10: "Int128",
  11: "UnsignedChar",
  12: "UnsignedShortInt",
  13: "UnsignedInt",
  14: "UnsignedLongInt",
  15: "UnsignedLongLongInt",
  16: "UnsignedInt128",
  17: "Char",
  18: "Char8",
  19: "Char16",
  20: "Char32",
  21: "WideChar",
  22: "Float",
  23: "Double",
  24: "LongDouble",
  25: "Half",
  26: "Float16",
  27: "Float128",
  28: "Qual",
  29: "BoundedArray",
  30: "UnboundedArray",
  31: "Pointer",
  32: "LvalueReference",
  33: "RvalueReference",
  34: "Function",
  35: "Class",
  36: "Enum",
  37: "ScopedEnum",
  38: "MemberObjectPointer",
  39: "MemberFunctionPointer",
  40: "BlockPointer",
  41: "Namespace",
  42: "TypeParameter",
  43: "TemplateTypeParameter",
  44: "TemplateTypeParameterSpecialization",
  45: "PackExpansion",
  46: "Decltype",
  47: "UnresolvedName",
  48: "UnresolvedBoundedArray",
  49: "UnresolvedUnderlying",
  50: "UnresolvedPackIndex",
  51: "UnresolvedBuiltin",
  52: "OverloadSet",
  53: "BuiltinVaList",
  54: "BuiltinMetaInfo",
  55: "BitInt",
  56: "UnsignedBitInt",
  57: "UnresolvedBitInt",
  58: "Vector",
  59: "UnresolvedVector",
  60: "Complex",
  61: "Atomic",
  62: "Sve",
};
/** @category Enumerations */
export type NameKind =
  | "Identifier"
  | "OperatorId"
  | "DestructorId"
  | "LiteralOperatorId"
  | "ConversionFunctionId"
  | "TemplateId";
const nameKindNames: Record<number, NameKind> = {
  0: "Identifier",
  1: "OperatorId",
  2: "DestructorId",
  3: "LiteralOperatorId",
  4: "ConversionFunctionId",
  5: "TemplateId",
};
/** @category Enumerations */
export type AttributeKind =
  | "AbiTag"
  | "AddressSpace"
  | "Alias"
  | "Aligned"
  | "AlwaysInline"
  | "Asm"
  | "Assume"
  | "Blocks"
  | "Buffer"
  | "Constructor"
  | "Deprecated"
  | "Destructor"
  | "EnableIf"
  | "ExcludeFromExplicitInstantiation"
  | "ExportName"
  | "ExtVectorType"
  | "Fallthrough"
  | "GlobalId"
  | "GnuInline"
  | "ImportModule"
  | "ImportName"
  | "Indeterminate"
  | "Kernel"
  | "Likely"
  | "LocalId"
  | "MaybeUnused"
  | "NoUniqueAddress"
  | "Nodiscard"
  | "Noescape"
  | "Noinline"
  | "Noreturn"
  | "Nothrow"
  | "Packed"
  | "Section"
  | "TrivialAbi"
  | "Unlikely"
  | "Used"
  | "UsingIfExists"
  | "VectorSize"
  | "WarnUnusedResult"
  | "Weak"
  | "WorkgroupId"
  | "WorkgroupSize";
const attributeKindNames: Record<number, AttributeKind> = {
  0: "AbiTag",
  1: "AddressSpace",
  2: "Alias",
  3: "Aligned",
  4: "AlwaysInline",
  5: "Asm",
  6: "Assume",
  7: "Blocks",
  8: "Buffer",
  9: "Constructor",
  10: "Deprecated",
  11: "Destructor",
  12: "EnableIf",
  13: "ExcludeFromExplicitInstantiation",
  14: "ExportName",
  15: "ExtVectorType",
  16: "Fallthrough",
  17: "GlobalId",
  18: "GnuInline",
  19: "ImportModule",
  20: "ImportName",
  21: "Indeterminate",
  22: "Kernel",
  23: "Likely",
  24: "LocalId",
  25: "MaybeUnused",
  26: "NoUniqueAddress",
  27: "Nodiscard",
  28: "Noescape",
  29: "Noinline",
  30: "Noreturn",
  31: "Nothrow",
  32: "Packed",
  33: "Section",
  34: "TrivialAbi",
  35: "Unlikely",
  36: "Used",
  37: "UsingIfExists",
  38: "VectorSize",
  39: "WarnUnusedResult",
  40: "Weak",
  41: "WorkgroupId",
  42: "WorkgroupSize",
};
/** @category Enumerations */
export type ValueCategory = "None" | "LValue" | "XValue" | "PrValue";
const valueCategoryNames: Record<number, ValueCategory> = {
  0: "None",
  1: "LValue",
  2: "XValue",
  3: "PrValue",
};
/** @category Enumerations */
export type ImplicitCastKind =
  | "Identity"
  | "LValueToRValueConversion"
  | "ArrayToPointerConversion"
  | "FunctionToPointerConversion"
  | "IntegralPromotion"
  | "FloatingPointPromotion"
  | "IntegralConversion"
  | "FloatingPointConversion"
  | "FloatingIntegralConversion"
  | "PointerConversion"
  | "PointerToMemberConversion"
  | "DerivedToBaseConversion"
  | "BaseToDerivedConversion"
  | "BooleanConversion"
  | "FunctionPointerConversion"
  | "QualificationConversion"
  | "VectorSplat"
  | "VectorConversion"
  | "AtomicToNonAtomic"
  | "NonAtomicToAtomic"
  | "RealToComplexConversion"
  | "ComplexToRealConversion"
  | "ComplexConversion"
  | "TemporaryMaterializationConversion"
  | "UserDefinedConversion"
  | "AddressSpaceConversion"
  | "BlockPointerConversion";
const implicitCastKindNames: Record<number, ImplicitCastKind> = {
  0: "Identity",
  1: "LValueToRValueConversion",
  2: "ArrayToPointerConversion",
  3: "FunctionToPointerConversion",
  4: "IntegralPromotion",
  5: "FloatingPointPromotion",
  6: "IntegralConversion",
  7: "FloatingPointConversion",
  8: "FloatingIntegralConversion",
  9: "PointerConversion",
  10: "PointerToMemberConversion",
  11: "DerivedToBaseConversion",
  12: "BaseToDerivedConversion",
  13: "BooleanConversion",
  14: "FunctionPointerConversion",
  15: "QualificationConversion",
  16: "VectorSplat",
  17: "VectorConversion",
  18: "AtomicToNonAtomic",
  19: "NonAtomicToAtomic",
  20: "RealToComplexConversion",
  21: "ComplexToRealConversion",
  22: "ComplexConversion",
  23: "TemporaryMaterializationConversion",
  24: "UserDefinedConversion",
  25: "AddressSpaceConversion",
  26: "BlockPointerConversion",
};
/** @category Enumerations */
export type ConstantEvaluationKind =
  "None" | "ManifestlyConstantEvaluated" | "ImmediateInvocation";
const constantEvaluationKindNames: Record<number, ConstantEvaluationKind> = {
  0: "None",
  1: "ManifestlyConstantEvaluated",
  2: "ImmediateInvocation",
};
/** @category Enumerations */
export type BuiltinTypeTraitKind =
  | "none"
  | "__array_rank"
  | "__builtin_types_compatible_p"
  | "__has_trivial_constructor"
  | "__has_trivial_destructor"
  | "__has_unique_object_representations"
  | "__has_virtual_destructor"
  | "__is_abstract"
  | "__is_aggregate"
  | "__is_arithmetic"
  | "__is_array"
  | "__is_assignable"
  | "__is_base_of"
  | "__is_bounded_array"
  | "__is_class"
  | "__is_compound"
  | "__is_const"
  | "__is_constructible"
  | "__is_convertible_to"
  | "__is_convertible"
  | "__is_destructible"
  | "__is_empty"
  | "__is_enum"
  | "__is_final"
  | "__is_floating_point"
  | "__is_function"
  | "__is_fundamental"
  | "__is_integral"
  | "__is_layout_compatible"
  | "__is_literal_type"
  | "__is_lvalue_reference"
  | "__is_member_function_pointer"
  | "__is_member_object_pointer"
  | "__is_member_pointer"
  | "__is_nothrow_assignable"
  | "__is_nothrow_constructible"
  | "__is_nothrow_destructible"
  | "__is_null_pointer"
  | "__is_object"
  | "__is_pod"
  | "__is_pointer"
  | "__is_polymorphic"
  | "__is_reference"
  | "__is_rvalue_reference"
  | "__is_same_as"
  | "__is_same"
  | "__is_scalar"
  | "__is_scoped_enum"
  | "__is_signed"
  | "__is_standard_layout"
  | "__is_swappable_with"
  | "__is_trivial"
  | "__is_trivially_assignable"
  | "__is_trivially_constructible"
  | "__is_trivially_copyable"
  | "__is_trivially_destructible"
  | "__is_unbounded_array"
  | "__is_union"
  | "__is_unsigned"
  | "__is_void"
  | "__is_volatile"
  | "__reference_constructs_from_temporary"
  | "__reference_converts_from_temporary"
  | "__builtin_is_structural"
  | "__builtin_is_implicit_lifetime"
  | "__builtin_is_virtual_base_of"
  | "__builtin_lt_synthesizes_from_spaceship"
  | "__builtin_le_synthesizes_from_spaceship"
  | "__builtin_gt_synthesizes_from_spaceship"
  | "__builtin_ge_synthesizes_from_spaceship"
  | "__is_pointer_interconvertible_base_of";
const builtinTypeTraitKindNames: Record<number, BuiltinTypeTraitKind> = {
  0: "none",
  1: "__array_rank",
  2: "__builtin_types_compatible_p",
  3: "__has_trivial_constructor",
  4: "__has_trivial_destructor",
  5: "__has_unique_object_representations",
  6: "__has_virtual_destructor",
  7: "__is_abstract",
  8: "__is_aggregate",
  9: "__is_arithmetic",
  10: "__is_array",
  11: "__is_assignable",
  12: "__is_base_of",
  13: "__is_bounded_array",
  14: "__is_class",
  15: "__is_compound",
  16: "__is_const",
  17: "__is_constructible",
  18: "__is_convertible_to",
  19: "__is_convertible",
  20: "__is_destructible",
  21: "__is_empty",
  22: "__is_enum",
  23: "__is_final",
  24: "__is_floating_point",
  25: "__is_function",
  26: "__is_fundamental",
  27: "__is_integral",
  28: "__is_layout_compatible",
  29: "__is_literal_type",
  30: "__is_lvalue_reference",
  31: "__is_member_function_pointer",
  32: "__is_member_object_pointer",
  33: "__is_member_pointer",
  34: "__is_nothrow_assignable",
  35: "__is_nothrow_constructible",
  36: "__is_nothrow_destructible",
  37: "__is_null_pointer",
  38: "__is_object",
  39: "__is_pod",
  40: "__is_pointer",
  41: "__is_polymorphic",
  42: "__is_reference",
  43: "__is_rvalue_reference",
  44: "__is_same_as",
  45: "__is_same",
  46: "__is_scalar",
  47: "__is_scoped_enum",
  48: "__is_signed",
  49: "__is_standard_layout",
  50: "__is_swappable_with",
  51: "__is_trivial",
  52: "__is_trivially_assignable",
  53: "__is_trivially_constructible",
  54: "__is_trivially_copyable",
  55: "__is_trivially_destructible",
  56: "__is_unbounded_array",
  57: "__is_union",
  58: "__is_unsigned",
  59: "__is_void",
  60: "__is_volatile",
  61: "__reference_constructs_from_temporary",
  62: "__reference_converts_from_temporary",
  63: "__builtin_is_structural",
  64: "__builtin_is_implicit_lifetime",
  65: "__builtin_is_virtual_base_of",
  66: "__builtin_lt_synthesizes_from_spaceship",
  67: "__builtin_le_synthesizes_from_spaceship",
  68: "__builtin_gt_synthesizes_from_spaceship",
  69: "__builtin_ge_synthesizes_from_spaceship",
  70: "__is_pointer_interconvertible_base_of",
};
/** @category Enumerations */
export type UnaryBuiltinTypeKind =
  | "none"
  | "__add_lvalue_reference"
  | "__add_pointer"
  | "__add_rvalue_reference"
  | "__decay"
  | "__make_signed"
  | "__make_unsigned"
  | "__remove_all_extents"
  | "__remove_const"
  | "__remove_cv"
  | "__remove_cvref"
  | "__remove_extent"
  | "__remove_pointer"
  | "__remove_reference_t"
  | "__remove_restrict"
  | "__remove_volatile";
const unaryBuiltinTypeKindNames: Record<number, UnaryBuiltinTypeKind> = {
  0: "none",
  1: "__add_lvalue_reference",
  2: "__add_pointer",
  3: "__add_rvalue_reference",
  4: "__decay",
  5: "__make_signed",
  6: "__make_unsigned",
  7: "__remove_all_extents",
  8: "__remove_const",
  9: "__remove_cv",
  10: "__remove_cvref",
  11: "__remove_extent",
  12: "__remove_pointer",
  13: "__remove_reference_t",
  14: "__remove_restrict",
  15: "__remove_volatile",
};
/** @category Enumerations */
export type BinaryBuiltinTypeKind = "none";
const binaryBuiltinTypeKindNames: Record<number, BinaryBuiltinTypeKind> = {
  0: "none",
};
/** @category Enumerations */
export type IntegerLiteral_Radix =
  "Decimal" | "Hexadecimal" | "Octal" | "Binary";
const integerLiteral_RadixNames: Record<number, IntegerLiteral_Radix> = {
  0: "Decimal",
  1: "Hexadecimal",
  2: "Octal",
  3: "Binary",
};
/** @category Enumerations */
export type FloatLiteral_Components_FloatingPointSuffix =
  "None" | "F" | "L" | "F16" | "F32" | "F64" | "F128" | "BF16" | "Q";
const floatLiteral_Components_FloatingPointSuffixNames: Record<
  number,
  FloatLiteral_Components_FloatingPointSuffix
> = {
  0: "None",
  1: "F",
  2: "L",
  3: "F16",
  4: "F32",
  5: "F64",
  6: "F128",
  7: "BF16",
  8: "Q",
};
/** @category Enumerations */
export type StringLiteralEncoding =
  "None" | "Wide" | "Utf8" | "Utf16" | "Utf32";
const stringLiteralEncodingNames: Record<number, StringLiteralEncoding> = {
  0: "None",
  1: "Wide",
  2: "Utf8",
  3: "Utf16",
  4: "Utf32",
};
/** @category Enumerations */
export type BuiltinFunctionKind =
  | "none"
  | "__atomic_add_fetch"
  | "__atomic_always_lock_free"
  | "__atomic_and_fetch"
  | "__atomic_clear"
  | "__atomic_compare_exchange"
  | "__atomic_compare_exchange_n"
  | "__atomic_exchange"
  | "__atomic_exchange_n"
  | "__atomic_fetch_add"
  | "__atomic_fetch_and"
  | "__atomic_fetch_nand"
  | "__atomic_fetch_or"
  | "__atomic_fetch_sub"
  | "__atomic_fetch_xor"
  | "__atomic_is_lock_free"
  | "__atomic_load"
  | "__atomic_load_n"
  | "__atomic_nand_fetch"
  | "__atomic_or_fetch"
  | "__atomic_signal_fence"
  | "__atomic_store"
  | "__atomic_store_n"
  | "__atomic_sub_fetch"
  | "__atomic_test_and_set"
  | "__atomic_thread_fence"
  | "__atomic_xor_fetch"
  | "__builtin_COLUMN"
  | "__builtin_FILE"
  | "__builtin_FUNCTION"
  | "__builtin_LINE"
  | "__builtin__Exit"
  | "__builtin___CFStringMakeConstantString"
  | "__builtin___cospi"
  | "__builtin___cospif"
  | "__builtin___exp10"
  | "__builtin___exp10f"
  | "__builtin___finite"
  | "__builtin___finitef"
  | "__builtin___finitel"
  | "__builtin___sinpi"
  | "__builtin___sinpif"
  | "__builtin___tanpi"
  | "__builtin___tanpif"
  | "__builtin_abort"
  | "__builtin_abs"
  | "__builtin_acos"
  | "__builtin_acosf"
  | "__builtin_acosh"
  | "__builtin_acoshf"
  | "__builtin_acoshl"
  | "__builtin_acosl"
  | "__builtin_add_overflow"
  | "__builtin_addc"
  | "__builtin_addcb"
  | "__builtin_addcl"
  | "__builtin_addcll"
  | "__builtin_addcs"
  | "__builtin_addressof"
  | "__builtin_aligned_alloc"
  | "__builtin_alloca"
  | "__builtin_alloca_with_align"
  | "__builtin_asin"
  | "__builtin_asinf"
  | "__builtin_asinh"
  | "__builtin_asinhf"
  | "__builtin_asinhl"
  | "__builtin_asinl"
  | "__builtin_assume"
  | "__builtin_assume_aligned"
  | "__builtin_assume_dereferenceable"
  | "__builtin_atan"
  | "__builtin_atan2"
  | "__builtin_atan2f"
  | "__builtin_atan2l"
  | "__builtin_atanf"
  | "__builtin_atanh"
  | "__builtin_atanhf"
  | "__builtin_atanhl"
  | "__builtin_atanl"
  | "__builtin_bcmp"
  | "__builtin_bcopy"
  | "__builtin_bswap16"
  | "__builtin_bswap32"
  | "__builtin_bswap64"
  | "__builtin_bzero"
  | "__builtin_c23_va_start"
  | "__builtin_cabs"
  | "__builtin_cabsf"
  | "__builtin_cabsl"
  | "__builtin_cacos"
  | "__builtin_cacosf"
  | "__builtin_cacosh"
  | "__builtin_cacoshf"
  | "__builtin_cacoshl"
  | "__builtin_cacosl"
  | "__builtin_carg"
  | "__builtin_cargf"
  | "__builtin_cargl"
  | "__builtin_casin"
  | "__builtin_casinf"
  | "__builtin_casinh"
  | "__builtin_casinhf"
  | "__builtin_casinhl"
  | "__builtin_casinl"
  | "__builtin_catan"
  | "__builtin_catanf"
  | "__builtin_catanh"
  | "__builtin_catanhf"
  | "__builtin_catanhl"
  | "__builtin_catanl"
  | "__builtin_cbrt"
  | "__builtin_cbrtf"
  | "__builtin_cbrtl"
  | "__builtin_ccos"
  | "__builtin_ccosf"
  | "__builtin_ccosh"
  | "__builtin_ccoshf"
  | "__builtin_ccoshl"
  | "__builtin_ccosl"
  | "__builtin_ceil"
  | "__builtin_ceilf"
  | "__builtin_ceill"
  | "__builtin_cexp"
  | "__builtin_cexpf"
  | "__builtin_cexpl"
  | "__builtin_cimag"
  | "__builtin_cimagf"
  | "__builtin_cimagl"
  | "__builtin_clog"
  | "__builtin_clogf"
  | "__builtin_clogl"
  | "__builtin_clrsb"
  | "__builtin_clrsbl"
  | "__builtin_clrsbll"
  | "__builtin_clz"
  | "__builtin_clzg"
  | "__builtin_clzl"
  | "__builtin_clzll"
  | "__builtin_clzs"
  | "__builtin_complex"
  | "__builtin_conj"
  | "__builtin_conjf"
  | "__builtin_conjl"
  | "__builtin_constant_p"
  | "__builtin_copysign"
  | "__builtin_copysignf"
  | "__builtin_copysignl"
  | "__builtin_coro_destroy"
  | "__builtin_coro_done"
  | "__builtin_coro_noop"
  | "__builtin_coro_promise"
  | "__builtin_coro_resume"
  | "__builtin_cos"
  | "__builtin_cosf"
  | "__builtin_cosh"
  | "__builtin_coshf"
  | "__builtin_coshl"
  | "__builtin_cosl"
  | "__builtin_cpow"
  | "__builtin_cpowf"
  | "__builtin_cpowl"
  | "__builtin_cproj"
  | "__builtin_cprojf"
  | "__builtin_cprojl"
  | "__builtin_creal"
  | "__builtin_crealf"
  | "__builtin_creall"
  | "__builtin_csin"
  | "__builtin_csinf"
  | "__builtin_csinh"
  | "__builtin_csinhf"
  | "__builtin_csinhl"
  | "__builtin_csinl"
  | "__builtin_csqrt"
  | "__builtin_csqrtf"
  | "__builtin_csqrtl"
  | "__builtin_ctan"
  | "__builtin_ctanf"
  | "__builtin_ctanh"
  | "__builtin_ctanhf"
  | "__builtin_ctanhl"
  | "__builtin_ctanl"
  | "__builtin_ctz"
  | "__builtin_ctzg"
  | "__builtin_ctzl"
  | "__builtin_ctzll"
  | "__builtin_ctzs"
  | "__builtin_cxx_control_barrier"
  | "__builtin_cxx_memory_barrier"
  | "__builtin_elementwise_add_sat"
  | "__builtin_elementwise_sub_sat"
  | "__builtin_erf"
  | "__builtin_erfc"
  | "__builtin_erfcf"
  | "__builtin_erfcl"
  | "__builtin_erff"
  | "__builtin_erfl"
  | "__builtin_exit"
  | "__builtin_exp"
  | "__builtin_exp2"
  | "__builtin_exp2f"
  | "__builtin_exp2l"
  | "__builtin_expect"
  | "__builtin_expf"
  | "__builtin_expl"
  | "__builtin_expm1"
  | "__builtin_expm1f"
  | "__builtin_expm1l"
  | "__builtin_fabs"
  | "__builtin_fabsf"
  | "__builtin_fabsf128"
  | "__builtin_fabsl"
  | "__builtin_fdim"
  | "__builtin_fdimf"
  | "__builtin_fdiml"
  | "__builtin_ffs"
  | "__builtin_ffsl"
  | "__builtin_ffsll"
  | "__builtin_finite"
  | "__builtin_finitef"
  | "__builtin_finitel"
  | "__builtin_floor"
  | "__builtin_floorf"
  | "__builtin_floorl"
  | "__builtin_fma"
  | "__builtin_fmaf"
  | "__builtin_fmal"
  | "__builtin_fmax"
  | "__builtin_fmaxf"
  | "__builtin_fmaximum_num"
  | "__builtin_fmaximum_numf"
  | "__builtin_fmaximum_numl"
  | "__builtin_fmaxl"
  | "__builtin_fmin"
  | "__builtin_fminf"
  | "__builtin_fminimum_num"
  | "__builtin_fminimum_numf"
  | "__builtin_fminimum_numl"
  | "__builtin_fminl"
  | "__builtin_fmod"
  | "__builtin_fmodf"
  | "__builtin_fmodl"
  | "__builtin_fpclassify"
  | "__builtin_frame_address"
  | "__builtin_frexp"
  | "__builtin_frexpf"
  | "__builtin_frexpl"
  | "__builtin_huge_val"
  | "__builtin_huge_valf"
  | "__builtin_huge_vall"
  | "__builtin_hypot"
  | "__builtin_hypotf"
  | "__builtin_hypotl"
  | "__builtin_ia32_pause"
  | "__builtin_ilogb"
  | "__builtin_ilogbf"
  | "__builtin_ilogbl"
  | "__builtin_index"
  | "__builtin_inf"
  | "__builtin_inff"
  | "__builtin_infl"
  | "__builtin_invoke"
  | "__builtin_is_constant_evaluated"
  | "__builtin_is_within_lifetime"
  | "__builtin_isalnum"
  | "__builtin_isalpha"
  | "__builtin_isblank"
  | "__builtin_iscntrl"
  | "__builtin_isdigit"
  | "__builtin_isfinite"
  | "__builtin_isgraph"
  | "__builtin_isgreater"
  | "__builtin_isgreaterequal"
  | "__builtin_isinf"
  | "__builtin_isless"
  | "__builtin_islessequal"
  | "__builtin_islessgreater"
  | "__builtin_islower"
  | "__builtin_isnan"
  | "__builtin_isnormal"
  | "__builtin_isprint"
  | "__builtin_ispunct"
  | "__builtin_isspace"
  | "__builtin_isunordered"
  | "__builtin_isupper"
  | "__builtin_isxdigit"
  | "__builtin_labs"
  | "__builtin_ldexp"
  | "__builtin_ldexpf"
  | "__builtin_ldexpl"
  | "__builtin_lgamma"
  | "__builtin_lgammaf"
  | "__builtin_lgammal"
  | "__builtin_llabs"
  | "__builtin_llrint"
  | "__builtin_llrintf"
  | "__builtin_llrintl"
  | "__builtin_llround"
  | "__builtin_llroundf"
  | "__builtin_llroundl"
  | "__builtin_log"
  | "__builtin_log10"
  | "__builtin_log10f"
  | "__builtin_log10l"
  | "__builtin_log1p"
  | "__builtin_log1pf"
  | "__builtin_log1pl"
  | "__builtin_log2"
  | "__builtin_log2f"
  | "__builtin_log2l"
  | "__builtin_logb"
  | "__builtin_logbf"
  | "__builtin_logbl"
  | "__builtin_logf"
  | "__builtin_logl"
  | "__builtin_lrint"
  | "__builtin_lrintf"
  | "__builtin_lrintl"
  | "__builtin_lround"
  | "__builtin_lroundf"
  | "__builtin_lroundl"
  | "__builtin_memccpy"
  | "__builtin_memchr"
  | "__builtin_memcmp"
  | "__builtin_memcpy"
  | "__builtin_memmove"
  | "__builtin_mempcpy"
  | "__builtin_memset"
  | "__builtin_modf"
  | "__builtin_modff"
  | "__builtin_modfl"
  | "__builtin_mul_overflow"
  | "__builtin_nan"
  | "__builtin_nanf"
  | "__builtin_nanl"
  | "__builtin_nans"
  | "__builtin_nansf"
  | "__builtin_nansl"
  | "__builtin_nearbyint"
  | "__builtin_nearbyintf"
  | "__builtin_nearbyintl"
  | "__builtin_nextafter"
  | "__builtin_nextafterf"
  | "__builtin_nextafterl"
  | "__builtin_nexttoward"
  | "__builtin_nexttowardf"
  | "__builtin_nexttowardl"
  | "__builtin_operator_delete"
  | "__builtin_operator_new"
  | "__builtin_parity"
  | "__builtin_parityl"
  | "__builtin_parityll"
  | "__builtin_popcount"
  | "__builtin_popcountg"
  | "__builtin_popcountl"
  | "__builtin_popcountll"
  | "__builtin_pow"
  | "__builtin_powf"
  | "__builtin_powl"
  | "__builtin_reduce_add"
  | "__builtin_reduce_and"
  | "__builtin_reduce_mul"
  | "__builtin_reduce_or"
  | "__builtin_reduce_xor"
  | "__builtin_remainder"
  | "__builtin_remainderf"
  | "__builtin_remainderl"
  | "__builtin_remquo"
  | "__builtin_remquof"
  | "__builtin_remquol"
  | "__builtin_return_address"
  | "__builtin_rindex"
  | "__builtin_rint"
  | "__builtin_rintf"
  | "__builtin_rintl"
  | "__builtin_round"
  | "__builtin_roundeven"
  | "__builtin_roundevenf"
  | "__builtin_roundevenl"
  | "__builtin_roundf"
  | "__builtin_roundl"
  | "__builtin_sadd_overflow"
  | "__builtin_saddl_overflow"
  | "__builtin_saddll_overflow"
  | "__builtin_scalbln"
  | "__builtin_scalblnf"
  | "__builtin_scalblnl"
  | "__builtin_scalbn"
  | "__builtin_scalbnf"
  | "__builtin_scalbnl"
  | "__builtin_shufflevector"
  | "__builtin_signbit"
  | "__builtin_sin"
  | "__builtin_sincos"
  | "__builtin_sincosf"
  | "__builtin_sincosl"
  | "__builtin_sinf"
  | "__builtin_sinh"
  | "__builtin_sinhf"
  | "__builtin_sinhl"
  | "__builtin_sinl"
  | "__builtin_smul_overflow"
  | "__builtin_smull_overflow"
  | "__builtin_smulll_overflow"
  | "__builtin_source_location"
  | "__builtin_sqrt"
  | "__builtin_sqrtf"
  | "__builtin_sqrtl"
  | "__builtin_ssub_overflow"
  | "__builtin_ssubl_overflow"
  | "__builtin_ssubll_overflow"
  | "__builtin_stpcpy"
  | "__builtin_stpncpy"
  | "__builtin_strcasecmp"
  | "__builtin_strcat"
  | "__builtin_strchr"
  | "__builtin_strcmp"
  | "__builtin_strcpy"
  | "__builtin_strcspn"
  | "__builtin_strdup"
  | "__builtin_strerror"
  | "__builtin_strlcat"
  | "__builtin_strlcpy"
  | "__builtin_strlen"
  | "__builtin_strncasecmp"
  | "__builtin_strncat"
  | "__builtin_strncmp"
  | "__builtin_strncpy"
  | "__builtin_strndup"
  | "__builtin_strpbrk"
  | "__builtin_strrchr"
  | "__builtin_strspn"
  | "__builtin_strstr"
  | "__builtin_strtod"
  | "__builtin_strtof"
  | "__builtin_strtok"
  | "__builtin_strtol"
  | "__builtin_strtold"
  | "__builtin_strtoll"
  | "__builtin_strtoul"
  | "__builtin_strtoull"
  | "__builtin_strxfrm"
  | "__builtin_sub_overflow"
  | "__builtin_subc"
  | "__builtin_subcb"
  | "__builtin_subcl"
  | "__builtin_subcll"
  | "__builtin_subcs"
  | "__builtin_tan"
  | "__builtin_tanf"
  | "__builtin_tanh"
  | "__builtin_tanhf"
  | "__builtin_tanhl"
  | "__builtin_tanl"
  | "__builtin_tgamma"
  | "__builtin_tgammaf"
  | "__builtin_tgammal"
  | "__builtin_thread_pointer"
  | "__builtin_tolower"
  | "__builtin_toupper"
  | "__builtin_trap"
  | "__builtin_trunc"
  | "__builtin_truncf"
  | "__builtin_truncl"
  | "__builtin_uadd_overflow"
  | "__builtin_uaddl_overflow"
  | "__builtin_uaddll_overflow"
  | "__builtin_umul_overflow"
  | "__builtin_umull_overflow"
  | "__builtin_umulll_overflow"
  | "__builtin_unreachable"
  | "__builtin_usub_overflow"
  | "__builtin_usubl_overflow"
  | "__builtin_usubll_overflow"
  | "__builtin_va_copy"
  | "__builtin_va_end"
  | "__builtin_va_start"
  | "__builtin_vsnprintf"
  | "__builtin_wcschr"
  | "__builtin_wcscmp"
  | "__builtin_wcslen"
  | "__builtin_wcsncmp"
  | "__builtin_wmemchr"
  | "__builtin_wmemcmp"
  | "__builtin_wmemcpy"
  | "__builtin_wmemmove"
  | "__c11_atomic_compare_exchange_strong"
  | "__c11_atomic_compare_exchange_weak"
  | "__c11_atomic_exchange"
  | "__c11_atomic_fetch_add"
  | "__c11_atomic_fetch_and"
  | "__c11_atomic_fetch_nand"
  | "__c11_atomic_fetch_or"
  | "__c11_atomic_fetch_sub"
  | "__c11_atomic_fetch_xor"
  | "__c11_atomic_init"
  | "__c11_atomic_is_lock_free"
  | "__c11_atomic_load"
  | "__c11_atomic_signal_fence"
  | "__c11_atomic_store"
  | "__c11_atomic_thread_fence"
  | "__sync_add_and_fetch"
  | "__sync_and_and_fetch"
  | "__sync_bool_compare_and_swap"
  | "__sync_fetch_and_add"
  | "__sync_fetch_and_and"
  | "__sync_fetch_and_nand"
  | "__sync_fetch_and_or"
  | "__sync_fetch_and_sub"
  | "__sync_fetch_and_xor"
  | "__sync_lock_release"
  | "__sync_lock_test_and_set"
  | "__sync_nand_and_fetch"
  | "__sync_or_and_fetch"
  | "__sync_sub_and_fetch"
  | "__sync_synchronize"
  | "__sync_val_compare_and_swap"
  | "__sync_xor_and_fetch";
const builtinFunctionKindNames: Record<number, BuiltinFunctionKind> = {
  0: "none",
  1: "__atomic_add_fetch",
  2: "__atomic_always_lock_free",
  3: "__atomic_and_fetch",
  4: "__atomic_clear",
  5: "__atomic_compare_exchange",
  6: "__atomic_compare_exchange_n",
  7: "__atomic_exchange",
  8: "__atomic_exchange_n",
  9: "__atomic_fetch_add",
  10: "__atomic_fetch_and",
  11: "__atomic_fetch_nand",
  12: "__atomic_fetch_or",
  13: "__atomic_fetch_sub",
  14: "__atomic_fetch_xor",
  15: "__atomic_is_lock_free",
  16: "__atomic_load",
  17: "__atomic_load_n",
  18: "__atomic_nand_fetch",
  19: "__atomic_or_fetch",
  20: "__atomic_signal_fence",
  21: "__atomic_store",
  22: "__atomic_store_n",
  23: "__atomic_sub_fetch",
  24: "__atomic_test_and_set",
  25: "__atomic_thread_fence",
  26: "__atomic_xor_fetch",
  27: "__builtin_COLUMN",
  28: "__builtin_FILE",
  29: "__builtin_FUNCTION",
  30: "__builtin_LINE",
  31: "__builtin__Exit",
  32: "__builtin___CFStringMakeConstantString",
  33: "__builtin___cospi",
  34: "__builtin___cospif",
  35: "__builtin___exp10",
  36: "__builtin___exp10f",
  37: "__builtin___finite",
  38: "__builtin___finitef",
  39: "__builtin___finitel",
  40: "__builtin___sinpi",
  41: "__builtin___sinpif",
  42: "__builtin___tanpi",
  43: "__builtin___tanpif",
  44: "__builtin_abort",
  45: "__builtin_abs",
  46: "__builtin_acos",
  47: "__builtin_acosf",
  48: "__builtin_acosh",
  49: "__builtin_acoshf",
  50: "__builtin_acoshl",
  51: "__builtin_acosl",
  52: "__builtin_add_overflow",
  53: "__builtin_addc",
  54: "__builtin_addcb",
  55: "__builtin_addcl",
  56: "__builtin_addcll",
  57: "__builtin_addcs",
  58: "__builtin_addressof",
  59: "__builtin_aligned_alloc",
  60: "__builtin_alloca",
  61: "__builtin_alloca_with_align",
  62: "__builtin_asin",
  63: "__builtin_asinf",
  64: "__builtin_asinh",
  65: "__builtin_asinhf",
  66: "__builtin_asinhl",
  67: "__builtin_asinl",
  68: "__builtin_assume",
  69: "__builtin_assume_aligned",
  70: "__builtin_assume_dereferenceable",
  71: "__builtin_atan",
  72: "__builtin_atan2",
  73: "__builtin_atan2f",
  74: "__builtin_atan2l",
  75: "__builtin_atanf",
  76: "__builtin_atanh",
  77: "__builtin_atanhf",
  78: "__builtin_atanhl",
  79: "__builtin_atanl",
  80: "__builtin_bcmp",
  81: "__builtin_bcopy",
  82: "__builtin_bswap16",
  83: "__builtin_bswap32",
  84: "__builtin_bswap64",
  85: "__builtin_bzero",
  86: "__builtin_c23_va_start",
  87: "__builtin_cabs",
  88: "__builtin_cabsf",
  89: "__builtin_cabsl",
  90: "__builtin_cacos",
  91: "__builtin_cacosf",
  92: "__builtin_cacosh",
  93: "__builtin_cacoshf",
  94: "__builtin_cacoshl",
  95: "__builtin_cacosl",
  96: "__builtin_carg",
  97: "__builtin_cargf",
  98: "__builtin_cargl",
  99: "__builtin_casin",
  100: "__builtin_casinf",
  101: "__builtin_casinh",
  102: "__builtin_casinhf",
  103: "__builtin_casinhl",
  104: "__builtin_casinl",
  105: "__builtin_catan",
  106: "__builtin_catanf",
  107: "__builtin_catanh",
  108: "__builtin_catanhf",
  109: "__builtin_catanhl",
  110: "__builtin_catanl",
  111: "__builtin_cbrt",
  112: "__builtin_cbrtf",
  113: "__builtin_cbrtl",
  114: "__builtin_ccos",
  115: "__builtin_ccosf",
  116: "__builtin_ccosh",
  117: "__builtin_ccoshf",
  118: "__builtin_ccoshl",
  119: "__builtin_ccosl",
  120: "__builtin_ceil",
  121: "__builtin_ceilf",
  122: "__builtin_ceill",
  123: "__builtin_cexp",
  124: "__builtin_cexpf",
  125: "__builtin_cexpl",
  126: "__builtin_cimag",
  127: "__builtin_cimagf",
  128: "__builtin_cimagl",
  129: "__builtin_clog",
  130: "__builtin_clogf",
  131: "__builtin_clogl",
  132: "__builtin_clrsb",
  133: "__builtin_clrsbl",
  134: "__builtin_clrsbll",
  135: "__builtin_clz",
  136: "__builtin_clzg",
  137: "__builtin_clzl",
  138: "__builtin_clzll",
  139: "__builtin_clzs",
  140: "__builtin_complex",
  141: "__builtin_conj",
  142: "__builtin_conjf",
  143: "__builtin_conjl",
  144: "__builtin_constant_p",
  145: "__builtin_copysign",
  146: "__builtin_copysignf",
  147: "__builtin_copysignl",
  148: "__builtin_coro_destroy",
  149: "__builtin_coro_done",
  150: "__builtin_coro_noop",
  151: "__builtin_coro_promise",
  152: "__builtin_coro_resume",
  153: "__builtin_cos",
  154: "__builtin_cosf",
  155: "__builtin_cosh",
  156: "__builtin_coshf",
  157: "__builtin_coshl",
  158: "__builtin_cosl",
  159: "__builtin_cpow",
  160: "__builtin_cpowf",
  161: "__builtin_cpowl",
  162: "__builtin_cproj",
  163: "__builtin_cprojf",
  164: "__builtin_cprojl",
  165: "__builtin_creal",
  166: "__builtin_crealf",
  167: "__builtin_creall",
  168: "__builtin_csin",
  169: "__builtin_csinf",
  170: "__builtin_csinh",
  171: "__builtin_csinhf",
  172: "__builtin_csinhl",
  173: "__builtin_csinl",
  174: "__builtin_csqrt",
  175: "__builtin_csqrtf",
  176: "__builtin_csqrtl",
  177: "__builtin_ctan",
  178: "__builtin_ctanf",
  179: "__builtin_ctanh",
  180: "__builtin_ctanhf",
  181: "__builtin_ctanhl",
  182: "__builtin_ctanl",
  183: "__builtin_ctz",
  184: "__builtin_ctzg",
  185: "__builtin_ctzl",
  186: "__builtin_ctzll",
  187: "__builtin_ctzs",
  188: "__builtin_cxx_control_barrier",
  189: "__builtin_cxx_memory_barrier",
  190: "__builtin_elementwise_add_sat",
  191: "__builtin_elementwise_sub_sat",
  192: "__builtin_erf",
  193: "__builtin_erfc",
  194: "__builtin_erfcf",
  195: "__builtin_erfcl",
  196: "__builtin_erff",
  197: "__builtin_erfl",
  198: "__builtin_exit",
  199: "__builtin_exp",
  200: "__builtin_exp2",
  201: "__builtin_exp2f",
  202: "__builtin_exp2l",
  203: "__builtin_expect",
  204: "__builtin_expf",
  205: "__builtin_expl",
  206: "__builtin_expm1",
  207: "__builtin_expm1f",
  208: "__builtin_expm1l",
  209: "__builtin_fabs",
  210: "__builtin_fabsf",
  211: "__builtin_fabsf128",
  212: "__builtin_fabsl",
  213: "__builtin_fdim",
  214: "__builtin_fdimf",
  215: "__builtin_fdiml",
  216: "__builtin_ffs",
  217: "__builtin_ffsl",
  218: "__builtin_ffsll",
  219: "__builtin_finite",
  220: "__builtin_finitef",
  221: "__builtin_finitel",
  222: "__builtin_floor",
  223: "__builtin_floorf",
  224: "__builtin_floorl",
  225: "__builtin_fma",
  226: "__builtin_fmaf",
  227: "__builtin_fmal",
  228: "__builtin_fmax",
  229: "__builtin_fmaxf",
  230: "__builtin_fmaximum_num",
  231: "__builtin_fmaximum_numf",
  232: "__builtin_fmaximum_numl",
  233: "__builtin_fmaxl",
  234: "__builtin_fmin",
  235: "__builtin_fminf",
  236: "__builtin_fminimum_num",
  237: "__builtin_fminimum_numf",
  238: "__builtin_fminimum_numl",
  239: "__builtin_fminl",
  240: "__builtin_fmod",
  241: "__builtin_fmodf",
  242: "__builtin_fmodl",
  243: "__builtin_fpclassify",
  244: "__builtin_frame_address",
  245: "__builtin_frexp",
  246: "__builtin_frexpf",
  247: "__builtin_frexpl",
  248: "__builtin_huge_val",
  249: "__builtin_huge_valf",
  250: "__builtin_huge_vall",
  251: "__builtin_hypot",
  252: "__builtin_hypotf",
  253: "__builtin_hypotl",
  254: "__builtin_ia32_pause",
  255: "__builtin_ilogb",
  256: "__builtin_ilogbf",
  257: "__builtin_ilogbl",
  258: "__builtin_index",
  259: "__builtin_inf",
  260: "__builtin_inff",
  261: "__builtin_infl",
  262: "__builtin_invoke",
  263: "__builtin_is_constant_evaluated",
  264: "__builtin_is_within_lifetime",
  265: "__builtin_isalnum",
  266: "__builtin_isalpha",
  267: "__builtin_isblank",
  268: "__builtin_iscntrl",
  269: "__builtin_isdigit",
  270: "__builtin_isfinite",
  271: "__builtin_isgraph",
  272: "__builtin_isgreater",
  273: "__builtin_isgreaterequal",
  274: "__builtin_isinf",
  275: "__builtin_isless",
  276: "__builtin_islessequal",
  277: "__builtin_islessgreater",
  278: "__builtin_islower",
  279: "__builtin_isnan",
  280: "__builtin_isnormal",
  281: "__builtin_isprint",
  282: "__builtin_ispunct",
  283: "__builtin_isspace",
  284: "__builtin_isunordered",
  285: "__builtin_isupper",
  286: "__builtin_isxdigit",
  287: "__builtin_labs",
  288: "__builtin_ldexp",
  289: "__builtin_ldexpf",
  290: "__builtin_ldexpl",
  291: "__builtin_lgamma",
  292: "__builtin_lgammaf",
  293: "__builtin_lgammal",
  294: "__builtin_llabs",
  295: "__builtin_llrint",
  296: "__builtin_llrintf",
  297: "__builtin_llrintl",
  298: "__builtin_llround",
  299: "__builtin_llroundf",
  300: "__builtin_llroundl",
  301: "__builtin_log",
  302: "__builtin_log10",
  303: "__builtin_log10f",
  304: "__builtin_log10l",
  305: "__builtin_log1p",
  306: "__builtin_log1pf",
  307: "__builtin_log1pl",
  308: "__builtin_log2",
  309: "__builtin_log2f",
  310: "__builtin_log2l",
  311: "__builtin_logb",
  312: "__builtin_logbf",
  313: "__builtin_logbl",
  314: "__builtin_logf",
  315: "__builtin_logl",
  316: "__builtin_lrint",
  317: "__builtin_lrintf",
  318: "__builtin_lrintl",
  319: "__builtin_lround",
  320: "__builtin_lroundf",
  321: "__builtin_lroundl",
  322: "__builtin_memccpy",
  323: "__builtin_memchr",
  324: "__builtin_memcmp",
  325: "__builtin_memcpy",
  326: "__builtin_memmove",
  327: "__builtin_mempcpy",
  328: "__builtin_memset",
  329: "__builtin_modf",
  330: "__builtin_modff",
  331: "__builtin_modfl",
  332: "__builtin_mul_overflow",
  333: "__builtin_nan",
  334: "__builtin_nanf",
  335: "__builtin_nanl",
  336: "__builtin_nans",
  337: "__builtin_nansf",
  338: "__builtin_nansl",
  339: "__builtin_nearbyint",
  340: "__builtin_nearbyintf",
  341: "__builtin_nearbyintl",
  342: "__builtin_nextafter",
  343: "__builtin_nextafterf",
  344: "__builtin_nextafterl",
  345: "__builtin_nexttoward",
  346: "__builtin_nexttowardf",
  347: "__builtin_nexttowardl",
  348: "__builtin_operator_delete",
  349: "__builtin_operator_new",
  350: "__builtin_parity",
  351: "__builtin_parityl",
  352: "__builtin_parityll",
  353: "__builtin_popcount",
  354: "__builtin_popcountg",
  355: "__builtin_popcountl",
  356: "__builtin_popcountll",
  357: "__builtin_pow",
  358: "__builtin_powf",
  359: "__builtin_powl",
  360: "__builtin_reduce_add",
  361: "__builtin_reduce_and",
  362: "__builtin_reduce_mul",
  363: "__builtin_reduce_or",
  364: "__builtin_reduce_xor",
  365: "__builtin_remainder",
  366: "__builtin_remainderf",
  367: "__builtin_remainderl",
  368: "__builtin_remquo",
  369: "__builtin_remquof",
  370: "__builtin_remquol",
  371: "__builtin_return_address",
  372: "__builtin_rindex",
  373: "__builtin_rint",
  374: "__builtin_rintf",
  375: "__builtin_rintl",
  376: "__builtin_round",
  377: "__builtin_roundeven",
  378: "__builtin_roundevenf",
  379: "__builtin_roundevenl",
  380: "__builtin_roundf",
  381: "__builtin_roundl",
  382: "__builtin_sadd_overflow",
  383: "__builtin_saddl_overflow",
  384: "__builtin_saddll_overflow",
  385: "__builtin_scalbln",
  386: "__builtin_scalblnf",
  387: "__builtin_scalblnl",
  388: "__builtin_scalbn",
  389: "__builtin_scalbnf",
  390: "__builtin_scalbnl",
  391: "__builtin_shufflevector",
  392: "__builtin_signbit",
  393: "__builtin_sin",
  394: "__builtin_sincos",
  395: "__builtin_sincosf",
  396: "__builtin_sincosl",
  397: "__builtin_sinf",
  398: "__builtin_sinh",
  399: "__builtin_sinhf",
  400: "__builtin_sinhl",
  401: "__builtin_sinl",
  402: "__builtin_smul_overflow",
  403: "__builtin_smull_overflow",
  404: "__builtin_smulll_overflow",
  405: "__builtin_source_location",
  406: "__builtin_sqrt",
  407: "__builtin_sqrtf",
  408: "__builtin_sqrtl",
  409: "__builtin_ssub_overflow",
  410: "__builtin_ssubl_overflow",
  411: "__builtin_ssubll_overflow",
  412: "__builtin_stpcpy",
  413: "__builtin_stpncpy",
  414: "__builtin_strcasecmp",
  415: "__builtin_strcat",
  416: "__builtin_strchr",
  417: "__builtin_strcmp",
  418: "__builtin_strcpy",
  419: "__builtin_strcspn",
  420: "__builtin_strdup",
  421: "__builtin_strerror",
  422: "__builtin_strlcat",
  423: "__builtin_strlcpy",
  424: "__builtin_strlen",
  425: "__builtin_strncasecmp",
  426: "__builtin_strncat",
  427: "__builtin_strncmp",
  428: "__builtin_strncpy",
  429: "__builtin_strndup",
  430: "__builtin_strpbrk",
  431: "__builtin_strrchr",
  432: "__builtin_strspn",
  433: "__builtin_strstr",
  434: "__builtin_strtod",
  435: "__builtin_strtof",
  436: "__builtin_strtok",
  437: "__builtin_strtol",
  438: "__builtin_strtold",
  439: "__builtin_strtoll",
  440: "__builtin_strtoul",
  441: "__builtin_strtoull",
  442: "__builtin_strxfrm",
  443: "__builtin_sub_overflow",
  444: "__builtin_subc",
  445: "__builtin_subcb",
  446: "__builtin_subcl",
  447: "__builtin_subcll",
  448: "__builtin_subcs",
  449: "__builtin_tan",
  450: "__builtin_tanf",
  451: "__builtin_tanh",
  452: "__builtin_tanhf",
  453: "__builtin_tanhl",
  454: "__builtin_tanl",
  455: "__builtin_tgamma",
  456: "__builtin_tgammaf",
  457: "__builtin_tgammal",
  458: "__builtin_thread_pointer",
  459: "__builtin_tolower",
  460: "__builtin_toupper",
  461: "__builtin_trap",
  462: "__builtin_trunc",
  463: "__builtin_truncf",
  464: "__builtin_truncl",
  465: "__builtin_uadd_overflow",
  466: "__builtin_uaddl_overflow",
  467: "__builtin_uaddll_overflow",
  468: "__builtin_umul_overflow",
  469: "__builtin_umull_overflow",
  470: "__builtin_umulll_overflow",
  471: "__builtin_unreachable",
  472: "__builtin_usub_overflow",
  473: "__builtin_usubl_overflow",
  474: "__builtin_usubll_overflow",
  475: "__builtin_va_copy",
  476: "__builtin_va_end",
  477: "__builtin_va_start",
  478: "__builtin_vsnprintf",
  479: "__builtin_wcschr",
  480: "__builtin_wcscmp",
  481: "__builtin_wcslen",
  482: "__builtin_wcsncmp",
  483: "__builtin_wmemchr",
  484: "__builtin_wmemcmp",
  485: "__builtin_wmemcpy",
  486: "__builtin_wmemmove",
  487: "__c11_atomic_compare_exchange_strong",
  488: "__c11_atomic_compare_exchange_weak",
  489: "__c11_atomic_exchange",
  490: "__c11_atomic_fetch_add",
  491: "__c11_atomic_fetch_and",
  492: "__c11_atomic_fetch_nand",
  493: "__c11_atomic_fetch_or",
  494: "__c11_atomic_fetch_sub",
  495: "__c11_atomic_fetch_xor",
  496: "__c11_atomic_init",
  497: "__c11_atomic_is_lock_free",
  498: "__c11_atomic_load",
  499: "__c11_atomic_signal_fence",
  500: "__c11_atomic_store",
  501: "__c11_atomic_thread_fence",
  502: "__sync_add_and_fetch",
  503: "__sync_and_and_fetch",
  504: "__sync_bool_compare_and_swap",
  505: "__sync_fetch_and_add",
  506: "__sync_fetch_and_and",
  507: "__sync_fetch_and_nand",
  508: "__sync_fetch_and_or",
  509: "__sync_fetch_and_sub",
  510: "__sync_fetch_and_xor",
  511: "__sync_lock_release",
  512: "__sync_lock_test_and_set",
  513: "__sync_nand_and_fetch",
  514: "__sync_or_and_fetch",
  515: "__sync_sub_and_fetch",
  516: "__sync_synchronize",
  517: "__sync_val_compare_and_swap",
  518: "__sync_xor_and_fetch",
};
/** @category Enumerations */
export type BuiltinTemplateKind =
  | "none"
  | "__make_integer_seq"
  | "__type_pack_element"
  | "__builtin_common_type";
const builtinTemplateKindNames: Record<number, BuiltinTemplateKind> = {
  0: "none",
  1: "__make_integer_seq",
  2: "__type_pack_element",
  3: "__builtin_common_type",
};
/** @category Enumerations */
export type WellKnownName =
  | "none"
  | "std"
  | "align_val_t"
  | "byte"
  | "destroying_delete_t"
  | "initializer_list"
  | "nothrow_t"
  | "partial_ordering"
  | "reference_wrapper"
  | "source_location"
  | "strong_ordering"
  | "tuple_element"
  | "tuple_size"
  | "type_info"
  | "weak_ordering"
  | "equal"
  | "equivalent"
  | "greater"
  | "less"
  | "unordered"
  | "__func__"
  | "__FUNCTION__"
  | "__PRETTY_FUNCTION__"
  | "meta"
  | "dealias"
  | "is_type"
  | "is_type_alias"
  | "is_integral_type"
  | "is_void_type"
  | "is_null_pointer_type"
  | "is_floating_point_type"
  | "is_array_type"
  | "is_pointer_type"
  | "is_lvalue_reference_type"
  | "is_rvalue_reference_type"
  | "is_member_object_pointer_type"
  | "is_member_function_pointer_type"
  | "is_enum_type"
  | "is_union_type"
  | "is_class_type"
  | "is_function_type"
  | "is_reflection_type"
  | "is_reference_type"
  | "is_arithmetic_type"
  | "is_fundamental_type"
  | "is_object_type"
  | "is_scalar_type"
  | "is_compound_type"
  | "is_member_pointer_type"
  | "is_const_type"
  | "is_volatile_type"
  | "remove_const"
  | "remove_volatile"
  | "remove_cv"
  | "add_const"
  | "add_volatile"
  | "add_cv"
  | "remove_reference"
  | "add_lvalue_reference"
  | "add_rvalue_reference"
  | "is_trivially_copyable_type"
  | "is_standard_layout_type"
  | "is_empty_type"
  | "is_polymorphic_type"
  | "is_abstract_type"
  | "is_final_type"
  | "is_aggregate_type"
  | "is_signed_type"
  | "is_unsigned_type"
  | "is_bounded_array_type"
  | "is_unbounded_array_type"
  | "is_scoped_enum_type"
  | "is_destructible_type"
  | "is_trivially_destructible_type"
  | "is_nothrow_destructible_type"
  | "has_virtual_destructor"
  | "make_signed"
  | "make_unsigned"
  | "remove_extent"
  | "remove_all_extents"
  | "remove_pointer"
  | "add_pointer"
  | "remove_cvref"
  | "decay"
  | "underlying_type"
  | "is_same_type"
  | "is_base_of_type"
  | "is_virtual_base_of_type"
  | "is_convertible_type"
  | "is_assignable_type"
  | "is_trivially_assignable_type"
  | "is_nothrow_assignable_type"
  | "reference_constructs_from_temporary"
  | "reference_converts_from_temporary"
  | "rank"
  | "extent"
  | "is_default_constructible_type"
  | "is_copy_constructible_type"
  | "is_move_constructible_type"
  | "is_trivially_default_constructible_type"
  | "is_trivially_copy_constructible_type"
  | "is_trivially_move_constructible_type"
  | "is_nothrow_default_constructible_type"
  | "is_nothrow_copy_constructible_type"
  | "is_nothrow_move_constructible_type"
  | "is_copy_assignable_type"
  | "is_move_assignable_type"
  | "is_trivially_copy_assignable_type"
  | "is_trivially_move_assignable_type"
  | "is_nothrow_copy_assignable_type"
  | "is_nothrow_move_assignable_type"
  | "type_of"
  | "is_namespace"
  | "is_namespace_alias"
  | "is_variable"
  | "is_function"
  | "is_enumerator"
  | "is_template"
  | "is_function_template"
  | "is_variable_template"
  | "is_class_template"
  | "is_alias_template"
  | "is_concept"
  | "is_nonstatic_data_member"
  | "is_bit_field"
  | "is_mutable_member"
  | "has_default_member_initializer"
  | "return_type_of"
  | "is_structured_binding"
  | "has_unique_object_representations"
  | "is_nothrow_convertible_type"
  | "unwrap_reference"
  | "unwrap_ref_decay"
  | "is_structural_type"
  | "is_implicit_lifetime_type"
  | "is_layout_compatible_type"
  | "is_pointer_interconvertible_base_of_type"
  | "is_swappable_with_type"
  | "is_swappable_type"
  | "is_nothrow_swappable_with_type"
  | "is_nothrow_swappable_type"
  | "parameters_of"
  | "is_function_parameter"
  | "is_explicit_object_parameter"
  | "variable_of"
  | "has_default_argument"
  | "is_public"
  | "is_protected"
  | "is_private"
  | "is_virtual"
  | "is_pure_virtual"
  | "is_override"
  | "is_final"
  | "is_deleted"
  | "is_defaulted"
  | "is_user_provided"
  | "is_user_declared"
  | "is_explicit"
  | "is_noexcept"
  | "is_const"
  | "is_volatile"
  | "is_lvalue_reference_qualified"
  | "is_rvalue_reference_qualified"
  | "has_static_storage_duration"
  | "has_thread_storage_duration"
  | "has_automatic_storage_duration"
  | "is_conversion_function"
  | "is_operator_function"
  | "is_literal_operator"
  | "is_special_member_function"
  | "is_constructor"
  | "is_default_constructor"
  | "is_copy_constructor"
  | "is_move_constructor"
  | "is_assignment"
  | "is_copy_assignment"
  | "is_move_assignment"
  | "is_destructor"
  | "is_vararg_function"
  | "is_conversion_function_template"
  | "is_operator_function_template"
  | "is_literal_operator_template"
  | "is_constructor_template"
  | "is_class_member"
  | "is_namespace_member"
  | "is_static_member"
  | "is_base"
  | "has_parent"
  | "has_template_arguments"
  | "is_string_literal"
  | "template_of"
  | "is_complete_type"
  | "is_enumerable_type"
  | "enumerators_of"
  | "parent_of"
  | "size_of"
  | "alignment_of"
  | "bit_size_of"
  | "offset_of"
  | "operator_of"
  | "symbol_of"
  | "u8symbol_of"
  | "display_string_of"
  | "u8display_string_of"
  | "current_function"
  | "current_class"
  | "current_namespace"
  | "current"
  | "via"
  | "is_accessible"
  | "has_inaccessible_nonstatic_data_members"
  | "has_inaccessible_bases"
  | "has_inaccessible_subobjects"
  | "bases_of"
  | "static_data_members_of"
  | "nonstatic_data_members_of"
  | "subobjects_of"
  | "members_of"
  | "template_arguments_of"
  | "reflect_constant"
  | "reflect_object"
  | "reflect_function"
  | "object_of"
  | "is_value"
  | "is_object"
  | "has_identifier"
  | "identifier_of"
  | "u8identifier_of"
  | "source_location_of"
  | "has_internal_linkage"
  | "has_module_linkage"
  | "has_external_linkage"
  | "has_c_language_linkage"
  | "has_linkage"
  | "can_substitute"
  | "substitute"
  | "extract"
  | "constant_of"
  | "reflect_constant_array"
  | "reflect_constant_string"
  | "is_constructible_type"
  | "is_trivially_constructible_type"
  | "is_nothrow_constructible_type"
  | "is_invocable_type"
  | "is_invocable_r_type"
  | "is_nothrow_invocable_type"
  | "is_nothrow_invocable_r_type"
  | "is_invocable"
  | "is_invocable_r"
  | "is_nothrow_invocable"
  | "is_nothrow_invocable_r"
  | "invoke_result"
  | "common_type"
  | "common_reference"
  | "variant_size"
  | "variant_alternative"
  | "array"
  | "type_order"
  | "exception"
  | "_S_exception_cvt_to_utf8"
  | "_S_exception_cvt_from_utf8"
  | "data_member_spec"
  | "is_data_member_spec"
  | "define_aggregate";
const wellKnownNameNames: Record<number, WellKnownName> = {
  0: "none",
  1: "std",
  2: "align_val_t",
  3: "byte",
  4: "destroying_delete_t",
  5: "initializer_list",
  6: "nothrow_t",
  7: "partial_ordering",
  8: "reference_wrapper",
  9: "source_location",
  10: "strong_ordering",
  11: "tuple_element",
  12: "tuple_size",
  13: "type_info",
  14: "weak_ordering",
  15: "equal",
  16: "equivalent",
  17: "greater",
  18: "less",
  19: "unordered",
  20: "__func__",
  21: "__FUNCTION__",
  22: "__PRETTY_FUNCTION__",
  23: "meta",
  24: "dealias",
  25: "is_type",
  26: "is_type_alias",
  27: "is_integral_type",
  28: "is_void_type",
  29: "is_null_pointer_type",
  30: "is_floating_point_type",
  31: "is_array_type",
  32: "is_pointer_type",
  33: "is_lvalue_reference_type",
  34: "is_rvalue_reference_type",
  35: "is_member_object_pointer_type",
  36: "is_member_function_pointer_type",
  37: "is_enum_type",
  38: "is_union_type",
  39: "is_class_type",
  40: "is_function_type",
  41: "is_reflection_type",
  42: "is_reference_type",
  43: "is_arithmetic_type",
  44: "is_fundamental_type",
  45: "is_object_type",
  46: "is_scalar_type",
  47: "is_compound_type",
  48: "is_member_pointer_type",
  49: "is_const_type",
  50: "is_volatile_type",
  51: "remove_const",
  52: "remove_volatile",
  53: "remove_cv",
  54: "add_const",
  55: "add_volatile",
  56: "add_cv",
  57: "remove_reference",
  58: "add_lvalue_reference",
  59: "add_rvalue_reference",
  60: "is_trivially_copyable_type",
  61: "is_standard_layout_type",
  62: "is_empty_type",
  63: "is_polymorphic_type",
  64: "is_abstract_type",
  65: "is_final_type",
  66: "is_aggregate_type",
  67: "is_signed_type",
  68: "is_unsigned_type",
  69: "is_bounded_array_type",
  70: "is_unbounded_array_type",
  71: "is_scoped_enum_type",
  72: "is_destructible_type",
  73: "is_trivially_destructible_type",
  74: "is_nothrow_destructible_type",
  75: "has_virtual_destructor",
  76: "make_signed",
  77: "make_unsigned",
  78: "remove_extent",
  79: "remove_all_extents",
  80: "remove_pointer",
  81: "add_pointer",
  82: "remove_cvref",
  83: "decay",
  84: "underlying_type",
  85: "is_same_type",
  86: "is_base_of_type",
  87: "is_virtual_base_of_type",
  88: "is_convertible_type",
  89: "is_assignable_type",
  90: "is_trivially_assignable_type",
  91: "is_nothrow_assignable_type",
  92: "reference_constructs_from_temporary",
  93: "reference_converts_from_temporary",
  94: "rank",
  95: "extent",
  96: "is_default_constructible_type",
  97: "is_copy_constructible_type",
  98: "is_move_constructible_type",
  99: "is_trivially_default_constructible_type",
  100: "is_trivially_copy_constructible_type",
  101: "is_trivially_move_constructible_type",
  102: "is_nothrow_default_constructible_type",
  103: "is_nothrow_copy_constructible_type",
  104: "is_nothrow_move_constructible_type",
  105: "is_copy_assignable_type",
  106: "is_move_assignable_type",
  107: "is_trivially_copy_assignable_type",
  108: "is_trivially_move_assignable_type",
  109: "is_nothrow_copy_assignable_type",
  110: "is_nothrow_move_assignable_type",
  111: "type_of",
  112: "is_namespace",
  113: "is_namespace_alias",
  114: "is_variable",
  115: "is_function",
  116: "is_enumerator",
  117: "is_template",
  118: "is_function_template",
  119: "is_variable_template",
  120: "is_class_template",
  121: "is_alias_template",
  122: "is_concept",
  123: "is_nonstatic_data_member",
  124: "is_bit_field",
  125: "is_mutable_member",
  126: "has_default_member_initializer",
  127: "return_type_of",
  128: "is_structured_binding",
  129: "has_unique_object_representations",
  130: "is_nothrow_convertible_type",
  131: "unwrap_reference",
  132: "unwrap_ref_decay",
  133: "is_structural_type",
  134: "is_implicit_lifetime_type",
  135: "is_layout_compatible_type",
  136: "is_pointer_interconvertible_base_of_type",
  137: "is_swappable_with_type",
  138: "is_swappable_type",
  139: "is_nothrow_swappable_with_type",
  140: "is_nothrow_swappable_type",
  141: "parameters_of",
  142: "is_function_parameter",
  143: "is_explicit_object_parameter",
  144: "variable_of",
  145: "has_default_argument",
  146: "is_public",
  147: "is_protected",
  148: "is_private",
  149: "is_virtual",
  150: "is_pure_virtual",
  151: "is_override",
  152: "is_final",
  153: "is_deleted",
  154: "is_defaulted",
  155: "is_user_provided",
  156: "is_user_declared",
  157: "is_explicit",
  158: "is_noexcept",
  159: "is_const",
  160: "is_volatile",
  161: "is_lvalue_reference_qualified",
  162: "is_rvalue_reference_qualified",
  163: "has_static_storage_duration",
  164: "has_thread_storage_duration",
  165: "has_automatic_storage_duration",
  166: "is_conversion_function",
  167: "is_operator_function",
  168: "is_literal_operator",
  169: "is_special_member_function",
  170: "is_constructor",
  171: "is_default_constructor",
  172: "is_copy_constructor",
  173: "is_move_constructor",
  174: "is_assignment",
  175: "is_copy_assignment",
  176: "is_move_assignment",
  177: "is_destructor",
  178: "is_vararg_function",
  179: "is_conversion_function_template",
  180: "is_operator_function_template",
  181: "is_literal_operator_template",
  182: "is_constructor_template",
  183: "is_class_member",
  184: "is_namespace_member",
  185: "is_static_member",
  186: "is_base",
  187: "has_parent",
  188: "has_template_arguments",
  189: "is_string_literal",
  190: "template_of",
  191: "is_complete_type",
  192: "is_enumerable_type",
  193: "enumerators_of",
  194: "parent_of",
  195: "size_of",
  196: "alignment_of",
  197: "bit_size_of",
  198: "offset_of",
  199: "operator_of",
  200: "symbol_of",
  201: "u8symbol_of",
  202: "display_string_of",
  203: "u8display_string_of",
  204: "current_function",
  205: "current_class",
  206: "current_namespace",
  207: "current",
  208: "via",
  209: "is_accessible",
  210: "has_inaccessible_nonstatic_data_members",
  211: "has_inaccessible_bases",
  212: "has_inaccessible_subobjects",
  213: "bases_of",
  214: "static_data_members_of",
  215: "nonstatic_data_members_of",
  216: "subobjects_of",
  217: "members_of",
  218: "template_arguments_of",
  219: "reflect_constant",
  220: "reflect_object",
  221: "reflect_function",
  222: "object_of",
  223: "is_value",
  224: "is_object",
  225: "has_identifier",
  226: "identifier_of",
  227: "u8identifier_of",
  228: "source_location_of",
  229: "has_internal_linkage",
  230: "has_module_linkage",
  231: "has_external_linkage",
  232: "has_c_language_linkage",
  233: "has_linkage",
  234: "can_substitute",
  235: "substitute",
  236: "extract",
  237: "constant_of",
  238: "reflect_constant_array",
  239: "reflect_constant_string",
  240: "is_constructible_type",
  241: "is_trivially_constructible_type",
  242: "is_nothrow_constructible_type",
  243: "is_invocable_type",
  244: "is_invocable_r_type",
  245: "is_nothrow_invocable_type",
  246: "is_nothrow_invocable_r_type",
  247: "is_invocable",
  248: "is_invocable_r",
  249: "is_nothrow_invocable",
  250: "is_nothrow_invocable_r",
  251: "invoke_result",
  252: "common_type",
  253: "common_reference",
  254: "variant_size",
  255: "variant_alternative",
  256: "array",
  257: "type_order",
  258: "exception",
  259: "_S_exception_cvt_to_utf8",
  260: "_S_exception_cvt_from_utf8",
  261: "data_member_spec",
  262: "is_data_member_spec",
  263: "define_aggregate",
};
/** @category Enumerations */
export type AccessSpecifier = "Public" | "Protected" | "Private";
const accessSpecifierNames: Record<number, AccessSpecifier> = {
  0: "Public",
  1: "Protected",
  2: "Private",
};
/** @category Enumerations */
export type PlaceholderDeduction = "None" | "Deduced" | "Failed";
const placeholderDeductionNames: Record<number, PlaceholderDeduction> = {
  0: "None",
  1: "Deduced",
  2: "Failed",
};
/** @category Enumerations */
export type Severity = "Message" | "Note" | "Warning" | "Error" | "Fatal";
const severityNames: Record<number, Severity> = {
  0: "Message",
  1: "Note",
  2: "Warning",
  3: "Error",
  4: "Fatal",
};
/** @category Enumerations */
export type FriendKind =
  | "Entity"
  | "FunctionTemplateSpecialization"
  | "DependentMemberClass"
  | "DependentMemberFunction";
const friendKindNames: Record<number, FriendKind> = {
  0: "Entity",
  1: "FunctionTemplateSpecialization",
  2: "DependentMemberClass",
  3: "DependentMemberFunction",
};
/** @category Enumerations */
export type VTableLayout_SlotKind =
  "Function" | "CompleteDtor" | "DeletingDtor";
const vTableLayout_SlotKindNames: Record<number, VTableLayout_SlotKind> = {
  0: "Function",
  1: "CompleteDtor",
  2: "DeletingDtor",
};
/** @category Enumerations */
export type LanguageKind = "C" | "CXX";
const languageKindNames: Record<number, LanguageKind> = {
  0: "C",
  1: "CXX",
};
/** @category Enumerations */
export type PendingInstantiationState =
  "Unresolved" | "Resolving" | "RecursionDiagnosed" | "Resolved";
const pendingInstantiationStateNames: Record<
  number,
  PendingInstantiationState
> = {
  0: "Unresolved",
  1: "Resolving",
  2: "RecursionDiagnosed",
  3: "Resolved",
};
/** @category Enumerations */
export type CvQualifiers = "None" | "Const" | "Volatile" | "ConstVolatile";
const cvQualifiersNames: Record<number, CvQualifiers> = {
  0: "None",
  1: "Const",
  2: "Volatile",
  3: "ConstVolatile",
};
/** @category Enumerations */
export type TryBlockScope = "None" | "TryBlock" | "FunctionTryBlockHandler";
const tryBlockScopeNames: Record<number, TryBlockScope> = {
  0: "None",
  1: "TryBlock",
  2: "FunctionTryBlockHandler",
};
/** @category Enumerations */
export type ThreadLocalKind = "None" | "Cxx" | "Gnu";
const threadLocalKindNames: Record<number, ThreadLocalKind> = {
  0: "None",
  1: "Cxx",
  2: "Gnu",
};
/** @category Enumerations */
export type StructuredBindingKind = "None" | "Reference" | "Alias";
const structuredBindingKindNames: Record<number, StructuredBindingKind> = {
  0: "None",
  1: "Reference",
  2: "Alias",
};
/** @category Enumerations */
export type KernelInvocationIdKind = "Global" | "Local" | "Workgroup";
const kernelInvocationIdKindNames: Record<number, KernelInvocationIdKind> = {
  0: "Global",
  1: "Local",
  2: "Workgroup",
};
/** @category Enumerations */
export type Dependence = "Unexamined" | "NonDependent" | "Dependent";
const dependenceNames: Record<number, Dependence> = {
  0: "Unexamined",
  1: "NonDependent",
  2: "Dependent",
};
/** @category Enumerations */
export type RefQualifier = "None" | "Lvalue" | "Rvalue";
const refQualifierNames: Record<number, RefQualifier> = {
  0: "None",
  1: "Lvalue",
  2: "Rvalue",
};
/** @category Enumerations */
export type VectorKind = "Gnu" | "Ext";
const vectorKindNames: Record<number, VectorKind> = {
  0: "Gnu",
  1: "Ext",
};
/** @category Enumerations */
export type VectorSizeKind = "Bytes" | "Elements";
const vectorSizeKindNames: Record<number, VectorSizeKind> = {
  0: "Bytes",
  1: "Elements",
};
/** @category Enumerations */
export type SveTypeKind =
  | "T___SVBFLOAT16_T"
  | "T___SVBOOL_T"
  | "T___SVCOUNT_T"
  | "T___SVFLOAT16_T"
  | "T___SVFLOAT32_T"
  | "T___SVFLOAT64_T"
  | "T___SVINT16_T"
  | "T___SVINT32_T"
  | "T___SVINT64_T"
  | "T___SVINT8_T"
  | "T___SVMFLOAT8_T"
  | "T___SVUINT16_T"
  | "T___SVUINT32_T"
  | "T___SVUINT64_T"
  | "T___SVUINT8_T";
const sveTypeKindNames: Record<number, SveTypeKind> = {
  0: "T___SVBFLOAT16_T",
  1: "T___SVBOOL_T",
  2: "T___SVCOUNT_T",
  3: "T___SVFLOAT16_T",
  4: "T___SVFLOAT32_T",
  5: "T___SVFLOAT64_T",
  6: "T___SVINT16_T",
  7: "T___SVINT32_T",
  8: "T___SVINT64_T",
  9: "T___SVINT8_T",
  10: "T___SVMFLOAT8_T",
  11: "T___SVUINT16_T",
  12: "T___SVUINT32_T",
  13: "T___SVUINT64_T",
  14: "T___SVUINT8_T",
};
const astConstructors: Record<
  ASTKind,
  new (handle: number, owner: ModelOwner, kind: ASTKind) => AST
> = {
  TranslationUnit: TranslationUnitAST,
  ModuleUnit: ModuleUnitAST,
  SimpleDeclaration: SimpleDeclarationAST,
  AsmDeclaration: AsmDeclarationAST,
  NamespaceAliasDefinition: NamespaceAliasDefinitionAST,
  UsingDeclaration: UsingDeclarationAST,
  UsingEnumDeclaration: UsingEnumDeclarationAST,
  UsingDirective: UsingDirectiveAST,
  StaticAssertDeclaration: StaticAssertDeclarationAST,
  ConstevalBlockDeclaration: ConstevalBlockDeclarationAST,
  AliasDeclaration: AliasDeclarationAST,
  OpaqueEnumDeclaration: OpaqueEnumDeclarationAST,
  FunctionDefinition: FunctionDefinitionAST,
  TemplateDeclaration: TemplateDeclarationAST,
  ConceptDefinition: ConceptDefinitionAST,
  DeductionGuide: DeductionGuideAST,
  ExplicitInstantiation: ExplicitInstantiationAST,
  ExportDeclaration: ExportDeclarationAST,
  ExportCompoundDeclaration: ExportCompoundDeclarationAST,
  LinkageSpecification: LinkageSpecificationAST,
  NamespaceDefinition: NamespaceDefinitionAST,
  EmptyDeclaration: EmptyDeclarationAST,
  AttributeDeclaration: AttributeDeclarationAST,
  ModuleImportDeclaration: ModuleImportDeclarationAST,
  ParameterDeclaration: ParameterDeclarationAST,
  AccessDeclaration: AccessDeclarationAST,
  ForRangeDeclaration: ForRangeDeclarationAST,
  StructuredBindingDeclaration: StructuredBindingDeclarationAST,
  AsmOperand: AsmOperandAST,
  AsmQualifier: AsmQualifierAST,
  AsmClobber: AsmClobberAST,
  AsmGotoLabel: AsmGotoLabelAST,
  Splicer: SplicerAST,
  GlobalModuleFragment: GlobalModuleFragmentAST,
  PrivateModuleFragment: PrivateModuleFragmentAST,
  ModuleDeclaration: ModuleDeclarationAST,
  ModuleName: ModuleNameAST,
  ModuleQualifier: ModuleQualifierAST,
  ModulePartition: ModulePartitionAST,
  ImportName: ImportNameAST,
  InitDeclarator: InitDeclaratorAST,
  Declarator: DeclaratorAST,
  UsingDeclarator: UsingDeclaratorAST,
  Enumerator: EnumeratorAST,
  TypeId: TypeIdAST,
  Handler: HandlerAST,
  BaseSpecifier: BaseSpecifierAST,
  RequiresClause: RequiresClauseAST,
  ParameterDeclarationClause: ParameterDeclarationClauseAST,
  TrailingReturnType: TrailingReturnTypeAST,
  LambdaSpecifier: LambdaSpecifierAST,
  TypeConstraint: TypeConstraintAST,
  AttributeArgumentClause: AttributeArgumentClauseAST,
  Attribute: AttributeAST,
  AttributeUsingPrefix: AttributeUsingPrefixAST,
  NewPlacement: NewPlacementAST,
  NestedNamespaceSpecifier: NestedNamespaceSpecifierAST,
  LabeledStatement: LabeledStatementAST,
  CaseStatement: CaseStatementAST,
  DefaultStatement: DefaultStatementAST,
  ExpressionStatement: ExpressionStatementAST,
  CompoundStatement: CompoundStatementAST,
  IfStatement: IfStatementAST,
  ConstevalIfStatement: ConstevalIfStatementAST,
  SwitchStatement: SwitchStatementAST,
  WhileStatement: WhileStatementAST,
  DoStatement: DoStatementAST,
  ForRangeStatement: ForRangeStatementAST,
  ForStatement: ForStatementAST,
  BreakStatement: BreakStatementAST,
  ContinueStatement: ContinueStatementAST,
  ReturnStatement: ReturnStatementAST,
  CoroutineReturnStatement: CoroutineReturnStatementAST,
  GotoStatement: GotoStatementAST,
  DeclarationStatement: DeclarationStatementAST,
  TryBlockStatement: TryBlockStatementAST,
  CharLiteralExpression: CharLiteralExpressionAST,
  BoolLiteralExpression: BoolLiteralExpressionAST,
  IntLiteralExpression: IntLiteralExpressionAST,
  FloatLiteralExpression: FloatLiteralExpressionAST,
  NullptrLiteralExpression: NullptrLiteralExpressionAST,
  StringLiteralExpression: StringLiteralExpressionAST,
  UserDefinedStringLiteralExpression: UserDefinedStringLiteralExpressionAST,
  ObjectLiteralExpression: ObjectLiteralExpressionAST,
  ThisExpression: ThisExpressionAST,
  PackIndexExpression: PackIndexExpressionAST,
  GenericSelectionExpression: GenericSelectionExpressionAST,
  NestedStatementExpression: NestedStatementExpressionAST,
  DefaultInitializerExpression: DefaultInitializerExpressionAST,
  NestedExpression: NestedExpressionAST,
  IdExpression: IdExpressionAST,
  LambdaExpression: LambdaExpressionAST,
  BlockLiteralExpression: BlockLiteralExpressionAST,
  FoldExpression: FoldExpressionAST,
  RightFoldExpression: RightFoldExpressionAST,
  LeftFoldExpression: LeftFoldExpressionAST,
  RequiresExpression: RequiresExpressionAST,
  VaArgExpression: VaArgExpressionAST,
  SubscriptExpression: SubscriptExpressionAST,
  CallExpression: CallExpressionAST,
  TypeConstruction: TypeConstructionAST,
  BracedTypeConstruction: BracedTypeConstructionAST,
  SpliceMemberExpression: SpliceMemberExpressionAST,
  MemberExpression: MemberExpressionAST,
  PostIncrExpression: PostIncrExpressionAST,
  CppCastExpression: CppCastExpressionAST,
  BuiltinBitCastExpression: BuiltinBitCastExpressionAST,
  BuiltinConvertVectorExpression: BuiltinConvertVectorExpressionAST,
  BuiltinOffsetofExpression: BuiltinOffsetofExpressionAST,
  TypeidExpression: TypeidExpressionAST,
  TypeidOfTypeExpression: TypeidOfTypeExpressionAST,
  SpliceExpression: SpliceExpressionAST,
  GlobalScopeReflectExpression: GlobalScopeReflectExpressionAST,
  NamespaceReflectExpression: NamespaceReflectExpressionAST,
  TypeIdReflectExpression: TypeIdReflectExpressionAST,
  ReflectExpression: ReflectExpressionAST,
  LabelAddressExpression: LabelAddressExpressionAST,
  UnaryExpression: UnaryExpressionAST,
  AwaitExpression: AwaitExpressionAST,
  SizeofExpression: SizeofExpressionAST,
  SizeofTypeExpression: SizeofTypeExpressionAST,
  SizeofPackExpression: SizeofPackExpressionAST,
  AlignofTypeExpression: AlignofTypeExpressionAST,
  AlignofExpression: AlignofExpressionAST,
  NoexceptExpression: NoexceptExpressionAST,
  NewExpression: NewExpressionAST,
  DeleteExpression: DeleteExpressionAST,
  CastExpression: CastExpressionAST,
  ImplicitCastExpression: ImplicitCastExpressionAST,
  ConstExpression: ConstExpressionAST,
  BinaryExpression: BinaryExpressionAST,
  ConditionalExpression: ConditionalExpressionAST,
  YieldExpression: YieldExpressionAST,
  ThrowExpression: ThrowExpressionAST,
  AssignmentExpression: AssignmentExpressionAST,
  TargetExpression: TargetExpressionAST,
  RightExpression: RightExpressionAST,
  CompoundAssignmentExpression: CompoundAssignmentExpressionAST,
  PackExpansionExpression: PackExpansionExpressionAST,
  DesignatedInitializerClause: DesignatedInitializerClauseAST,
  TypeTraitExpression: TypeTraitExpressionAST,
  ConditionExpression: ConditionExpressionAST,
  EqualInitializer: EqualInitializerAST,
  BracedInitList: BracedInitListAST,
  ParenInitializer: ParenInitializerAST,
  ThreeWayComparisonExpression: ThreeWayComparisonExpressionAST,
  DefaultGenericAssociation: DefaultGenericAssociationAST,
  TypeGenericAssociation: TypeGenericAssociationAST,
  DotDesignator: DotDesignatorAST,
  SubscriptDesignator: SubscriptDesignatorAST,
  TemplateTypeParameter: TemplateTypeParameterAST,
  NonTypeTemplateParameter: NonTypeTemplateParameterAST,
  TypenameTypeParameter: TypenameTypeParameterAST,
  ConstraintTypeParameter: ConstraintTypeParameterAST,
  TypedefSpecifier: TypedefSpecifierAST,
  FriendSpecifier: FriendSpecifierAST,
  ConstevalSpecifier: ConstevalSpecifierAST,
  ConstinitSpecifier: ConstinitSpecifierAST,
  ConstexprSpecifier: ConstexprSpecifierAST,
  InlineSpecifier: InlineSpecifierAST,
  NoreturnSpecifier: NoreturnSpecifierAST,
  StaticSpecifier: StaticSpecifierAST,
  ExternSpecifier: ExternSpecifierAST,
  RegisterSpecifier: RegisterSpecifierAST,
  ThreadLocalSpecifier: ThreadLocalSpecifierAST,
  ThreadSpecifier: ThreadSpecifierAST,
  MutableSpecifier: MutableSpecifierAST,
  VirtualSpecifier: VirtualSpecifierAST,
  ExplicitSpecifier: ExplicitSpecifierAST,
  AutoTypeSpecifier: AutoTypeSpecifierAST,
  VoidTypeSpecifier: VoidTypeSpecifierAST,
  SizeTypeSpecifier: SizeTypeSpecifierAST,
  SignTypeSpecifier: SignTypeSpecifierAST,
  BuiltinTypeSpecifier: BuiltinTypeSpecifierAST,
  UnaryBuiltinTypeSpecifier: UnaryBuiltinTypeSpecifierAST,
  BinaryBuiltinTypeSpecifier: BinaryBuiltinTypeSpecifierAST,
  IntegralTypeSpecifier: IntegralTypeSpecifierAST,
  FloatingPointTypeSpecifier: FloatingPointTypeSpecifierAST,
  ComplexTypeSpecifier: ComplexTypeSpecifierAST,
  NamedTypeSpecifier: NamedTypeSpecifierAST,
  AtomicTypeSpecifier: AtomicTypeSpecifierAST,
  BitIntTypeSpecifier: BitIntTypeSpecifierAST,
  UnderlyingTypeSpecifier: UnderlyingTypeSpecifierAST,
  PackIndexTypeSpecifier: PackIndexTypeSpecifierAST,
  ElaboratedTypeSpecifier: ElaboratedTypeSpecifierAST,
  DecltypeAutoSpecifier: DecltypeAutoSpecifierAST,
  DecltypeSpecifier: DecltypeSpecifierAST,
  PlaceholderTypeSpecifier: PlaceholderTypeSpecifierAST,
  ConstQualifier: ConstQualifierAST,
  VolatileQualifier: VolatileQualifierAST,
  AtomicQualifier: AtomicQualifierAST,
  RestrictQualifier: RestrictQualifierAST,
  NullabilityQualifier: NullabilityQualifierAST,
  OpaqueEnumSpecifier: OpaqueEnumSpecifierAST,
  EnumSpecifier: EnumSpecifierAST,
  ClassSpecifier: ClassSpecifierAST,
  TypenameSpecifier: TypenameSpecifierAST,
  SplicerTypeSpecifier: SplicerTypeSpecifierAST,
  PointerOperator: PointerOperatorAST,
  ReferenceOperator: ReferenceOperatorAST,
  PtrToMemberOperator: PtrToMemberOperatorAST,
  BlockPointerOperator: BlockPointerOperatorAST,
  BitfieldDeclarator: BitfieldDeclaratorAST,
  ParameterPack: ParameterPackAST,
  IdDeclarator: IdDeclaratorAST,
  NestedDeclarator: NestedDeclaratorAST,
  FunctionDeclaratorChunk: FunctionDeclaratorChunkAST,
  ArrayDeclaratorChunk: ArrayDeclaratorChunkAST,
  NameId: NameIdAST,
  DestructorId: DestructorIdAST,
  DecltypeId: DecltypeIdAST,
  PackIndexId: PackIndexIdAST,
  OperatorFunctionId: OperatorFunctionIdAST,
  LiteralOperatorId: LiteralOperatorIdAST,
  ConversionFunctionId: ConversionFunctionIdAST,
  SimpleTemplateId: SimpleTemplateIdAST,
  LiteralOperatorTemplateId: LiteralOperatorTemplateIdAST,
  OperatorFunctionTemplateId: OperatorFunctionTemplateIdAST,
  GlobalNestedNameSpecifier: GlobalNestedNameSpecifierAST,
  SimpleNestedNameSpecifier: SimpleNestedNameSpecifierAST,
  DecltypeNestedNameSpecifier: DecltypeNestedNameSpecifierAST,
  PackIndexNestedNameSpecifier: PackIndexNestedNameSpecifierAST,
  TemplateNestedNameSpecifier: TemplateNestedNameSpecifierAST,
  DefaultFunctionBody: DefaultFunctionBodyAST,
  CompoundStatementFunctionBody: CompoundStatementFunctionBodyAST,
  TryStatementFunctionBody: TryStatementFunctionBodyAST,
  DeleteFunctionBody: DeleteFunctionBodyAST,
  TypeTemplateArgument: TypeTemplateArgumentAST,
  ExpressionTemplateArgument: ExpressionTemplateArgumentAST,
  ThrowExceptionSpecifier: ThrowExceptionSpecifierAST,
  NoexceptSpecifier: NoexceptSpecifierAST,
  SimpleRequirement: SimpleRequirementAST,
  CompoundRequirement: CompoundRequirementAST,
  TypeRequirement: TypeRequirementAST,
  NestedRequirement: NestedRequirementAST,
  NewParenInitializer: NewParenInitializerAST,
  NewBracedInitializer: NewBracedInitializerAST,
  ParenMemInitializer: ParenMemInitializerAST,
  BracedMemInitializer: BracedMemInitializerAST,
  ThisLambdaCapture: ThisLambdaCaptureAST,
  DerefThisLambdaCapture: DerefThisLambdaCaptureAST,
  SimpleLambdaCapture: SimpleLambdaCaptureAST,
  RefLambdaCapture: RefLambdaCaptureAST,
  RefInitLambdaCapture: RefInitLambdaCaptureAST,
  InitLambdaCapture: InitLambdaCaptureAST,
  EllipsisExceptionDeclaration: EllipsisExceptionDeclarationAST,
  TypeExceptionDeclaration: TypeExceptionDeclarationAST,
  CxxAttribute: CxxAttributeAST,
  GccAttribute: GccAttributeAST,
  AlignasAttribute: AlignasAttributeAST,
  AlignasTypeAttribute: AlignasTypeAttributeAST,
  AsmAttribute: AsmAttributeAST,
  ScopedAttributeToken: ScopedAttributeTokenAST,
  SimpleAttributeToken: SimpleAttributeTokenAST,
};
const symbolConstructors: Record<
  SymbolKind,
  new (handle: number, owner: ModelOwner, kind: SymbolKind) => Symbol
> = {
  Namespace: NamespaceSymbol,
  Concept: ConceptSymbol,
  DeductionGuide: DeductionGuideSymbol,
  BaseClass: BaseClassSymbol,
  InjectedClassName: InjectedClassNameSymbol,
  Unresolved: UnresolvedSymbol,
  Class: ClassSymbol,
  Enum: EnumSymbol,
  ScopedEnum: ScopedEnumSymbol,
  Function: FunctionSymbol,
  OverloadSet: OverloadSetSymbol,
  Lambda: LambdaSymbol,
  BlockLiteral: BlockLiteralSymbol,
  FunctionParameters: FunctionParametersSymbol,
  TemplateParameters: TemplateParametersSymbol,
  Block: BlockSymbol,
  TypeAlias: TypeAliasSymbol,
  Variable: VariableSymbol,
  Field: FieldSymbol,
  Parameter: ParameterSymbol,
  ParameterPack: ParameterPackSymbol,
  TypeParameter: TypeParameterSymbol,
  NonTypeParameter: NonTypeParameterSymbol,
  TemplateTypeParameter: TemplateTypeParameterSymbol,
  ConstraintTypeParameter: ConstraintTypeParameterSymbol,
  Enumerator: EnumeratorSymbol,
  NamespaceAlias: NamespaceAliasSymbol,
  UsingDeclaration: UsingDeclarationSymbol,
};
const typeConstructors: Record<
  TypeKind,
  new (handle: number, owner: ModelOwner, kind: TypeKind) => Type
> = {
  BuiltinVaList: BuiltinVaListType,
  BuiltinMetaInfo: BuiltinMetaInfoType,
  Void: VoidType,
  Nullptr: NullptrType,
  DecltypeAuto: DecltypeAutoType,
  Auto: AutoType,
  Bool: BoolType,
  SignedChar: SignedCharType,
  ShortInt: ShortIntType,
  Int: IntType,
  LongInt: LongIntType,
  LongLongInt: LongLongIntType,
  Int128: Int128Type,
  UnsignedChar: UnsignedCharType,
  UnsignedShortInt: UnsignedShortIntType,
  UnsignedInt: UnsignedIntType,
  UnsignedLongInt: UnsignedLongIntType,
  UnsignedLongLongInt: UnsignedLongLongIntType,
  UnsignedInt128: UnsignedInt128Type,
  Char: CharType,
  Char8: Char8Type,
  Char16: Char16Type,
  Char32: Char32Type,
  WideChar: WideCharType,
  Float: FloatType,
  Double: DoubleType,
  LongDouble: LongDoubleType,
  Half: HalfType,
  Float16: Float16Type,
  Float128: Float128Type,
  Qual: QualType,
  BoundedArray: BoundedArrayType,
  UnboundedArray: UnboundedArrayType,
  Pointer: PointerType,
  LvalueReference: LvalueReferenceType,
  RvalueReference: RvalueReferenceType,
  OverloadSet: OverloadSetType,
  Function: FunctionType,
  Class: ClassType,
  Enum: EnumType,
  ScopedEnum: ScopedEnumType,
  MemberObjectPointer: MemberObjectPointerType,
  MemberFunctionPointer: MemberFunctionPointerType,
  BlockPointer: BlockPointerType,
  Namespace: NamespaceType,
  TypeParameter: TypeParameterType,
  TemplateTypeParameter: TemplateTypeParameterType,
  TemplateTypeParameterSpecialization: TemplateTypeParameterSpecializationType,
  PackExpansion: PackExpansionType,
  Decltype: DecltypeType,
  UnresolvedName: UnresolvedNameType,
  UnresolvedBoundedArray: UnresolvedBoundedArrayType,
  UnresolvedUnderlying: UnresolvedUnderlyingType,
  UnresolvedPackIndex: UnresolvedPackIndexType,
  UnresolvedBuiltin: UnresolvedBuiltinType,
  BitInt: BitIntType,
  UnsignedBitInt: UnsignedBitIntType,
  UnresolvedBitInt: UnresolvedBitIntType,
  Vector: VectorType,
  UnresolvedVector: UnresolvedVectorType,
  Complex: ComplexType,
  Atomic: AtomicType,
  Sve: SveType,
};
const nameConstructors: Record<
  NameKind,
  new (handle: number, owner: ModelOwner, kind: NameKind) => Name
> = {
  Identifier: Identifier,
  OperatorId: OperatorId,
  DestructorId: DestructorId,
  LiteralOperatorId: LiteralOperatorId,
  ConversionFunctionId: ConversionFunctionId,
  TemplateId: TemplateId,
};
const childSlots: Partial<
  Record<ASTKind, ReadonlyArray<readonly [number, boolean, string]>>
> = {
  TranslationUnit: [[TranslationUnitASTSlotBase + 0, true, "declarationList"]],
  ModuleUnit: [
    [ModuleUnitASTSlotBase + 0, false, "globalModuleFragment"],
    [ModuleUnitASTSlotBase + 1, false, "moduleDeclaration"],
    [ModuleUnitASTSlotBase + 2, true, "declarationList"],
    [ModuleUnitASTSlotBase + 3, false, "privateModuleFragment"],
  ],
  SimpleDeclaration: [
    [SimpleDeclarationASTSlotBase + 0, true, "attributeList"],
    [SimpleDeclarationASTSlotBase + 1, true, "declSpecifierList"],
    [SimpleDeclarationASTSlotBase + 2, true, "initDeclaratorList"],
    [SimpleDeclarationASTSlotBase + 3, false, "requiresClause"],
  ],
  AsmDeclaration: [
    [AsmDeclarationASTSlotBase + 0, true, "attributeList"],
    [AsmDeclarationASTSlotBase + 1, true, "asmQualifierList"],
    [AsmDeclarationASTSlotBase + 6, true, "outputOperandList"],
    [AsmDeclarationASTSlotBase + 7, true, "inputOperandList"],
    [AsmDeclarationASTSlotBase + 8, true, "clobberList"],
    [AsmDeclarationASTSlotBase + 9, true, "gotoLabelList"],
  ],
  NamespaceAliasDefinition: [
    [NamespaceAliasDefinitionASTSlotBase + 3, false, "nestedNameSpecifier"],
    [NamespaceAliasDefinitionASTSlotBase + 4, false, "unqualifiedId"],
  ],
  UsingDeclaration: [
    [UsingDeclarationASTSlotBase + 0, true, "attributeList"],
    [UsingDeclarationASTSlotBase + 2, true, "usingDeclaratorList"],
  ],
  UsingEnumDeclaration: [
    [UsingEnumDeclarationASTSlotBase + 1, false, "enumTypeSpecifier"],
  ],
  UsingDirective: [
    [UsingDirectiveASTSlotBase + 0, true, "attributeList"],
    [UsingDirectiveASTSlotBase + 3, false, "nestedNameSpecifier"],
    [UsingDirectiveASTSlotBase + 4, false, "unqualifiedId"],
  ],
  StaticAssertDeclaration: [
    [StaticAssertDeclarationASTSlotBase + 2, false, "expression"],
  ],
  ConstevalBlockDeclaration: [
    [ConstevalBlockDeclarationASTSlotBase + 1, false, "statement"],
  ],
  AliasDeclaration: [
    [AliasDeclarationASTSlotBase + 2, true, "attributeList"],
    [AliasDeclarationASTSlotBase + 4, true, "gnuAttributeList"],
    [AliasDeclarationASTSlotBase + 5, false, "typeId"],
  ],
  OpaqueEnumDeclaration: [
    [OpaqueEnumDeclarationASTSlotBase + 2, true, "attributeList"],
    [OpaqueEnumDeclarationASTSlotBase + 3, false, "nestedNameSpecifier"],
    [OpaqueEnumDeclarationASTSlotBase + 4, false, "unqualifiedId"],
    [OpaqueEnumDeclarationASTSlotBase + 6, true, "typeSpecifierList"],
  ],
  FunctionDefinition: [
    [FunctionDefinitionASTSlotBase + 0, true, "attributeList"],
    [FunctionDefinitionASTSlotBase + 1, true, "declSpecifierList"],
    [FunctionDefinitionASTSlotBase + 2, false, "declarator"],
    [FunctionDefinitionASTSlotBase + 3, false, "requiresClause"],
    [FunctionDefinitionASTSlotBase + 4, false, "functionBody"],
  ],
  TemplateDeclaration: [
    [TemplateDeclarationASTSlotBase + 2, true, "templateParameterList"],
    [TemplateDeclarationASTSlotBase + 4, false, "requiresClause"],
    [TemplateDeclarationASTSlotBase + 5, false, "declaration"],
  ],
  ConceptDefinition: [[ConceptDefinitionASTSlotBase + 3, false, "expression"]],
  DeductionGuide: [
    [DeductionGuideASTSlotBase + 0, true, "attributeList"],
    [DeductionGuideASTSlotBase + 1, false, "explicitSpecifier"],
    [DeductionGuideASTSlotBase + 4, false, "parameterDeclarationClause"],
    [DeductionGuideASTSlotBase + 7, false, "templateId"],
  ],
  ExplicitInstantiation: [
    [ExplicitInstantiationASTSlotBase + 2, false, "declaration"],
  ],
  ExportDeclaration: [[ExportDeclarationASTSlotBase + 1, false, "declaration"]],
  ExportCompoundDeclaration: [
    [ExportCompoundDeclarationASTSlotBase + 2, true, "declarationList"],
  ],
  LinkageSpecification: [
    [LinkageSpecificationASTSlotBase + 3, true, "declarationList"],
  ],
  NamespaceDefinition: [
    [NamespaceDefinitionASTSlotBase + 2, true, "attributeList"],
    [NamespaceDefinitionASTSlotBase + 3, true, "nestedNamespaceSpecifierList"],
    [NamespaceDefinitionASTSlotBase + 5, true, "extraAttributeList"],
    [NamespaceDefinitionASTSlotBase + 7, true, "declarationList"],
  ],
  EmptyDeclaration: [],
  AttributeDeclaration: [
    [AttributeDeclarationASTSlotBase + 0, true, "attributeList"],
  ],
  ModuleImportDeclaration: [
    [ModuleImportDeclarationASTSlotBase + 1, false, "importName"],
    [ModuleImportDeclarationASTSlotBase + 2, true, "attributeList"],
  ],
  ParameterDeclaration: [
    [ParameterDeclarationASTSlotBase + 0, true, "attributeList"],
    [ParameterDeclarationASTSlotBase + 2, true, "typeSpecifierList"],
    [ParameterDeclarationASTSlotBase + 3, false, "declarator"],
    [ParameterDeclarationASTSlotBase + 5, false, "expression"],
  ],
  AccessDeclaration: [],
  ForRangeDeclaration: [],
  StructuredBindingDeclaration: [
    [StructuredBindingDeclarationASTSlotBase + 0, true, "attributeList"],
    [StructuredBindingDeclarationASTSlotBase + 1, true, "declSpecifierList"],
    [StructuredBindingDeclarationASTSlotBase + 4, true, "bindingList"],
    [StructuredBindingDeclarationASTSlotBase + 6, false, "initializer"],
  ],
  AsmOperand: [[AsmOperandASTSlotBase + 5, false, "expression"]],
  AsmQualifier: [],
  AsmClobber: [],
  AsmGotoLabel: [],
  Splicer: [[SplicerASTSlotBase + 3, false, "expression"]],
  GlobalModuleFragment: [
    [GlobalModuleFragmentASTSlotBase + 2, true, "declarationList"],
  ],
  PrivateModuleFragment: [
    [PrivateModuleFragmentASTSlotBase + 4, true, "declarationList"],
  ],
  ModuleDeclaration: [
    [ModuleDeclarationASTSlotBase + 2, false, "moduleName"],
    [ModuleDeclarationASTSlotBase + 3, false, "modulePartition"],
    [ModuleDeclarationASTSlotBase + 4, true, "attributeList"],
  ],
  ModuleName: [[ModuleNameASTSlotBase + 0, false, "moduleQualifier"]],
  ModuleQualifier: [[ModuleQualifierASTSlotBase + 0, false, "moduleQualifier"]],
  ModulePartition: [[ModulePartitionASTSlotBase + 1, false, "moduleName"]],
  ImportName: [
    [ImportNameASTSlotBase + 1, false, "modulePartition"],
    [ImportNameASTSlotBase + 2, false, "moduleName"],
  ],
  InitDeclarator: [
    [InitDeclaratorASTSlotBase + 0, false, "declarator"],
    [InitDeclaratorASTSlotBase + 1, false, "requiresClause"],
    [InitDeclaratorASTSlotBase + 2, false, "initializer"],
  ],
  Declarator: [
    [DeclaratorASTSlotBase + 0, true, "ptrOpList"],
    [DeclaratorASTSlotBase + 1, false, "coreDeclarator"],
    [DeclaratorASTSlotBase + 2, true, "declaratorChunkList"],
  ],
  UsingDeclarator: [
    [UsingDeclaratorASTSlotBase + 1, false, "nestedNameSpecifier"],
    [UsingDeclaratorASTSlotBase + 2, false, "unqualifiedId"],
    [UsingDeclaratorASTSlotBase + 4, true, "attributeList"],
  ],
  Enumerator: [
    [EnumeratorASTSlotBase + 1, true, "attributeList"],
    [EnumeratorASTSlotBase + 3, false, "expression"],
  ],
  TypeId: [
    [TypeIdASTSlotBase + 0, true, "typeSpecifierList"],
    [TypeIdASTSlotBase + 1, true, "attributeList"],
    [TypeIdASTSlotBase + 2, false, "declarator"],
  ],
  Handler: [
    [HandlerASTSlotBase + 2, false, "exceptionDeclaration"],
    [HandlerASTSlotBase + 4, false, "statement"],
  ],
  BaseSpecifier: [
    [BaseSpecifierASTSlotBase + 0, true, "attributeList"],
    [BaseSpecifierASTSlotBase + 3, false, "nestedNameSpecifier"],
    [BaseSpecifierASTSlotBase + 5, false, "unqualifiedId"],
  ],
  RequiresClause: [[RequiresClauseASTSlotBase + 1, false, "expression"]],
  ParameterDeclarationClause: [
    [
      ParameterDeclarationClauseASTSlotBase + 0,
      true,
      "parameterDeclarationList",
    ],
  ],
  TrailingReturnType: [[TrailingReturnTypeASTSlotBase + 1, false, "typeId"]],
  LambdaSpecifier: [],
  TypeConstraint: [
    [TypeConstraintASTSlotBase + 0, false, "nestedNameSpecifier"],
    [TypeConstraintASTSlotBase + 3, true, "templateArgumentList"],
  ],
  AttributeArgumentClause: [
    [AttributeArgumentClauseASTSlotBase + 1, true, "expressionList"],
  ],
  Attribute: [
    [AttributeASTSlotBase + 0, false, "attributeToken"],
    [AttributeASTSlotBase + 1, false, "attributeArgumentClause"],
  ],
  AttributeUsingPrefix: [],
  NewPlacement: [[NewPlacementASTSlotBase + 1, true, "expressionList"]],
  NestedNamespaceSpecifier: [],
  LabeledStatement: [[LabeledStatementASTSlotBase + 2, false, "statement"]],
  CaseStatement: [
    [CaseStatementASTSlotBase + 1, false, "expression"],
    [CaseStatementASTSlotBase + 3, false, "upperExpression"],
    [CaseStatementASTSlotBase + 6, false, "statement"],
  ],
  DefaultStatement: [[DefaultStatementASTSlotBase + 2, false, "statement"]],
  ExpressionStatement: [
    [ExpressionStatementASTSlotBase + 0, true, "attributeList"],
    [ExpressionStatementASTSlotBase + 1, false, "expression"],
  ],
  CompoundStatement: [
    [CompoundStatementASTSlotBase + 0, true, "attributeList"],
    [CompoundStatementASTSlotBase + 2, true, "statementList"],
  ],
  IfStatement: [
    [IfStatementASTSlotBase + 0, true, "attributeList"],
    [IfStatementASTSlotBase + 4, false, "initializer"],
    [IfStatementASTSlotBase + 5, false, "condition"],
    [IfStatementASTSlotBase + 7, false, "statement"],
    [IfStatementASTSlotBase + 9, false, "elseStatement"],
  ],
  ConstevalIfStatement: [
    [ConstevalIfStatementASTSlotBase + 0, true, "attributeList"],
    [ConstevalIfStatementASTSlotBase + 4, false, "statement"],
    [ConstevalIfStatementASTSlotBase + 6, false, "elseStatement"],
  ],
  SwitchStatement: [
    [SwitchStatementASTSlotBase + 0, true, "attributeList"],
    [SwitchStatementASTSlotBase + 3, false, "initializer"],
    [SwitchStatementASTSlotBase + 4, false, "condition"],
    [SwitchStatementASTSlotBase + 6, false, "statement"],
  ],
  WhileStatement: [
    [WhileStatementASTSlotBase + 0, true, "attributeList"],
    [WhileStatementASTSlotBase + 3, false, "condition"],
    [WhileStatementASTSlotBase + 5, false, "statement"],
  ],
  DoStatement: [
    [DoStatementASTSlotBase + 0, true, "attributeList"],
    [DoStatementASTSlotBase + 2, false, "statement"],
    [DoStatementASTSlotBase + 5, false, "expression"],
  ],
  ForRangeStatement: [
    [ForRangeStatementASTSlotBase + 0, true, "attributeList"],
    [ForRangeStatementASTSlotBase + 3, false, "initializer"],
    [ForRangeStatementASTSlotBase + 4, false, "rangeDeclaration"],
    [ForRangeStatementASTSlotBase + 6, false, "rangeInitializer"],
    [ForRangeStatementASTSlotBase + 8, false, "statement"],
  ],
  ForStatement: [
    [ForStatementASTSlotBase + 0, true, "attributeList"],
    [ForStatementASTSlotBase + 3, false, "initializer"],
    [ForStatementASTSlotBase + 4, false, "condition"],
    [ForStatementASTSlotBase + 6, false, "expression"],
    [ForStatementASTSlotBase + 8, false, "statement"],
  ],
  BreakStatement: [[BreakStatementASTSlotBase + 0, true, "attributeList"]],
  ContinueStatement: [
    [ContinueStatementASTSlotBase + 0, true, "attributeList"],
  ],
  ReturnStatement: [
    [ReturnStatementASTSlotBase + 0, true, "attributeList"],
    [ReturnStatementASTSlotBase + 2, false, "expression"],
  ],
  CoroutineReturnStatement: [
    [CoroutineReturnStatementASTSlotBase + 0, true, "attributeList"],
    [CoroutineReturnStatementASTSlotBase + 2, false, "expression"],
  ],
  GotoStatement: [
    [GotoStatementASTSlotBase + 0, true, "attributeList"],
    [GotoStatementASTSlotBase + 1, false, "expression"],
  ],
  DeclarationStatement: [
    [DeclarationStatementASTSlotBase + 0, false, "declaration"],
  ],
  TryBlockStatement: [
    [TryBlockStatementASTSlotBase + 0, true, "attributeList"],
    [TryBlockStatementASTSlotBase + 2, false, "statement"],
    [TryBlockStatementASTSlotBase + 3, true, "handlerList"],
  ],
  CharLiteralExpression: [
    [CharLiteralExpressionASTSlotBase + 2, false, "literalOperatorCall"],
  ],
  BoolLiteralExpression: [],
  IntLiteralExpression: [
    [IntLiteralExpressionASTSlotBase + 2, false, "literalOperatorCall"],
  ],
  FloatLiteralExpression: [
    [FloatLiteralExpressionASTSlotBase + 2, false, "literalOperatorCall"],
  ],
  NullptrLiteralExpression: [],
  StringLiteralExpression: [],
  UserDefinedStringLiteralExpression: [
    [
      UserDefinedStringLiteralExpressionASTSlotBase + 2,
      false,
      "literalOperatorCall",
    ],
  ],
  ObjectLiteralExpression: [
    [ObjectLiteralExpressionASTSlotBase + 1, false, "typeId"],
    [ObjectLiteralExpressionASTSlotBase + 3, false, "bracedInitList"],
  ],
  ThisExpression: [],
  PackIndexExpression: [
    [PackIndexExpressionASTSlotBase + 0, false, "packExpression"],
    [PackIndexExpressionASTSlotBase + 3, false, "indexExpression"],
  ],
  GenericSelectionExpression: [
    [GenericSelectionExpressionASTSlotBase + 2, false, "expression"],
    [GenericSelectionExpressionASTSlotBase + 4, true, "genericAssociationList"],
  ],
  NestedStatementExpression: [
    [NestedStatementExpressionASTSlotBase + 1, false, "statement"],
  ],
  DefaultInitializerExpression: [
    [DefaultInitializerExpressionASTSlotBase + 0, false, "expression"],
  ],
  NestedExpression: [[NestedExpressionASTSlotBase + 1, false, "expression"]],
  IdExpression: [
    [IdExpressionASTSlotBase + 0, false, "nestedNameSpecifier"],
    [IdExpressionASTSlotBase + 2, false, "unqualifiedId"],
  ],
  LambdaExpression: [
    [LambdaExpressionASTSlotBase + 2, true, "captureList"],
    [LambdaExpressionASTSlotBase + 5, true, "templateParameterList"],
    [LambdaExpressionASTSlotBase + 7, false, "templateRequiresClause"],
    [LambdaExpressionASTSlotBase + 8, true, "expressionAttributeList"],
    [LambdaExpressionASTSlotBase + 10, false, "parameterDeclarationClause"],
    [LambdaExpressionASTSlotBase + 12, true, "gnuAtributeList"],
    [LambdaExpressionASTSlotBase + 13, true, "lambdaSpecifierList"],
    [LambdaExpressionASTSlotBase + 14, false, "exceptionSpecifier"],
    [LambdaExpressionASTSlotBase + 15, true, "attributeList"],
    [LambdaExpressionASTSlotBase + 16, false, "trailingReturnType"],
    [LambdaExpressionASTSlotBase + 17, false, "requiresClause"],
    [LambdaExpressionASTSlotBase + 18, false, "statement"],
  ],
  BlockLiteralExpression: [
    [BlockLiteralExpressionASTSlotBase + 1, true, "typeSpecifierList"],
    [BlockLiteralExpressionASTSlotBase + 2, false, "declarator"],
    [BlockLiteralExpressionASTSlotBase + 3, true, "attributeList"],
    [BlockLiteralExpressionASTSlotBase + 4, false, "statement"],
  ],
  FoldExpression: [
    [FoldExpressionASTSlotBase + 1, false, "leftExpression"],
    [FoldExpressionASTSlotBase + 5, false, "rightExpression"],
  ],
  RightFoldExpression: [
    [RightFoldExpressionASTSlotBase + 1, false, "expression"],
  ],
  LeftFoldExpression: [
    [LeftFoldExpressionASTSlotBase + 3, false, "expression"],
  ],
  RequiresExpression: [
    [RequiresExpressionASTSlotBase + 2, false, "parameterDeclarationClause"],
    [RequiresExpressionASTSlotBase + 5, true, "requirementList"],
  ],
  VaArgExpression: [
    [VaArgExpressionASTSlotBase + 2, false, "expression"],
    [VaArgExpressionASTSlotBase + 4, false, "typeId"],
  ],
  SubscriptExpression: [
    [SubscriptExpressionASTSlotBase + 0, false, "baseExpression"],
    [SubscriptExpressionASTSlotBase + 2, true, "expressionList"],
  ],
  CallExpression: [
    [CallExpressionASTSlotBase + 0, false, "baseExpression"],
    [CallExpressionASTSlotBase + 2, true, "expressionList"],
  ],
  TypeConstruction: [
    [TypeConstructionASTSlotBase + 0, false, "typeSpecifier"],
    [TypeConstructionASTSlotBase + 2, true, "expressionList"],
  ],
  BracedTypeConstruction: [
    [BracedTypeConstructionASTSlotBase + 0, false, "typeSpecifier"],
    [BracedTypeConstructionASTSlotBase + 1, false, "bracedInitList"],
  ],
  SpliceMemberExpression: [
    [SpliceMemberExpressionASTSlotBase + 0, false, "baseExpression"],
    [SpliceMemberExpressionASTSlotBase + 3, false, "splicer"],
  ],
  MemberExpression: [
    [MemberExpressionASTSlotBase + 0, false, "baseExpression"],
    [MemberExpressionASTSlotBase + 2, false, "nestedNameSpecifier"],
    [MemberExpressionASTSlotBase + 4, false, "unqualifiedId"],
  ],
  PostIncrExpression: [
    [PostIncrExpressionASTSlotBase + 0, false, "baseExpression"],
  ],
  CppCastExpression: [
    [CppCastExpressionASTSlotBase + 2, false, "typeId"],
    [CppCastExpressionASTSlotBase + 5, false, "expression"],
  ],
  BuiltinBitCastExpression: [
    [BuiltinBitCastExpressionASTSlotBase + 2, false, "typeId"],
    [BuiltinBitCastExpressionASTSlotBase + 4, false, "expression"],
  ],
  BuiltinConvertVectorExpression: [
    [BuiltinConvertVectorExpressionASTSlotBase + 2, false, "expression"],
    [BuiltinConvertVectorExpressionASTSlotBase + 4, false, "typeId"],
  ],
  BuiltinOffsetofExpression: [
    [BuiltinOffsetofExpressionASTSlotBase + 2, false, "typeId"],
    [BuiltinOffsetofExpressionASTSlotBase + 5, true, "designatorList"],
  ],
  TypeidExpression: [[TypeidExpressionASTSlotBase + 2, false, "expression"]],
  TypeidOfTypeExpression: [
    [TypeidOfTypeExpressionASTSlotBase + 2, false, "typeId"],
  ],
  SpliceExpression: [[SpliceExpressionASTSlotBase + 0, false, "splicer"]],
  GlobalScopeReflectExpression: [],
  NamespaceReflectExpression: [],
  TypeIdReflectExpression: [
    [TypeIdReflectExpressionASTSlotBase + 1, false, "typeId"],
  ],
  ReflectExpression: [[ReflectExpressionASTSlotBase + 1, false, "expression"]],
  LabelAddressExpression: [],
  UnaryExpression: [[UnaryExpressionASTSlotBase + 1, false, "expression"]],
  AwaitExpression: [[AwaitExpressionASTSlotBase + 1, false, "expression"]],
  SizeofExpression: [[SizeofExpressionASTSlotBase + 1, false, "expression"]],
  SizeofTypeExpression: [
    [SizeofTypeExpressionASTSlotBase + 2, false, "typeId"],
  ],
  SizeofPackExpression: [],
  AlignofTypeExpression: [
    [AlignofTypeExpressionASTSlotBase + 2, false, "typeId"],
  ],
  AlignofExpression: [[AlignofExpressionASTSlotBase + 1, false, "expression"]],
  NoexceptExpression: [
    [NoexceptExpressionASTSlotBase + 2, false, "expression"],
  ],
  NewExpression: [
    [NewExpressionASTSlotBase + 2, false, "newPlacement"],
    [NewExpressionASTSlotBase + 4, true, "typeSpecifierList"],
    [NewExpressionASTSlotBase + 5, false, "declarator"],
    [NewExpressionASTSlotBase + 7, false, "newInitalizer"],
  ],
  DeleteExpression: [[DeleteExpressionASTSlotBase + 4, false, "expression"]],
  CastExpression: [
    [CastExpressionASTSlotBase + 1, false, "typeId"],
    [CastExpressionASTSlotBase + 3, false, "expression"],
  ],
  ImplicitCastExpression: [
    [ImplicitCastExpressionASTSlotBase + 0, false, "expression"],
  ],
  ConstExpression: [[ConstExpressionASTSlotBase + 0, false, "expression"]],
  BinaryExpression: [
    [BinaryExpressionASTSlotBase + 0, false, "leftExpression"],
    [BinaryExpressionASTSlotBase + 2, false, "rightExpression"],
  ],
  ConditionalExpression: [
    [ConditionalExpressionASTSlotBase + 0, false, "condition"],
    [ConditionalExpressionASTSlotBase + 2, false, "iftrueExpression"],
    [ConditionalExpressionASTSlotBase + 4, false, "iffalseExpression"],
  ],
  YieldExpression: [[YieldExpressionASTSlotBase + 1, false, "expression"]],
  ThrowExpression: [[ThrowExpressionASTSlotBase + 1, false, "expression"]],
  AssignmentExpression: [
    [AssignmentExpressionASTSlotBase + 0, false, "leftExpression"],
    [AssignmentExpressionASTSlotBase + 2, false, "rightExpression"],
  ],
  TargetExpression: [],
  RightExpression: [],
  CompoundAssignmentExpression: [
    [CompoundAssignmentExpressionASTSlotBase + 0, false, "targetExpression"],
    [CompoundAssignmentExpressionASTSlotBase + 2, false, "leftExpression"],
    [CompoundAssignmentExpressionASTSlotBase + 3, false, "rightExpression"],
    [CompoundAssignmentExpressionASTSlotBase + 4, false, "adjustExpression"],
  ],
  PackExpansionExpression: [
    [PackExpansionExpressionASTSlotBase + 0, false, "expression"],
  ],
  DesignatedInitializerClause: [
    [DesignatedInitializerClauseASTSlotBase + 0, true, "designatorList"],
    [DesignatedInitializerClauseASTSlotBase + 1, false, "initializer"],
  ],
  TypeTraitExpression: [
    [TypeTraitExpressionASTSlotBase + 2, true, "typeIdList"],
  ],
  ConditionExpression: [
    [ConditionExpressionASTSlotBase + 0, true, "attributeList"],
    [ConditionExpressionASTSlotBase + 1, true, "declSpecifierList"],
    [ConditionExpressionASTSlotBase + 2, false, "declarator"],
    [ConditionExpressionASTSlotBase + 3, false, "initializer"],
  ],
  EqualInitializer: [[EqualInitializerASTSlotBase + 1, false, "expression"]],
  BracedInitList: [[BracedInitListASTSlotBase + 1, true, "expressionList"]],
  ParenInitializer: [[ParenInitializerASTSlotBase + 1, true, "expressionList"]],
  ThreeWayComparisonExpression: [
    [ThreeWayComparisonExpressionASTSlotBase + 0, false, "comparison"],
  ],
  DefaultGenericAssociation: [
    [DefaultGenericAssociationASTSlotBase + 2, false, "expression"],
  ],
  TypeGenericAssociation: [
    [TypeGenericAssociationASTSlotBase + 0, false, "typeId"],
    [TypeGenericAssociationASTSlotBase + 2, false, "expression"],
  ],
  DotDesignator: [],
  SubscriptDesignator: [
    [SubscriptDesignatorASTSlotBase + 1, false, "expression"],
    [SubscriptDesignatorASTSlotBase + 3, false, "upperExpression"],
  ],
  TemplateTypeParameter: [
    [TemplateTypeParameterASTSlotBase + 2, true, "templateParameterList"],
    [TemplateTypeParameterASTSlotBase + 4, false, "requiresClause"],
    [TemplateTypeParameterASTSlotBase + 9, false, "idExpression"],
  ],
  NonTypeTemplateParameter: [
    [NonTypeTemplateParameterASTSlotBase + 0, false, "declaration"],
  ],
  TypenameTypeParameter: [
    [TypenameTypeParameterASTSlotBase + 4, false, "typeId"],
  ],
  ConstraintTypeParameter: [
    [ConstraintTypeParameterASTSlotBase + 0, false, "typeConstraint"],
    [ConstraintTypeParameterASTSlotBase + 4, false, "typeId"],
  ],
  TypedefSpecifier: [],
  FriendSpecifier: [],
  ConstevalSpecifier: [],
  ConstinitSpecifier: [],
  ConstexprSpecifier: [],
  InlineSpecifier: [],
  NoreturnSpecifier: [],
  StaticSpecifier: [],
  ExternSpecifier: [],
  RegisterSpecifier: [],
  ThreadLocalSpecifier: [],
  ThreadSpecifier: [],
  MutableSpecifier: [],
  VirtualSpecifier: [],
  ExplicitSpecifier: [[ExplicitSpecifierASTSlotBase + 2, false, "expression"]],
  AutoTypeSpecifier: [],
  VoidTypeSpecifier: [],
  SizeTypeSpecifier: [],
  SignTypeSpecifier: [],
  BuiltinTypeSpecifier: [],
  UnaryBuiltinTypeSpecifier: [
    [UnaryBuiltinTypeSpecifierASTSlotBase + 2, false, "typeId"],
  ],
  BinaryBuiltinTypeSpecifier: [
    [BinaryBuiltinTypeSpecifierASTSlotBase + 2, false, "leftTypeId"],
    [BinaryBuiltinTypeSpecifierASTSlotBase + 4, false, "rightTypeId"],
  ],
  IntegralTypeSpecifier: [],
  FloatingPointTypeSpecifier: [],
  ComplexTypeSpecifier: [],
  NamedTypeSpecifier: [
    [NamedTypeSpecifierASTSlotBase + 0, false, "nestedNameSpecifier"],
    [NamedTypeSpecifierASTSlotBase + 2, false, "unqualifiedId"],
  ],
  AtomicTypeSpecifier: [[AtomicTypeSpecifierASTSlotBase + 2, false, "typeId"]],
  BitIntTypeSpecifier: [
    [BitIntTypeSpecifierASTSlotBase + 2, false, "sizeExpression"],
  ],
  UnderlyingTypeSpecifier: [
    [UnderlyingTypeSpecifierASTSlotBase + 2, false, "typeId"],
  ],
  PackIndexTypeSpecifier: [
    [PackIndexTypeSpecifierASTSlotBase + 0, false, "packSpecifier"],
    [PackIndexTypeSpecifierASTSlotBase + 3, false, "indexExpression"],
  ],
  ElaboratedTypeSpecifier: [
    [ElaboratedTypeSpecifierASTSlotBase + 1, true, "attributeList"],
    [ElaboratedTypeSpecifierASTSlotBase + 2, false, "nestedNameSpecifier"],
    [ElaboratedTypeSpecifierASTSlotBase + 4, false, "unqualifiedId"],
  ],
  DecltypeAutoSpecifier: [],
  DecltypeSpecifier: [[DecltypeSpecifierASTSlotBase + 2, false, "expression"]],
  PlaceholderTypeSpecifier: [
    [PlaceholderTypeSpecifierASTSlotBase + 0, false, "typeConstraint"],
    [PlaceholderTypeSpecifierASTSlotBase + 1, false, "specifier"],
  ],
  ConstQualifier: [],
  VolatileQualifier: [],
  AtomicQualifier: [],
  RestrictQualifier: [],
  NullabilityQualifier: [],
  OpaqueEnumSpecifier: [
    [OpaqueEnumSpecifierASTSlotBase + 0, false, "declaration"],
  ],
  EnumSpecifier: [
    [EnumSpecifierASTSlotBase + 2, true, "attributeList"],
    [EnumSpecifierASTSlotBase + 3, false, "nestedNameSpecifier"],
    [EnumSpecifierASTSlotBase + 4, false, "unqualifiedId"],
    [EnumSpecifierASTSlotBase + 6, true, "typeSpecifierList"],
    [EnumSpecifierASTSlotBase + 8, true, "enumeratorList"],
  ],
  ClassSpecifier: [
    [ClassSpecifierASTSlotBase + 1, true, "attributeList"],
    [ClassSpecifierASTSlotBase + 2, false, "nestedNameSpecifier"],
    [ClassSpecifierASTSlotBase + 3, false, "unqualifiedId"],
    [ClassSpecifierASTSlotBase + 6, true, "baseSpecifierList"],
    [ClassSpecifierASTSlotBase + 8, true, "declarationList"],
    [ClassSpecifierASTSlotBase + 10, true, "trailingAttributeList"],
  ],
  TypenameSpecifier: [
    [TypenameSpecifierASTSlotBase + 1, false, "nestedNameSpecifier"],
    [TypenameSpecifierASTSlotBase + 3, false, "unqualifiedId"],
  ],
  SplicerTypeSpecifier: [
    [SplicerTypeSpecifierASTSlotBase + 1, false, "splicer"],
  ],
  PointerOperator: [
    [PointerOperatorASTSlotBase + 1, true, "attributeList"],
    [PointerOperatorASTSlotBase + 2, true, "cvQualifierList"],
  ],
  ReferenceOperator: [
    [ReferenceOperatorASTSlotBase + 1, true, "attributeList"],
  ],
  PtrToMemberOperator: [
    [PtrToMemberOperatorASTSlotBase + 0, false, "nestedNameSpecifier"],
    [PtrToMemberOperatorASTSlotBase + 2, true, "attributeList"],
    [PtrToMemberOperatorASTSlotBase + 3, true, "cvQualifierList"],
  ],
  BlockPointerOperator: [
    [BlockPointerOperatorASTSlotBase + 1, true, "attributeList"],
    [BlockPointerOperatorASTSlotBase + 2, true, "cvQualifierList"],
  ],
  BitfieldDeclarator: [
    [BitfieldDeclaratorASTSlotBase + 0, false, "unqualifiedId"],
    [BitfieldDeclaratorASTSlotBase + 1, true, "attributeList"],
    [BitfieldDeclaratorASTSlotBase + 3, false, "sizeExpression"],
    [BitfieldDeclaratorASTSlotBase + 4, true, "trailingAttributeList"],
  ],
  ParameterPack: [[ParameterPackASTSlotBase + 1, false, "coreDeclarator"]],
  IdDeclarator: [
    [IdDeclaratorASTSlotBase + 0, false, "nestedNameSpecifier"],
    [IdDeclaratorASTSlotBase + 2, false, "unqualifiedId"],
    [IdDeclaratorASTSlotBase + 3, true, "attributeList"],
  ],
  NestedDeclarator: [[NestedDeclaratorASTSlotBase + 1, false, "declarator"]],
  FunctionDeclaratorChunk: [
    [
      FunctionDeclaratorChunkASTSlotBase + 1,
      false,
      "parameterDeclarationClause",
    ],
    [FunctionDeclaratorChunkASTSlotBase + 3, true, "cvQualifierList"],
    [FunctionDeclaratorChunkASTSlotBase + 5, false, "exceptionSpecifier"],
    [FunctionDeclaratorChunkASTSlotBase + 6, true, "attributeList"],
    [FunctionDeclaratorChunkASTSlotBase + 7, false, "trailingReturnType"],
  ],
  ArrayDeclaratorChunk: [
    [ArrayDeclaratorChunkASTSlotBase + 1, true, "typeQualifierList"],
    [ArrayDeclaratorChunkASTSlotBase + 2, false, "expression"],
    [ArrayDeclaratorChunkASTSlotBase + 5, true, "attributeList"],
  ],
  NameId: [],
  DestructorId: [[DestructorIdASTSlotBase + 1, false, "id"]],
  DecltypeId: [[DecltypeIdASTSlotBase + 0, false, "decltypeSpecifier"]],
  PackIndexId: [[PackIndexIdASTSlotBase + 0, false, "typeSpecifier"]],
  OperatorFunctionId: [],
  LiteralOperatorId: [],
  ConversionFunctionId: [
    [ConversionFunctionIdASTSlotBase + 1, false, "typeId"],
  ],
  SimpleTemplateId: [
    [SimpleTemplateIdASTSlotBase + 2, true, "templateArgumentList"],
  ],
  LiteralOperatorTemplateId: [
    [LiteralOperatorTemplateIdASTSlotBase + 0, false, "literalOperatorId"],
    [LiteralOperatorTemplateIdASTSlotBase + 2, true, "templateArgumentList"],
  ],
  OperatorFunctionTemplateId: [
    [OperatorFunctionTemplateIdASTSlotBase + 0, false, "operatorFunctionId"],
    [OperatorFunctionTemplateIdASTSlotBase + 2, true, "templateArgumentList"],
  ],
  GlobalNestedNameSpecifier: [],
  SimpleNestedNameSpecifier: [
    [SimpleNestedNameSpecifierASTSlotBase + 0, false, "nestedNameSpecifier"],
  ],
  DecltypeNestedNameSpecifier: [
    [DecltypeNestedNameSpecifierASTSlotBase + 0, false, "decltypeSpecifier"],
  ],
  PackIndexNestedNameSpecifier: [
    [PackIndexNestedNameSpecifierASTSlotBase + 0, false, "typeSpecifier"],
  ],
  TemplateNestedNameSpecifier: [
    [TemplateNestedNameSpecifierASTSlotBase + 0, false, "nestedNameSpecifier"],
    [TemplateNestedNameSpecifierASTSlotBase + 2, false, "templateId"],
  ],
  DefaultFunctionBody: [],
  CompoundStatementFunctionBody: [
    [CompoundStatementFunctionBodyASTSlotBase + 1, true, "memInitializerList"],
    [CompoundStatementFunctionBodyASTSlotBase + 2, false, "statement"],
  ],
  TryStatementFunctionBody: [
    [TryStatementFunctionBodyASTSlotBase + 2, true, "memInitializerList"],
    [TryStatementFunctionBodyASTSlotBase + 3, false, "statement"],
    [TryStatementFunctionBodyASTSlotBase + 4, true, "handlerList"],
  ],
  DeleteFunctionBody: [],
  TypeTemplateArgument: [
    [TypeTemplateArgumentASTSlotBase + 0, false, "typeId"],
  ],
  ExpressionTemplateArgument: [
    [ExpressionTemplateArgumentASTSlotBase + 0, false, "expression"],
  ],
  ThrowExceptionSpecifier: [],
  NoexceptSpecifier: [[NoexceptSpecifierASTSlotBase + 2, false, "expression"]],
  SimpleRequirement: [[SimpleRequirementASTSlotBase + 0, false, "expression"]],
  CompoundRequirement: [
    [CompoundRequirementASTSlotBase + 1, false, "expression"],
    [CompoundRequirementASTSlotBase + 5, false, "typeConstraint"],
  ],
  TypeRequirement: [[TypeRequirementASTSlotBase + 1, false, "typeId"]],
  NestedRequirement: [[NestedRequirementASTSlotBase + 1, false, "expression"]],
  NewParenInitializer: [
    [NewParenInitializerASTSlotBase + 1, true, "expressionList"],
  ],
  NewBracedInitializer: [
    [NewBracedInitializerASTSlotBase + 0, false, "bracedInitList"],
  ],
  ParenMemInitializer: [
    [ParenMemInitializerASTSlotBase + 0, false, "nestedNameSpecifier"],
    [ParenMemInitializerASTSlotBase + 1, false, "unqualifiedId"],
    [ParenMemInitializerASTSlotBase + 3, true, "expressionList"],
  ],
  BracedMemInitializer: [
    [BracedMemInitializerASTSlotBase + 0, false, "nestedNameSpecifier"],
    [BracedMemInitializerASTSlotBase + 1, false, "unqualifiedId"],
    [BracedMemInitializerASTSlotBase + 2, false, "bracedInitList"],
  ],
  ThisLambdaCapture: [[ThisLambdaCaptureASTSlotBase + 1, false, "initializer"]],
  DerefThisLambdaCapture: [
    [DerefThisLambdaCaptureASTSlotBase + 2, false, "initializer"],
  ],
  SimpleLambdaCapture: [
    [SimpleLambdaCaptureASTSlotBase + 3, false, "initializer"],
  ],
  RefLambdaCapture: [[RefLambdaCaptureASTSlotBase + 4, false, "initializer"]],
  RefInitLambdaCapture: [
    [RefInitLambdaCaptureASTSlotBase + 3, false, "initializer"],
  ],
  InitLambdaCapture: [[InitLambdaCaptureASTSlotBase + 2, false, "initializer"]],
  EllipsisExceptionDeclaration: [],
  TypeExceptionDeclaration: [
    [TypeExceptionDeclarationASTSlotBase + 0, true, "attributeList"],
    [TypeExceptionDeclarationASTSlotBase + 1, true, "typeSpecifierList"],
    [TypeExceptionDeclarationASTSlotBase + 2, false, "declarator"],
  ],
  CxxAttribute: [
    [CxxAttributeASTSlotBase + 2, false, "attributeUsingPrefix"],
    [CxxAttributeASTSlotBase + 3, true, "attributeList"],
  ],
  GccAttribute: [[GccAttributeASTSlotBase + 3, true, "attributeList"]],
  AlignasAttribute: [[AlignasAttributeASTSlotBase + 2, false, "expression"]],
  AlignasTypeAttribute: [
    [AlignasTypeAttributeASTSlotBase + 2, false, "typeId"],
  ],
  AsmAttribute: [],
  ScopedAttributeToken: [],
  SimpleAttributeToken: [],
};

/** @category Traversal */
export interface ASTChild {
  readonly node: AST;
  readonly key: string | number;
  readonly listKey: string | undefined;
}

/** @category Traversal */
export function* children(node: AST): Generator<ASTChild> {
  for (const [slot, isList, key] of childSlots[node.kind] ?? []) {
    const value = cxx.readAST(node.handle, slot);
    if (!isList) {
      const child = astOf(value, node.modelOwner);
      if (child) yield { node: child, key, listKey: undefined };
      continue;
    }
    let index = 0;
    for (const child of listOf(node.modelOwner, value, (item: any) =>
      astOf(item, node.modelOwner),
    )) {
      if (child) yield { node: child, key: index, listKey: key };
      ++index;
    }
  }
}

/** @category Core */
export function unitOf(owner: ModelOwner): UnitAST {
  return astOf(cxx.getUnitAST(owner.getUnitHandle()), owner);
}
