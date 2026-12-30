// Generated file by: gen_ast_kind_h.ts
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

namespace cxx {

enum class ASTKind {

  // UnitAST
  TranslationUnit,
  ModuleUnit,

  // DeclarationAST
  SimpleDeclaration,
  AsmDeclaration,
  NamespaceAliasDefinition,
  UsingDeclaration,
  UsingEnumDeclaration,
  UsingDirective,
  StaticAssertDeclaration,
  ConstevalBlockDeclaration,
  AliasDeclaration,
  OpaqueEnumDeclaration,
  FunctionDefinition,
  TemplateDeclaration,
  ConceptDefinition,
  DeductionGuide,
  ExplicitInstantiation,
  ExportDeclaration,
  ExportCompoundDeclaration,
  LinkageSpecification,
  NamespaceDefinition,
  EmptyDeclaration,
  AttributeDeclaration,
  ModuleImportDeclaration,
  ParameterDeclaration,
  AccessDeclaration,
  ForRangeDeclaration,
  StructuredBindingDeclaration,

  // AST
  AsmOperand,
  AsmQualifier,
  AsmClobber,
  AsmGotoLabel,
  Splicer,
  GlobalModuleFragment,
  PrivateModuleFragment,
  ModuleDeclaration,
  ModuleName,
  ModuleQualifier,
  ModulePartition,
  ImportName,
  InitDeclarator,
  Declarator,
  UsingDeclarator,
  Enumerator,
  TypeId,
  Handler,
  BaseSpecifier,
  RequiresClause,
  ParameterDeclarationClause,
  TrailingReturnType,
  LambdaSpecifier,
  TypeConstraint,
  AttributeArgumentClause,
  Attribute,
  AttributeUsingPrefix,
  NewPlacement,
  NestedNamespaceSpecifier,

  // StatementAST
  LabeledStatement,
  CaseStatement,
  DefaultStatement,
  ExpressionStatement,
  CompoundStatement,
  IfStatement,
  ConstevalIfStatement,
  SwitchStatement,
  WhileStatement,
  DoStatement,
  ForRangeStatement,
  ForStatement,
  BreakStatement,
  ContinueStatement,
  ReturnStatement,
  CoroutineReturnStatement,
  GotoStatement,
  DeclarationStatement,
  TryBlockStatement,

  // ExpressionAST
  CharLiteralExpression,
  BoolLiteralExpression,
  IntLiteralExpression,
  FloatLiteralExpression,
  NullptrLiteralExpression,
  StringLiteralExpression,
  UserDefinedStringLiteralExpression,
  ObjectLiteralExpression,
  ThisExpression,
  PackIndexExpression,
  GenericSelectionExpression,
  NestedStatementExpression,
  DefaultInitializerExpression,
  NestedExpression,
  IdExpression,
  LambdaExpression,
  BlockLiteralExpression,
  FoldExpression,
  RightFoldExpression,
  LeftFoldExpression,
  RequiresExpression,
  VaArgExpression,
  SubscriptExpression,
  CallExpression,
  TypeConstruction,
  BracedTypeConstruction,
  SpliceMemberExpression,
  MemberExpression,
  PostIncrExpression,
  CppCastExpression,
  BuiltinBitCastExpression,
  BuiltinConvertVectorExpression,
  BuiltinOffsetofExpression,
  TypeidExpression,
  TypeidOfTypeExpression,
  SpliceExpression,
  GlobalScopeReflectExpression,
  NamespaceReflectExpression,
  TypeIdReflectExpression,
  ReflectExpression,
  LabelAddressExpression,
  UnaryExpression,
  AwaitExpression,
  SizeofExpression,
  SizeofTypeExpression,
  SizeofPackExpression,
  AlignofTypeExpression,
  AlignofExpression,
  NoexceptExpression,
  NewExpression,
  DeleteExpression,
  CastExpression,
  ImplicitCastExpression,
  ConstExpression,
  BinaryExpression,
  ConditionalExpression,
  YieldExpression,
  ThrowExpression,
  AssignmentExpression,
  TargetExpression,
  RightExpression,
  CompoundAssignmentExpression,
  PackExpansionExpression,
  DesignatedInitializerClause,
  TypeTraitExpression,
  ConditionExpression,
  EqualInitializer,
  BracedInitList,
  ParenInitializer,
  ThreeWayComparisonExpression,

  // GenericAssociationAST
  DefaultGenericAssociation,
  TypeGenericAssociation,

  // DesignatorAST
  DotDesignator,
  SubscriptDesignator,

  // TemplateParameterAST
  TemplateTypeParameter,
  NonTypeTemplateParameter,
  TypenameTypeParameter,
  ConstraintTypeParameter,

  // SpecifierAST
  TypedefSpecifier,
  FriendSpecifier,
  ConstevalSpecifier,
  ConstinitSpecifier,
  ConstexprSpecifier,
  InlineSpecifier,
  NoreturnSpecifier,
  StaticSpecifier,
  ExternSpecifier,
  RegisterSpecifier,
  ThreadLocalSpecifier,
  ThreadSpecifier,
  MutableSpecifier,
  VirtualSpecifier,
  ExplicitSpecifier,
  AutoTypeSpecifier,
  VoidTypeSpecifier,
  SizeTypeSpecifier,
  SignTypeSpecifier,
  BuiltinTypeSpecifier,
  UnaryBuiltinTypeSpecifier,
  BinaryBuiltinTypeSpecifier,
  IntegralTypeSpecifier,
  FloatingPointTypeSpecifier,
  ComplexTypeSpecifier,
  NamedTypeSpecifier,
  AtomicTypeSpecifier,
  BitIntTypeSpecifier,
  UnderlyingTypeSpecifier,
  PackIndexTypeSpecifier,
  ElaboratedTypeSpecifier,
  DecltypeAutoSpecifier,
  DecltypeSpecifier,
  PlaceholderTypeSpecifier,
  ConstQualifier,
  VolatileQualifier,
  AtomicQualifier,
  RestrictQualifier,
  NullabilityQualifier,
  OpaqueEnumSpecifier,
  EnumSpecifier,
  ClassSpecifier,
  TypenameSpecifier,
  SplicerTypeSpecifier,

  // PtrOperatorAST
  PointerOperator,
  ReferenceOperator,
  PtrToMemberOperator,
  BlockPointerOperator,

  // CoreDeclaratorAST
  BitfieldDeclarator,
  ParameterPack,
  IdDeclarator,
  NestedDeclarator,

  // DeclaratorChunkAST
  FunctionDeclaratorChunk,
  ArrayDeclaratorChunk,

  // UnqualifiedIdAST
  NameId,
  DestructorId,
  DecltypeId,
  PackIndexId,
  OperatorFunctionId,
  LiteralOperatorId,
  ConversionFunctionId,
  SimpleTemplateId,
  LiteralOperatorTemplateId,
  OperatorFunctionTemplateId,

  // NestedNameSpecifierAST
  GlobalNestedNameSpecifier,
  SimpleNestedNameSpecifier,
  DecltypeNestedNameSpecifier,
  PackIndexNestedNameSpecifier,
  TemplateNestedNameSpecifier,

  // FunctionBodyAST
  DefaultFunctionBody,
  CompoundStatementFunctionBody,
  TryStatementFunctionBody,
  DeleteFunctionBody,

  // TemplateArgumentAST
  TypeTemplateArgument,
  ExpressionTemplateArgument,

  // ExceptionSpecifierAST
  ThrowExceptionSpecifier,
  NoexceptSpecifier,

  // RequirementAST
  SimpleRequirement,
  CompoundRequirement,
  TypeRequirement,
  NestedRequirement,

  // NewInitializerAST
  NewParenInitializer,
  NewBracedInitializer,

  // MemInitializerAST
  ParenMemInitializer,
  BracedMemInitializer,

  // LambdaCaptureAST
  ThisLambdaCapture,
  DerefThisLambdaCapture,
  SimpleLambdaCapture,
  RefLambdaCapture,
  RefInitLambdaCapture,
  InitLambdaCapture,

  // ExceptionDeclarationAST
  EllipsisExceptionDeclaration,
  TypeExceptionDeclaration,

  // AttributeSpecifierAST
  CxxAttribute,
  GccAttribute,
  AlignasAttribute,
  AlignasTypeAttribute,
  AsmAttribute,

  // AttributeTokenAST
  ScopedAttributeToken,
  SimpleAttributeToken,
};

}  // namespace cxx
