# Copyright (c) 2026 Roberto Raggi <roberto.raggi@gmail.com>
#
# Permission is hereby granted, free of charge, to any person obtaining a copy of
# this software and associated documentation files (the "Software"), to deal in
# the Software without restriction, including without limitation the rights to
# use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of
# the Software, and to permit persons to whom the Software is furnished to do so,
# subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
# FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
# COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
# IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
# CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

file(GLOB CXX_INCLUDE_HEADER_FILES cxx/*.h)
file(GLOB CXX_VIEWS_INCLUDE_HEADER_FILES cxx/views/*.h)

add_library(cxx-parser
    cxx/access_control.cc
    cxx/archive.cc
    cxx/ast_interpreter_declarations.cc
    cxx/ast_interpreter_declarators.cc
    cxx/ast_interpreter_expressions.cc
    cxx/ast_interpreter_names.cc
    cxx/ast_interpreter_specifiers.cc
    cxx/ast_interpreter_statements.cc
    cxx/ast_interpreter_units.cc
    cxx/ast_interpreter.cc
    cxx/ast_interpreter_builtins.cc
    cxx/ast_pretty_printer.cc
    cxx/ast_printer.cc
    cxx/ast_rewriter_declarations.cc
    cxx/ast_rewriter_declarators.cc
    cxx/ast_rewriter_expressions.cc
    cxx/ast_rewriter_instantiate.cc
    cxx/ast_rewriter_names.cc
    cxx/ast_rewriter_packs.cc
    cxx/ast_rewriter_partial_specialization.cc
    cxx/ast_rewriter_pending_body.cc
    cxx/ast_rewriter_requires.cc
    cxx/ast_rewriter_specifiers.cc
    cxx/ast_rewriter_statements.cc
    cxx/ast_rewriter_subsumption.cc
    cxx/ast_rewriter_units.cc
    cxx/ast_rewriter.cc
    cxx/ast_visitor.cc
    cxx/attributes.cc
    cxx/ast.cc
    cxx/ast_attributes.cc
    cxx/base_classes.cc
    cxx/binder.cc
    cxx/binder_complete_class.cc
    cxx/binder_resolve_id.cc
    cxx/binder_declare_function.cc
    cxx/binder_device.cc
    cxx/binder_range_for.cc
    cxx/binder_structured_bindings.cc
    cxx/binder_vtable_layout.cc
    cxx/bind_class.cc
    cxx/builtin_arithmetic_overflow.cc
    cxx/builtin_bit_operations.cc
    cxx/builtin_signature.cc
    cxx/class_template_deduction.cc
    cxx/class_value_abi.cc
    cxx/cli.cc
    cxx/const_value.cc
    cxx/control.cc
    cxx/cxx.cc
    cxx/decl_specs.cc
    cxx/decl.cc
    cxx/dependent_types.cc
    cxx/diagnostic.cc
    cxx/diagnostics_client.cc
    cxx/expression_side_effects.cc
    cxx/external_name_encoder.cc
    cxx/function_body_warnings.cc
    cxx/gcc_linux_toolchain.cc
    cxx/lexer.cc
    cxx/literals.cc
    cxx/macos_toolchain.cc
    cxx/memory_layout.cc
    cxx/spirv_environment.cc
    cxx/spirv_toolchain.cc
    cxx/reflection.cc
    cxx/name_lookup.cc
    cxx/name_printer.cc
    cxx/function_template_ordering.cc
    cxx/overload_resolution.cc
    cxx/builtin_operator_candidates.cc
    cxx/names.cc
    cxx/parser.cc
    cxx/path.cc
    cxx/preprocessor.cc
    cxx/scope.cc
    cxx/source_location.cc
    cxx/source_resolver.cc
    cxx/pch.cc
    cxx/freeze_audit.cc
    cxx/implicit_conversion_sequence.cc
    cxx/initialization.cc
    cxx/standard_conversion.cc
    cxx/vector_components.cc
    cxx/substitution.cc
    cxx/symbol_chain_view.cc
    cxx/semantic_archive.cc
    cxx/semantic_codec.cc
    cxx/symbol_printer.cc
    cxx/symbols.cc
    cxx/template_argument_deduction.cc
    cxx/type_deduction.cc
    cxx/template_equivalence.cc
    cxx/token.cc
    cxx/toolchain.cc
    cxx/toolchain_config.cc
    cxx/time_trace.cc
    cxx/translation_unit.cc
    cxx/type_checker.cc
    cxx/type_checker_initializer.cc
    cxx/type_printer.cc
    cxx/type_traits.cc
    cxx/type_traits_entities.cc
    cxx/types.cc
    cxx/triple.cc
    cxx/util.cc
    cxx/wasm32_wasi_toolchain.cc
    cxx/windows_toolchain.cc

    # headers
    ${CXX_INCLUDE_HEADER_FILES}
    ${CXX_VIEWS_INCLUDE_HEADER_FILES}
)

target_compile_definitions(cxx-parser PUBLIC
    CXX_VERSION="${CMAKE_PROJECT_VERSION}"
)

target_include_directories(cxx-parser
    PRIVATE ${CMAKE_CURRENT_BINARY_DIR}
    PUBLIC  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
            $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)

target_compile_features(cxx-parser PUBLIC cxx_std_23)

if (CMAKE_SYSTEM_NAME STREQUAL "WASI")
    target_link_libraries(cxx-parser PUBLIC c-printscan-long-double)
endif()

# disable exception when targeting emscripten
if (EMSCRIPTEN)
    target_compile_options(cxx-parser PUBLIC -fno-exceptions)
endif()

install(
    FILES ${CXX_INCLUDE_HEADER_FILES}
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/cxx
)

install(
    FILES ${CXX_VIEWS_INCLUDE_HEADER_FILES}
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/cxx/views
)

install(
    TARGETS cxx-parser
    EXPORT cxxTargets
)
