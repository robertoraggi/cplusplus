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

#include <cxx/position_independence.h>

#include <initializer_list>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <variant>
#include <vector>

namespace cxx {
struct CLIOption : std::tuple<std::string, std::string> {
  using tuple::tuple;
};

struct CLIPositional : std::tuple<std::string> {
  using tuple::tuple;
};

struct CLIFlag : std::tuple<std::string> {
  using tuple::tuple;
};

struct CLIForwarded : std::tuple<std::string> {
  using tuple::tuple;
};

using CLIMatch = std::variant<CLIFlag, CLIOption, CLIPositional, CLIForwarded>;

auto to_string(const CLIMatch& match) -> std::string;

class CLI {
  std::vector<CLIMatch> result_;

  template <typename Predicate>
  [[nodiscard]] auto lastFlag(Predicate&& matches) const
      -> std::optional<std::string_view> {
    std::optional<std::string_view> result;
    for (const auto& match : result_) {
      auto flag = std::get_if<CLIFlag>(&match);
      if (flag && matches(std::get<0>(*flag))) result = std::get<0>(*flag);
    }
    return result;
  }

 public:
  CLI();

  std::string app_name;
  bool opt_ast_dump = false;
  bool opt_ast_print = false;
  bool opt_emit_cxx_ir = false;
  bool opt_emit_mlir = false;
  bool opt_emit_spirv = false;
  bool opt_emit_wgsl = false;
  bool opt_emit_llvm = false;
  bool opt_dM = false;
  bool opt_dump_symbols = false;
  bool opt_dump_tokens = false;
  bool opt_dump_record_layouts = false;
  bool opt_E = false;
  bool opt_Eonly = false;
  bool opt_P = false;
  bool opt_H = false;
  bool opt_help = false;
  bool opt_nostdinc = false;
  bool opt_print_resource_dir = false;
  bool opt_print_target_triple = false;
  bool opt_nostdincpp = false;
  bool opt_S = false;
  bool opt_c = false;
  bool opt_link = false;
  bool opt_fsyntax_only = false;
  bool opt_fno_check = false;
  bool opt_freport_missing_types = false;
  bool opt_fno_reflect = false;
  bool opt_fno_strict_prototypes = false;
  bool opt_verify = false;
  bool opt_v = false;
  bool opt_emit_pch = false;
  bool opt_lsp = false;
  bool opt_lsp_test = false;
  bool opt_g = false;
  bool opt_O = false;
  bool opt_O0 = false;
  bool opt_O1 = false;
  bool opt_O2 = false;
  bool opt_O3 = false;
  bool opt_Os = false;
  bool opt_Oz = false;
  bool opt_M = false;
  bool opt_MD = false;
  bool opt_MM = false;
  bool opt_MMD = false;
  bool opt_MP = false;

  [[nodiscard]] auto optimizationLevel() const -> int;

  [[nodiscard]] auto exceptionsEnabled(bool defaults = true) const -> bool;

  [[nodiscard]] auto blocksEnabled(bool defaults) const -> bool;

  [[nodiscard]] auto experimentalSCFEnabled(bool defaults = false) const
      -> bool;

  [[nodiscard]] auto experimentalCxxIREnabled() const -> bool;

  [[nodiscard]] auto irVerificationEnabled() const -> bool;

  [[nodiscard]] auto rttiEnabled() const -> bool;

  [[nodiscard]] auto positionIndependence(PositionIndependence defaults) const
      -> PositionIndependence;

  [[nodiscard]] auto stopsBeforeLink() const -> bool;

  [[nodiscard]] auto links() const -> bool;

  [[nodiscard]] auto hostOnlyOutputOption() const -> std::optional<std::string>;

  auto parse(int& argc, char**& argv) -> bool;

  void addOption(std::string option, std::string value);

  [[nodiscard]] auto count(const std::string& flag) const -> int;
  [[nodiscard]] auto getSingle(const std::string& opt) const
      -> std::optional<std::string>;
  [[nodiscard]] auto getLast(std::initializer_list<std::string_view> spellings)
      const -> std::optional<std::string>;
  [[nodiscard]] auto get(const std::string& opt) const
      -> std::vector<std::string>;
  [[nodiscard]] auto positionals() const -> std::vector<std::string>;

  void showHelp();

  [[nodiscard]] auto begin() const { return result_.begin(); }
  [[nodiscard]] auto end() const { return result_.end(); }
};
}  // namespace cxx
