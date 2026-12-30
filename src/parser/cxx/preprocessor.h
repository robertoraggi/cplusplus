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

#include <cxx/preprocessor_fwd.h>
#include <cxx/preprocessor_snapshot.h>
#include <cxx/source_resolver.h>
#include <cxx/triple.h>

#include <format>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace cxx {

class Token;
class DiagnosticsClient;
class CommentHandler;
class Preprocessor;
class PreprocessorDelegate;
class SourcePosition;

class CommentHandler {
 public:
  virtual ~CommentHandler() = default;

  virtual void handleComment(Preprocessor* preprocessor,
                             const Token& token) = 0;
};

class Preprocessor final : public SourceResolver {
 public:
  Preprocessor(Preprocessor&&) noexcept = default;
  auto operator=(Preprocessor&&) noexcept -> Preprocessor& = default;

  explicit Preprocessor(Control* control, DiagnosticsClient* diagnosticsClient);
  ~Preprocessor();

  [[nodiscard]] auto control() const -> Control*;

  [[nodiscard]] auto diagnosticsClient() const -> DiagnosticsClient*;

  [[nodiscard]] auto language() const -> LanguageKind;
  [[nodiscard]] auto isIdentifier(std::string_view spelling) const -> bool;
  void setLanguage(LanguageKind lang);

  [[nodiscard]] auto cplusplusVersion() const -> long;
  void setCplusplusVersion(long version);

  [[nodiscard]] auto stdcVersion() const -> long;
  void setStdcVersion(long version);

  [[nodiscard]] auto targetArch() const -> TripleArch;
  void setTargetArch(TripleArch arch);

  void setExceptionsEnabled(bool exceptionsEnabled);
  void setRttiEnabled(bool rttiEnabled);
  void setBlocksEnabled(bool blocksEnabled);

  [[nodiscard]] auto preprocessorDelegate() const -> PreprocessorDelegate*;

  [[nodiscard]] auto commentHandler() const -> CommentHandler*;
  void setCommentHandler(CommentHandler* commentHandler);

  [[nodiscard]] auto currentPath() const -> std::string;
  void setCurrentPath(std::string currentPath);

  [[nodiscard]] auto omitLineMarkers() const -> bool;
  void setOmitLineMarkers(bool omitLineMarkers);

  void setOnWillIncludeHeader(
      std::function<void(const std::string&, int)> willIncludeHeader);

  void beginPreprocessing(std::string source, std::string fileName,
                          std::vector<Token>& outputTokens);

  void endPreprocessing(std::vector<Token>& outputTokens);

  static constexpr std::string_view kBuiltinsFileName = "<builtins>";

  [[nodiscard]] auto builtinsFileId() const -> int;

  [[nodiscard]] auto mainSourceFileId() const -> int;

  [[nodiscard]] auto continuePreprocessing(std::vector<Token>& outputTokens)
      -> PreprocessingState;

  [[nodiscard]] auto sourceFileName(uint32_t sourceFileId) const
      -> const std::string&;

  [[nodiscard]] auto source(uint32_t sourceFileId) const -> const std::string&;

  void preprocess(std::string source, std::string fileName,
                  std::vector<Token>& tokens);

  struct Text {
    const Preprocessor& preprocessor;
    const std::vector<Token>& tokens;
    const std::vector<std::pair<unsigned, int>>& packChanges;

    auto formatTo(std::format_context::iterator out) const
        -> std::format_context::iterator;
  };

  struct Macros {
    const Preprocessor& preprocessor;

    auto formatTo(std::format_context::iterator out) const
        -> std::format_context::iterator;
  };

  [[nodiscard]] auto preprocessedText(
      const std::vector<Token>& tokens,
      const std::vector<std::pair<unsigned, int>>& packChanges) const -> Text;
  [[nodiscard]] auto macros() const -> Macros;

  [[nodiscard]] auto systemIncludePaths() const
      -> const std::vector<std::string>&;

  void addSystemIncludePath(std::string path);

  [[nodiscard]] auto systemFrameworkPaths() const
      -> const std::vector<std::string>&;

  void addSystemFrameworkPath(std::string path);

  [[nodiscard]] auto userFrameworkPaths() const
      -> const std::vector<std::string>&;

  void addUserFrameworkPath(std::string path);

  [[nodiscard]] auto quoteIncludePaths() const
      -> const std::vector<std::string>&;

  void addQuoteIncludePath(std::string path);

  [[nodiscard]] auto userIncludePaths() const
      -> const std::vector<std::string>&;

  void addUserIncludePath(std::string path);

  [[nodiscard]] auto includedFiles() const
      -> const std::vector<std::pair<std::string, bool>>&;

  [[nodiscard]] auto isSystemHeader(std::uint32_t sourceFileId) const
      -> bool override;

  void setDisableCurrentDirSearch(bool disable);

  void defineMacro(const std::string& name, const std::string& body);

  void undefMacro(const std::string& name);

  void setPreambleOnly(bool enabled);
  [[nodiscard]] auto preambleOnly() const -> bool;
  [[nodiscard]] auto preambleSize() const -> std::optional<std::size_t>;
  [[nodiscard]] auto preambleState() const -> PreprocessorSnapshot;

  [[nodiscard]] auto canSnapshot() const -> bool;

  [[nodiscard]] auto snapshotBlocker() const -> std::string_view;

  [[nodiscard]] auto snapshot() const -> PreprocessorSnapshot;

  void restore(const PreprocessorSnapshot& snapshot);

  struct Source {
    std::string_view fileName;
    std::span<int> lineOffsets;
  };

  [[nodiscard]] auto sources() const -> std::vector<Source>;

  [[nodiscard]] auto presumedTokenStartPosition(const Token& token) const
      -> SourcePosition;

  [[nodiscard]] auto tokenStartPosition(const Token& token) const
      -> SourcePosition override;

  [[nodiscard]] auto tokenEndPosition(const Token& token) const
      -> SourcePosition override;

  [[nodiscard]] auto getTextLine(const Token& token) const
      -> std::string_view override;

  [[nodiscard]] auto getTokenText(const Token& token) const
      -> std::string_view override;

  [[nodiscard]] auto includeStack(const Token& token) const
      -> std::vector<SourcePosition> override;

  [[nodiscard]] auto resolve(const Include& include, bool isIncludeNext) const
      -> std::optional<std::string>;

  void requestCodeCompletionAt(std::uint32_t line, std::uint32_t column);

  [[nodiscard]] auto includeCompletion() const -> const IncludeCompletion*;

  [[nodiscard]] static auto isInsideIncludeDirective(std::string_view source,
                                                     std::size_t offset)
      -> bool;

  [[nodiscard]] auto hasCodeCompletionRequest() const -> bool;

  void squeeze();

 private:
  struct Private;
  struct ParseArguments;
  friend struct PendingInclude;
  friend struct PendingFileContent;
  friend struct PendingIncludeCompletion;
  friend class DefaultPreprocessorState;
  std::unique_ptr<Private> d;
};

class DefaultPreprocessorState {
  Preprocessor& self;
  bool done = false;

 public:
  explicit DefaultPreprocessorState(Preprocessor& self) : self(self) {}

  explicit operator bool() const { return !done; }

  void operator()(const ProcessingComplete&);
  void operator()(const CanContinuePreprocessing&);
  void operator()(const PendingInclude& status);
  void operator()(const PendingHasIncludes& status);
  void operator()(const PendingFileContent& status);
  void operator()(const PendingIncludeCompletion& status);
  void operator()(const EnteringFile&);
  void operator()(const LeavingFile&);
};

}  // namespace cxx

template <>
struct std::formatter<cxx::Preprocessor::Text> {
  [[nodiscard]] constexpr auto parse(std::format_parse_context& context) {
    return context.begin();
  }
  auto format(const cxx::Preprocessor::Text& text,
              std::format_context& context) const {
    return text.formatTo(context.out());
  }
};

template <>
struct std::formatter<cxx::Preprocessor::Macros> {
  [[nodiscard]] constexpr auto parse(std::format_parse_context& context) {
    return context.begin();
  }
  auto format(const cxx::Preprocessor::Macros& macros,
              std::format_context& context) const {
    return macros.formatTo(context.out());
  }
};
