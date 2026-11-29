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

#include <cxx/cxx_fwd.h>

#include <filesystem>
#include <string>
#include <unordered_map>

namespace cxx::fs {

using path = std::filesystem::path;

using std::filesystem::absolute;
using std::filesystem::exists;
using std::filesystem::is_directory;
using std::filesystem::is_symlink;
using std::filesystem::read_symlink;

inline constexpr bool kHasProcessWorkingDirectory =
#if defined(__EMSCRIPTEN__) || defined(__wasi__)
    false;
#else
    true;
#endif

[[nodiscard]] auto working_directory() -> path;

[[nodiscard]] auto file_identity(const path& file) -> path;

class FileIdentities {
 public:
  [[nodiscard]] auto of(const std::string& fileName) -> const std::string&;

 private:
  [[nodiscard]] auto resolve(const path& file) -> path;
  [[nodiscard]] auto canonicalDirectory(const path& directory) -> const path&;

  std::unordered_map<std::string, std::string> files_;
  std::unordered_map<std::string, path> directories_;
};

}  // namespace cxx::fs
