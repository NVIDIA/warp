// SPDX-FileCopyrightText: Copyright (c) 2023 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "../native/cpu_block_runtime.h"
#include "../native/crt.h"
#include "../warp_clang.h"
#include <clang/Basic/DiagnosticOptions.h>
#include <clang/Frontend/CompilerInstance.h>
#include <clang/Frontend/TextDiagnosticPrinter.h>
#if LLVM_VERSION_MAJOR >= 18
#include <llvm/Frontend/Debug/Options.h>
#else
#include <llvm/Support/CodeGen.h>
#endif
#if LLVM_VERSION_MAJOR == 21
#include <llvm/Support/VirtualFileSystem.h>
#endif
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <clang/Basic/TargetInfo.h>
#include <clang/CodeGen/CodeGenAction.h>
#include <clang/Frontend/FrontendActions.h>
#include <clang/Lex/PreprocessorOptions.h>
#include <llvm/ExecutionEngine/GenericValue.h>
#include <llvm/ExecutionEngine/JITEventListener.h>
#include <llvm/ExecutionEngine/JITLink/JITLinkMemoryManager.h>
#if LLVM_VERSION_MAJOR >= 22
#include <llvm/ExecutionEngine/Orc/Debugging/ELFDebugObjectPlugin.h>
#else
#include <llvm/ExecutionEngine/Orc/DebugObjectManagerPlugin.h>
#include <llvm/ExecutionEngine/Orc/EPCDebugObjectRegistrar.h>
#endif
#include <llvm/ExecutionEngine/Orc/ExecutionUtils.h>
#include <llvm/ExecutionEngine/Orc/LLJIT.h>
#include <llvm/ExecutionEngine/Orc/ObjectLinkingLayer.h>
#include <llvm/ExecutionEngine/Orc/RTDyldObjectLinkingLayer.h>
#include <llvm/ExecutionEngine/Orc/TargetProcess/TargetExecutionUtils.h>
#include <llvm/ExecutionEngine/SectionMemoryManager.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/LegacyPassManager.h>
#include <llvm/IR/Module.h>
#include <llvm/IRReader/IRReader.h>
#include <llvm/InitializePasses.h>
#include <llvm/Linker/Linker.h>
#include <llvm/MC/TargetRegistry.h>
#include <llvm/PassRegistry.h>
#include <llvm/Support/CommandLine.h>
#include <llvm/Support/TargetSelect.h>
#include <llvm/Support/raw_ostream.h>
#include <llvm/Target/TargetMachine.h>
#if LLVM_VERSION_MAJOR >= 16
#include <llvm/TargetParser/Host.h>
#else
#include <llvm/Support/Host.h>
#endif

#if defined(_WIN64)
extern "C" void __chkstk();
#elif defined(__APPLE__)
extern "C" void _bzero(void* s, size_t n) { memset(s, 0, n); }
extern "C" void __bzero(void* s, size_t n) { memset(s, 0, n); }
extern "C" void _memset_pattern16(void* s, const void* pattern, size_t n);
extern "C" void __memset_pattern16(void* s, const void* pattern, size_t n);
extern "C" __double2 __sincos_stret(double);
extern "C" __float2 __sincosf_stret(float);
#endif  // defined(__APPLE__)

extern "C" {

// GDB and LLDB support debugging of JIT-compiled code by observing calls to __jit_debug_register_code()
// by putting a breakpoint on it, and retrieving the debug info through __jit_debug_descriptor.
// On Linux it suffices for these symbols not to be stripped out, while for Windows a .pdb has to contain
// their information. LLVM defines them, but we don't want a huge .pdb with all LLVM source code's debug
// info. By forward-declaring them here it suffices to compile this file with /Zi.
extern struct jit_descriptor __jit_debug_descriptor;
extern void __jit_debug_register_code();
}

namespace wp {

#if defined(_WIN32)
// Windows x86-64 uses ELF for DWARF debugging while retaining the Microsoft
// calling convention. ARM64 stays native COFF because LLVM's ELF writer cannot
// represent Windows relocations, and a non-Windows triple would select the
// wrong stack-probing and TLS ABI. COFF ARM64 objects are linked by RTDyld
// because JITLink supports COFF only for x86-64.
#if defined(__aarch64__) || defined(_M_ARM64)
static const char* target_triple = "aarch64-pc-windows-msvc";
#else
static const char* target_triple = "x86_64-pc-windows-elf";
#endif
#else
static const char* target_triple = LLVM_DEFAULT_TARGET_TRIPLE;
#endif

// JITLink does not support COFF ARM64; RuntimeDyldCOFFAArch64 does.
#if defined(_WIN32) && (defined(__aarch64__) || defined(_M_ARM64))
static constexpr bool force_legacy_cpu_linker = true;
#else
static constexpr bool force_legacy_cpu_linker = false;
#endif

// Minimum CUDA compute capability that supports all of Warp's features.
// Since we always emit PTX (forward-compatible), targeting the minimum
// ensures the output runs on all supported GPUs.
static const char* cuda_target_arch = "sm_75";

static void initialize_llvm()
{
    // LLVM target registration mutates a process-global registry and must not
    // run concurrently when parallel module compilation enters native code.
    static std::once_flag init_flag;
    std::call_once(init_flag, []() {
        llvm::InitializeAllTargetInfos();
        llvm::InitializeAllTargets();
        llvm::InitializeAllTargetMCs();
        llvm::InitializeAllAsmPrinters();
    });
}

struct HostCpuInfo {
    std::string name;  // e.g. "znver5", "apple-m2", or "generic"
    std::string features;  // comma-separated, for TargetMachine: "+avx2,+fma,..."
    std::vector<std::string> feature_list;  // individual flags, for -target-feature args
};

// Thread-safe: C++11 guarantees local static initialization is synchronized.
static const HostCpuInfo& get_host_cpu_info()
{
    static HostCpuInfo info = []() {
        HostCpuInfo result;
        result.name = llvm::sys::getHostCPUName().str();

#if LLVM_VERSION_MAJOR >= 19
        // LLVM 19 changed getHostCPUFeatures() to return the feature map by value.
        llvm::StringMap<bool> feature_map = llvm::sys::getHostCPUFeatures();
#else
        llvm::StringMap<bool> feature_map;
        llvm::sys::getHostCPUFeatures(feature_map);
#endif

        for (const auto& f : feature_map) {
            // Skip avx10.1-256: getHostCPUFeatures() reports it on Intel Granite Rapids,
            // but Clang treats it as an invalid feature combination and warns that it
            // will be promoted to avx10.1-512 (one warning per compile).
            if (f.first() == "avx10.1-256") {
                continue;
            }
            std::string flag = (f.second ? "+" : "-") + f.first().str();
            result.feature_list.push_back(flag);
            if (!result.features.empty())
                result.features += ",";
            result.features += flag;
        }

        return result;
    }();
    return info;
}

static int get_effective_optimization_level(bool debug, int optimization_level)
{
    if (debug) {
        return 0;
    }

    switch (optimization_level) {
    case 0:
    case 1:
    case 2:
        return optimization_level;
    default:
        return 3;
    }
}

// LLVM command-line options are process-wide. Compilations with the same
// ordered LLVM arguments share one parsed state until the last one finishes.
struct LlvmOptionState {
    std::mutex mutex;
    std::condition_variable changed;
    std::vector<std::string> active_flags;
    std::unordered_map<llvm::cl::Option*, unsigned> original_positions;
    unsigned users = 0;
};

static LlvmOptionState llvm_option_state;

struct CpuCompilerFlags {
    std::vector<const char*> clang_flags;
    std::vector<std::string> llvm_flags;
};

static bool split_cpu_compiler_flags(const char** flags, CpuCompilerFlags& result)
{
    if (flags) {
        for (const char** flag = flags; *flag; ++flag) {
            const std::string value(*flag);
            if (value == "-mllvm") {
                if (!flag[1] || !*flag[1] || strcmp(flag[1], "-mllvm") == 0 || strncmp(flag[1], "-mllvm=", 7) == 0) {
                    std::cerr << "Warp: -mllvm requires one LLVM option argument" << std::endl;
                    return false;
                }
                result.llvm_flags.emplace_back(*++flag);
            } else if (value.compare(0, 7, "-mllvm=") == 0) {
                if (value.size() == 7) {
                    std::cerr << "Warp: -mllvm= requires one LLVM option argument" << std::endl;
                    return false;
                }
                result.llvm_flags.push_back(value.substr(7));
            } else if (value.rfind("-mdebug-pass", 0) == 0 || value.rfind("-mlimit-float-precision", 0) == 0) {
                // These Clang flags bypass the scoped -mllvm path.
                std::cerr << "Warp: Unsupported CPU compiler flag '" << value << "'" << std::endl;
                return false;
            } else {
                result.clang_flags.push_back(*flag);
            }
        }
    }
    result.clang_flags.push_back(nullptr);
    return true;
}

static void reset_llvm_options(const std::unordered_map<llvm::cl::Option*, unsigned>& original_positions)
{
    // LLVM increments a target option's count even when parsing its value
    // fails. Collect options first because reset() may change the registry.
    std::unordered_set<llvm::cl::Option*> touched;
    for (const auto& entry : llvm::cl::getRegisteredOptions()) {
        if (entry.second->getNumOccurrences() != 0) {
            touched.insert(entry.second);
        }
    }
    for (llvm::cl::Option* option : touched) {
        option->reset();
    }
    // Option::reset() does not restore Position, which some passes inspect.
    for (const auto& original : original_positions) {
        original.first->setPosition(original.second);
    }
}

class ScopedLlvmOptions {
    bool entered = false;

public:
    ScopedLlvmOptions() = default;
    ScopedLlvmOptions(const ScopedLlvmOptions&) = delete;
    ScopedLlvmOptions& operator=(const ScopedLlvmOptions&) = delete;

    bool enter(const std::vector<std::string>& llvm_flags)
    {
        for (const std::string& argument : llvm_flags) {
            if (argument[0] == '@') {
                std::cerr
                    << "Warp: -mllvm response files are unsupported because their contents bypass the kernel cache key"
                    << std::endl;
                return false;
            }
        }

        LlvmOptionState& state = llvm_option_state;
        std::unique_lock<std::mutex> lock(state.mutex);
        state.changed.wait(lock, [&] { return state.users == 0 || state.active_flags == llvm_flags; });
        if (state.users != 0) {
            ++state.users;
            entered = true;
            return true;
        }

        if (llvm_flags.empty()) {
            state.users = 1;
            entered = true;
            return true;
        }

        auto& registered = llvm::cl::getRegisteredOptions();
        std::unordered_map<llvm::cl::Option*, unsigned> original_positions;

        // The public Option API cannot snapshot arbitrary current values. Warp
        // leaves registered options at their built-in defaults; if another
        // caller has parsed options in this registry, fail instead of erasing
        // state that cannot be restored faithfully.
        for (const auto& entry : registered) {
            if (entry.second->getNumOccurrences() != 0) {
#if LLVM_VERSION_MAJOR >= 22
                const std::string name = entry.first.str();
#else
                const std::string name = entry.first().str();
#endif
                std::cerr << "Warp: Cannot scope -mllvm while LLVM option -" << name << " has a process-wide value"
                          << std::endl;
                return false;
            }
            original_positions.emplace(entry.second, entry.second->getPosition());
        }

        std::vector<const char*> argv = { "warp" };
        for (const std::string& argument : llvm_flags) {
            argv.push_back(argument.c_str());
        }
        std::string error;
        llvm::raw_string_ostream error_stream(error);
        bool parsed;
        try {
            parsed = llvm::cl::ParseCommandLineOptions(static_cast<int>(argv.size()), argv.data(), "", &error_stream);
            if (parsed) {
                state.active_flags = llvm_flags;
            }
        } catch (...) {
            reset_llvm_options(original_positions);
            state.active_flags.clear();
            state.changed.notify_all();
            return false;
        }
        if (!parsed) {
            error_stream.flush();
            std::cerr << "Warp: Invalid -mllvm option";
            for (const std::string& argument : llvm_flags) {
                std::cerr << " " << argument;
            }
            if (!error.empty()) {
                std::cerr << ": " << error;
            }
            std::cerr << std::endl;
            reset_llvm_options(original_positions);
            state.active_flags.clear();
            state.changed.notify_all();
            return false;
        }

        state.original_positions.swap(original_positions);
        state.users = 1;
        entered = true;
        return true;
    }

    void enter_default() { (void)enter({}); }

    ~ScopedLlvmOptions()
    {
        if (!entered) {
            return;
        }
        LlvmOptionState& state = llvm_option_state;
        std::unique_lock<std::mutex> lock(state.mutex);
        if (--state.users == 0) {
            if (!state.active_flags.empty()) {
                reset_llvm_options(state.original_positions);
            }
            state.active_flags.clear();
            state.original_positions.clear();
            lock.unlock();
            state.changed.notify_all();
        }
    }
};

static std::unique_ptr<clang::CompilerInstance> create_compiler(
    const std::string& input_file,
    const char* include_dir,
    int num_extra_include_dirs,
    const char** extra_include_dirs,
    bool is_cuda,
    bool debug,
    bool verify_fp,
    bool tiles_in_stack_memory,
    const char** extra_flags = nullptr,  // null-terminated array of flag strings, or nullptr for none
    int optimization_level = 3
)
{
    auto compiler_instance = std::make_unique<clang::CompilerInstance>();
    const int effective_optimization_level = get_effective_optimization_level(debug, optimization_level);
    bool enable_loop_vectorization = effective_optimization_level >= 2;
    bool enable_slp_vectorization = effective_optimization_level >= 2;
    // Compilation arguments
    std::vector<const char*> args;
    args.push_back(input_file.c_str());

    args.push_back("-I");
    args.push_back(include_dir);
    for (int i = 0; i < num_extra_include_dirs; ++i) {
        args.push_back("-I");
        args.push_back(extra_include_dirs[i]);
    }
    args.push_back("-std=c++17");

    switch (effective_optimization_level) {
    case 0:
        args.push_back("-O0");
        break;
    case 1:
        args.push_back("-O1");
        break;
    case 2:
        args.push_back("-O2");
        break;
    default:
        args.push_back("-O3");
        break;
    }

    if (is_cuda) {
        args.push_back("-triple");
        args.push_back("nvptx64-nvidia-cuda");

        args.push_back("-target-cpu");
        args.push_back(cuda_target_arch);
    } else {
        args.push_back("-triple");
        args.push_back(target_triple);

        // Append extra flags to args. Our "driver" expands -march=native inline
        // into -target-cpu and -target-feature flags, preserving flag order.
        // Other flags are passed through to the Clang frontend as-is.
        if (extra_flags) {
            for (const char** flag = extra_flags; *flag; ++flag) {
                if (strcmp(*flag, "-march=native") == 0) {
                    const auto& cpu = get_host_cpu_info();
                    if (cpu.name != "generic") {
                        args.push_back("-target-cpu");
                        args.push_back(cpu.name.c_str());
                    }
                    for (const auto& feat : cpu.feature_list) {
                        args.push_back("-target-feature");
                        args.push_back(feat.c_str());
                    }
                } else if (strcmp(*flag, "-fno-vectorize") == 0) {
                    // This driver option disables the loop vectorizer. Warp invokes cc1 directly.
                    enable_loop_vectorization = false;
                } else if (strcmp(*flag, "-fno-slp-vectorize") == 0) {
                    // This driver option disables the SLP vectorizer. Warp invokes cc1 directly.
                    enable_slp_vectorization = false;
                } else {
                    args.push_back(*flag);
                }
            }
        }

#if defined(__x86_64__) || defined(_M_X64)
        // F16C is required for _Float16 conversions in builtin.h. Duplicate
        // flags are harmless (last-wins semantics), so add unconditionally.
        args.push_back("-target-feature");
        args.push_back("+f16c");
#endif

#if defined(__aarch64__) || defined(_M_ARM64)
        if (tiles_in_stack_memory) {
            // Static memory support is broken on AArch64 CPUs. As a workaround we reserve some stack memory on kernel
            // entry, and point the callee-saved x28 register to it so we can access it anywhere. See
            // tile_shared_storage_t in tile.h.
            args.push_back("-target-feature");
            args.push_back("+reserve-x28");
        }
#endif
    }

#if LLVM_VERSION_MAJOR >= 21
    // LLVM 21 stopped heap-allocating DiagnosticOptions: TextDiagnosticPrinter
    // and DiagnosticsEngine take it by reference and the printer keeps that
    // reference for its lifetime. Since the printer is transferred to and
    // outlives create_compiler via the CompilerInstance, bind the reference to
    // the invocation's options rather than a local that would leave the printer
    // dangling once this function returns.
    clang::DiagnosticOptions& diagnostic_options = compiler_instance->getInvocation().getDiagnosticOpts();
    std::unique_ptr<clang::TextDiagnosticPrinter> text_diagnostic_printer
        = std::make_unique<clang::TextDiagnosticPrinter>(llvm::errs(), diagnostic_options);
    clang::IntrusiveRefCntPtr<clang::DiagnosticIDs> diagnostic_ids;
    std::unique_ptr<clang::DiagnosticsEngine> diagnostic_engine = std::make_unique<clang::DiagnosticsEngine>(
        diagnostic_ids, diagnostic_options, text_diagnostic_printer.release()
    );
#else
    clang::IntrusiveRefCntPtr<clang::DiagnosticOptions> diagnostic_options = new clang::DiagnosticOptions();
    std::unique_ptr<clang::TextDiagnosticPrinter> text_diagnostic_printer
        = std::make_unique<clang::TextDiagnosticPrinter>(llvm::errs(), &*diagnostic_options);
    clang::IntrusiveRefCntPtr<clang::DiagnosticIDs> diagnostic_ids;
    std::unique_ptr<clang::DiagnosticsEngine> diagnostic_engine = std::make_unique<clang::DiagnosticsEngine>(
        diagnostic_ids, &*diagnostic_options, text_diagnostic_printer.release()
    );
#endif

    auto& compiler_invocation = compiler_instance->getInvocation();
    clang::CompilerInvocation::CreateFromArgs(compiler_invocation, args, *diagnostic_engine);

    // The Clang driver normally enables these passes for -O2/-O3, but Warp calls
    // cc1 directly. Keep optimized CPU compilation consistent with the driver.
    if (!is_cuda) {
        compiler_invocation.getCodeGenOpts().VectorizeLoop = enable_loop_vectorization;
        compiler_invocation.getCodeGenOpts().VectorizeSLP = enable_slp_vectorization;
    }

    if (debug) {
#if LLVM_VERSION_MAJOR >= 18
        compiler_invocation.getCodeGenOpts().setDebugInfo(llvm::codegenoptions::FullDebugInfo);
#else
        compiler_invocation.getCodeGenOpts().setDebugInfo(clang::codegenoptions::FullDebugInfo);
#endif
    }

    if (!debug) {
        compiler_instance->getPreprocessorOpts().addMacroDef("NDEBUG");
    }

    if (is_cuda) {
        // According to https://llvm.org/docs/CompileCudaWithLLVM.html, "Both clang and nvcc define `__CUDACC__` during
        // CUDA compilation." But this normally happens in the __clang_cuda_runtime_wrapper.h header, which we don't
        // include. The __CUDA__ and __CUDA_ARCH__ macros are internally defined by
        // llvm-project/clang/lib/Frontend/InitPreprocessor.cpp
        compiler_instance->getPreprocessorOpts().addMacroDef("__CUDACC__");

        compiler_instance->getLangOpts().CUDA = 1;
        compiler_instance->getLangOpts().CUDAIsDevice = 1;
    } else {
        if (verify_fp) {
            compiler_instance->getPreprocessorOpts().addMacroDef("WP_VERIFY_FP");
        }

        if (tiles_in_stack_memory) {
            compiler_instance->getPreprocessorOpts().addMacroDef("WP_ENABLE_TILES_IN_STACK_MEMORY");
        }

        compiler_instance->getLangOpts().MicrosoftExt = 1;  // __forceinline / __int64
        compiler_instance->getLangOpts().DeclSpecKeyword = 1;  // __declspec
    }

    // For LLVM >= 21, transfer ownership of the DiagnosticConsumer from the
    // local DiagnosticsEngine to the CompilerInstance so the printer outlives
    // create_compiler's scope. takeClient() moves the owning unique_ptr out of
    // the engine; setClient(getClient(), /*ShouldOwnClient=*/false) must NOT be
    // used for this, because it resets the owning unique_ptr (deleting the
    // printer) and then stores that freed pointer as the non-owned client,
    // leaving the CompilerInstance's engine with a dangling consumer that every
    // compile virtual-calls in FrontendAction::EndSourceFile().
    // For LLVM < 21, passing nullptr makes createDiagnostics create its own
    // internal printer (text_diagnostic_printer was already released into
    // diagnostic_engine above).
#if LLVM_VERSION_MAJOR >= 22
    compiler_instance->createDiagnostics(diagnostic_engine->takeClient().release(), true);
#elif LLVM_VERSION_MAJOR == 21
    compiler_instance->createDiagnostics(
        *llvm::vfs::getRealFileSystem(), diagnostic_engine->takeClient().release(), true
    );
#else
    compiler_instance->createDiagnostics(text_diagnostic_printer.get(), false);
#endif

    return compiler_instance;
}

static bool generate_pch(
    const char* include_dir,
    const std::string& pch_path,
    bool debug,
    bool verify_fp,
    bool tiles_in_stack_memory,
    const char** extra_flags,
    int optimization_level,
    bool verbose,
    int block_dim
)
{
    if (verbose) {
        std::cout << "Warp: Generating precompiled header: " << pch_path << std::endl;
    }

    std::string input_file = "pch_gen.cpp";

    // Build the PCH at the same optimization level as the modules that will
    // consume it. Clang records the -O level in the PCH and rejects it with
    // "OptimizationLevel differs in precompiled file" if a module is compiled
    // at a different level. Without this the PCH defaulted to -O3 while CPU
    // modules build at -O2 (see build_cpu in build.py), so every module failed
    // the PCH check and paid a full no-PCH recompile.
    auto compiler = create_compiler(
        input_file, include_dir, 0, nullptr, false, debug, verify_fp, tiles_in_stack_memory, extra_flags,
        optimization_level
    );

    // Create a source buffer that includes the main header.
    // WP_NO_CRT skips system headers (assert.h, math.h, etc.) which aren't
    // available in our embedded Clang — matching codegen.py's module headers.
    // WP_TILE_BLOCK_DIM must match the value used by the module to avoid
    // template instantiation mismatches in tile.h.
    std::string pch_src = "#define WP_TILE_BLOCK_DIM " + std::to_string(block_dim)
        + "\n"
          "#define WP_NO_CRT\n"
          "#include \"builtin.h\"\n";
    std::unique_ptr<llvm::MemoryBuffer> buffer = llvm::MemoryBuffer::getMemBufferCopy(pch_src);
    compiler->getInvocation().getPreprocessorOpts().addRemappedFile(input_file.c_str(), buffer.get());

    compiler->getFrontendOpts().OutputFile = pch_path;

    clang::GeneratePCHAction generate_pch_action;
    bool success = compiler->ExecuteAction(generate_pch_action);
    (void)buffer.release();

    if (success && verbose) {
        std::cout << "Warp: Precompiled header generated successfully" << std::endl;
    }

    return success;
}

static std::unique_ptr<llvm::Module> source_to_llvm(
    bool is_cuda,
    const std::string& input_file,
    const char* cpp_src,
    const char* include_dir,
    int num_extra_include_dirs,
    const char** extra_include_dirs,
    bool debug,
    bool verify_fp,
    llvm::LLVMContext& context,
    bool tiles_in_stack_memory,
    const char** extra_flags = nullptr,  // null-terminated array of flag strings, or nullptr for none
    int optimization_level = 3,
    const char* pch_path = nullptr
)
{
    auto compiler = create_compiler(
        input_file, include_dir, num_extra_include_dirs, extra_include_dirs, is_cuda, debug, verify_fp,
        tiles_in_stack_memory, extra_flags, optimization_level
    );

    // Map code to a MemoryBuffer
    std::unique_ptr<llvm::MemoryBuffer> buffer = llvm::MemoryBuffer::getMemBufferCopy(cpp_src);
    compiler->getInvocation().getPreprocessorOpts().addRemappedFile(input_file.c_str(), buffer.get());

    // Use precompiled header if available (CPU path only)
    if (pch_path && !is_cuda) {
        compiler->getPreprocessorOpts().ImplicitPCHInclude = pch_path;
        // Suppress macro redefinition warnings — both the PCH and the module
        // source define macros like WP_TILE_BLOCK_DIM to the same value
        // (matching block_dim), and Clang warns on any redefinition.
        compiler->getDiagnostics().setSeverityForGroup(
            clang::diag::Flavor::WarningOrError, "macro-redefined", clang::diag::Severity::Ignored
        );
    }

    clang::EmitLLVMOnlyAction emit_llvm_only_action(&context);
    bool success = compiler->ExecuteAction(emit_llvm_only_action);

    // Ownership of the buffer was transferred to the SourceManager during
    // ExecuteAction() (RetainRemappedFileBuffers defaults to false).
    // Release the unique_ptr to avoid a double-free.
    (void)buffer.release();

    return success ? std::move(emit_llvm_only_action.takeModule()) : nullptr;
}

// Return a stable filename component for the ordered flag tokens passed to
// create_compiler(). Hash at the native boundary so the PCH key reflects the
// tokenized flags, not inconsequential whitespace in the Python option string.
//
// FNV-1a is sufficient for this ephemeral cache key; this is not a security or
// content-integrity hash. A null byte terminates each token in the hashed byte
// stream, making token boundaries unambiguous because C strings cannot contain
// embedded nulls. A null pointer and an empty array both represent no flags.
static std::string hash_compiler_flags(const char** extra_flags)
{
    constexpr std::uint64_t fnv_offset_basis = 14695981039346656037ull;
    constexpr std::uint64_t fnv_prime = 1099511628211ull;

    std::uint64_t hash = fnv_offset_basis;
    const auto hash_byte = [&hash, fnv_prime](unsigned char byte) {
        hash ^= byte;
        hash *= fnv_prime;
    };

    if (extra_flags) {
        for (const char** flag = extra_flags; *flag; ++flag) {
            const auto* byte = reinterpret_cast<const unsigned char*>(*flag);
            while (*byte) {
                hash_byte(*byte++);
            }
            hash_byte(0);
        }
    }

    constexpr char hex_digits[] = "0123456789abcdef";
    std::string hex_hash(16, '0');
    for (size_t i = hex_hash.size(); i > 0; --i) {
        hex_hash[i - 1] = hex_digits[hash & 0xf];
        hash >>= 4;
    }
    return hex_hash;
}

#if defined(_WIN32) && (defined(__x86_64__) || defined(_M_X64))
// Works around an LLVM bug:
// https://github.com/llvm/llvm-project/issues/251557
// The Microsoft x64 calling convention preserves XMM6-XMM15 across calls.
// LLVM's BreakFalseDeps pass runs after prologues are laid out and can zero an
// idle register in front of conversions such as vcvtsi2sd. It treats
// callee-saved registers that the function does not save as free, so with
// Warp's default -undef-reg-clearance, it often picks one of them and the
// function overwrites a register it must preserve. The System V convention
// preserves no XMM register, so functions inside the module use it. Functions
// that code outside the module can call, which are the entry points and
// functions whose address is taken, keep the Microsoft convention as wrappers
// around System V bodies. A wrapper's prologue saves the registers that the
// call to its body may overwrite.
static void use_sysv_abi_inside_module(llvm::Module& module)
{
    std::vector<llvm::Function*> functions;
    for (llvm::Function& function : module) {
        // Clang emits the C convention, and LLVM's optimizer switches internal
        // functions to fastcc. Both follow the Microsoft convention on Windows.
        // Variadic functions would need the System V va_list.
        const llvm::CallingConv::ID calling_convention = function.getCallingConv();
        if (!function.isDeclarationForLinker() && !function.isVarArg()
            && (calling_convention == llvm::CallingConv::C || calling_convention == llvm::CallingConv::Fast)) {
            functions.push_back(&function);
        }
    }

    for (llvm::Function* function : functions) {
        std::vector<llvm::CallBase*> direct_calls;
        for (llvm::User* user : function->users()) {
            auto* call = llvm::dyn_cast<llvm::CallBase>(user);
            if (call && call->getCalledOperand() == function) {
                direct_calls.push_back(call);
            }
        }

        llvm::Function* body = function;
        if (function->hasExternalLinkage() || function->hasAddressTaken()) {
            body = llvm::Function::Create(
                function->getFunctionType(), function->getLinkage(), function->getAddressSpace(),
                function->getName() + ".sysv", &module
            );
            // Copy while the body still has the source's linkage: LLVM asserts that a
            // local symbol keeps the default visibility and DLL storage class. Making
            // the body internal afterwards resets both, which drops dllexport.
            body->copyAttributesFrom(function);
            body->setLinkage(llvm::GlobalValue::InternalLinkage);
            body->setSubprogram(function->getSubprogram());
            function->setSubprogram(nullptr);
#if LLVM_VERSION_MAJOR >= 16
            body->splice(body->end(), function);
#else
            body->getBasicBlockList().splice(body->end(), function->getBasicBlockList());
#endif
            std::vector<llvm::Value*> arguments;
            for (unsigned i = 0; i < function->arg_size(); ++i) {
                body->getArg(i)->takeName(function->getArg(i));
                function->getArg(i)->replaceAllUsesWith(body->getArg(i));
                arguments.push_back(function->getArg(i));
            }

            llvm::IRBuilder<> builder(llvm::BasicBlock::Create(module.getContext(), "", function));
            llvm::CallInst* call = builder.CreateCall(body, arguments);
            call->setCallingConv(llvm::CallingConv::X86_64_SysV);
            call->setAttributes(function->getAttributes().removeFnAttributes(module.getContext()));
            if (function->getReturnType()->isVoidTy()) {
                builder.CreateRetVoid();
            } else {
                builder.CreateRet(call);
            }
        }

        body->setCallingConv(llvm::CallingConv::X86_64_SysV);
        // Windows does not reserve a red zone below the stack pointer.
        body->addFnAttr(llvm::Attribute::NoRedZone);
        for (llvm::CallBase* call : direct_calls) {
            call->setCalledFunction(body);
            call->setCallingConv(llvm::CallingConv::X86_64_SysV);
        }
    }
}
#endif

extern "C" {

WP_API int wp_compile_cpp(
    const char* cpp_src,
    const char* input_file,
    const char* include_dir,
    const char* output_file,
    bool debug,
    bool verify_fp,
    bool fuse_fp,
    bool tiles_in_stack_memory,
    const char** extra_flags,
    int optimization_level,
    bool verbose,
    bool use_precompiled_headers,
    const char* pch_dir,
    int block_dim
)
{
    initialize_llvm();
    CpuCompilerFlags compiler_flags;
    if (!split_cpu_compiler_flags(extra_flags, compiler_flags)) {
        return -1;
    }
    ScopedLlvmOptions llvm_options;
    if (!llvm_options.enter(compiler_flags.llvm_flags)) {
        return -1;
    }
    const char** clang_flags = compiler_flags.clang_flags.data();
    const int effective_optimization_level = get_effective_optimization_level(debug, optimization_level);

    // Determine PCH path if requested.
    // Each block_dim value gets its own PCH file because tile.h templates
    // are instantiated with WP_TILE_BLOCK_DIM baked into the PCH.
    std::string pch_path_str;
    const char* pch_path = nullptr;
    if (use_precompiled_headers && pch_dir) {
        // Keep fixed, bounded PCH inputs readable in the filename. Hash the
        // compiler flag sequence because it is ordered, variable-length, and may
        // contain characters unsuitable for filenames. Any new input that can
        // change PCH contents or compatibility must be represented here, either
        // directly or by a separately named digest.
        const std::string compiler_flags_hash = hash_compiler_flags(extra_flags);
        pch_path_str = std::string(pch_dir) + "/builtin_bd" + std::to_string(block_dim) + (verify_fp ? "_vfp" : "")
            + (debug ? "_dbg" : "") + (tiles_in_stack_memory ? "_tis" : "") + "_o"
            + std::to_string(effective_optimization_level) + "_f" + compiler_flags_hash + ".pch";

        // Check if the PCH file already exists
        FILE* f = fopen(pch_path_str.c_str(), "rb");
        if (f) {
            fclose(f);
            if (verbose) {
                std::cout << "Warp: Using existing precompiled header: " << pch_path_str << std::endl;
            }
        } else {
            // Generate the PCH file
            if (!generate_pch(
                    include_dir, pch_path_str, debug, verify_fp, tiles_in_stack_memory, clang_flags,
                    effective_optimization_level, verbose, block_dim
                )) {
                std::cerr << "Warp: PCH generation failed, compiling without precompiled headers" << std::endl;
                remove(pch_path_str.c_str());
                pch_path_str.clear();
            }
        }

        if (!pch_path_str.empty()) {
            pch_path = pch_path_str.c_str();
        }
    }

    // Use a unique_ptr so we can replace the context on fallback retry.
    // The LLVMContext must outlive the module through codegen.
    auto llvm_context = std::make_unique<llvm::LLVMContext>();
    std::unique_ptr<llvm::Module> module = source_to_llvm(
        false, input_file, cpp_src, include_dir, 0, nullptr, debug, verify_fp, *llvm_context, tiles_in_stack_memory,
        clang_flags, effective_optimization_level, pch_path
    );

    // Fallback: if compilation failed with PCH, retry without it
    if (!module && pch_path) {
        std::cerr << "Warp: Compilation with PCH failed, retrying without precompiled headers" << std::endl;
        // Delete the stale PCH so subsequent calls don't hit it again
        if (remove(pch_path_str.c_str()) != 0) {
            std::cerr << "Warp: Failed to remove stale PCH file: " << pch_path_str << std::endl;
        }

        // Need a fresh LLVMContext for the retry
        llvm_context = std::make_unique<llvm::LLVMContext>();
        module = source_to_llvm(
            false, input_file, cpp_src, include_dir, 0, nullptr, debug, verify_fp, *llvm_context, tiles_in_stack_memory,
            clang_flags, effective_optimization_level, nullptr
        );
    }

    if (!module) {
        return -1;
    }

#if defined(_WIN32) && (defined(__x86_64__) || defined(_M_X64))
    use_sysv_abi_inside_module(*module);
#endif

    std::string error;
#if LLVM_VERSION_MAJOR >= 22
    const llvm::Target* target = llvm::TargetRegistry::lookupTarget(llvm::Triple(target_triple), error);
#else
    const llvm::Target* target = llvm::TargetRegistry::lookupTarget(target_triple, error);
#endif

    // Check if -march=native was requested to set the backend target accordingly.
    bool use_native = false;
    if (clang_flags) {
        for (const char** flag = clang_flags; *flag; ++flag) {
            if (strcmp(*flag, "-march=native") == 0) {
                use_native = true;
                break;
            }
        }
    }

    const char* CPU = "generic";
    const char* features = "";
    if (use_native) {
        const auto& cpu = get_host_cpu_info();
        CPU = cpu.name.c_str();
        features = cpu.features.c_str();
    }
    llvm::TargetOptions target_options;
    if (fuse_fp)
        target_options.AllowFPOpFusion = llvm::FPOpFusion::Standard;
    else
        target_options.AllowFPOpFusion = llvm::FPOpFusion::Strict;
    llvm::Reloc::Model relocation_model = llvm::Reloc::PIC_;  // Position Independent Code
#if defined(_WIN32) && (defined(__aarch64__) || defined(_M_ARM64))
    // Windows ARM64 is always PIC. With the large code model, __chkstk uses
    // ADRP+ADD relocations that RTDyld cannot range-extend to warp-clang.dll.
    // The small model emits a BRANCH26 call, for which RTDyld creates a stub.
    llvm::CodeModel::Model code_model = llvm::CodeModel::Small;
#else
    llvm::CodeModel::Model code_model = llvm::CodeModel::Large;  // Don't make assumptions about displacement sizes
#endif

#if LLVM_VERSION_MAJOR >= 18
    llvm::CodeGenOptLevel codegen_opt;
#else
    llvm::CodeGenOpt::Level codegen_opt;
#define CodeGenOptLevel CodeGenOpt
#endif
    switch (effective_optimization_level) {
    case 0:
        codegen_opt = llvm::CodeGenOptLevel::None;
        break;
    case 1:
        codegen_opt = llvm::CodeGenOptLevel::Less;
        break;
    case 2:
        codegen_opt = llvm::CodeGenOptLevel::Default;
        break;
    default:
        codegen_opt = llvm::CodeGenOptLevel::Aggressive;
        break;
    }

#if LLVM_VERSION_MAJOR >= 20
    llvm::TargetMachine* target_machine = target->createTargetMachine(
        llvm::Triple(target_triple), CPU, features, target_options, relocation_model, code_model, codegen_opt
    );
#else
    llvm::TargetMachine* target_machine = target->createTargetMachine(
        target_triple, CPU, features, target_options, relocation_model, code_model, codegen_opt
    );
#endif

    module->setDataLayout(target_machine->createDataLayout());

    std::error_code error_code;
    llvm::raw_fd_ostream output(output_file, error_code, llvm::sys::fs::OF_None);

    llvm::legacy::PassManager pass_manager;
#if LLVM_VERSION_MAJOR >= 18
    llvm::CodeGenFileType file_type = llvm::CodeGenFileType::ObjectFile;
#else
    llvm::CodeGenFileType file_type = llvm::CGFT_ObjectFile;
#endif
    target_machine->addPassesToEmitFile(pass_manager, output, nullptr, file_type);

    pass_manager.run(*module);
    output.flush();

    delete target_machine;

    return 0;
}

WP_API int wp_compile_cuda(
    const char* cpp_src,
    const char* input_file,
    const char* include_dir,
    int num_cuda_include_dirs,
    const char** cuda_include_dirs,
    const char* output_file,
    bool debug
)
{
    initialize_llvm();
    ScopedLlvmOptions llvm_options;
    llvm_options.enter_default();

    llvm::LLVMContext context;
    std::unique_ptr<llvm::Module> module = source_to_llvm(
        true, input_file, cpp_src, include_dir, num_cuda_include_dirs, cuda_include_dirs, debug, false, context, false
    );

    if (!module) {
        return -1;
    }

    std::string error;

#if LLVM_VERSION_MAJOR >= 22
    const llvm::Target* target = llvm::TargetRegistry::lookupTarget(llvm::Triple("nvptx64-nvidia-cuda"), error);
#else
    const llvm::Target* target = llvm::TargetRegistry::lookupTarget("nvptx64-nvidia-cuda", error);
#endif
    const char* features = "+ptx75";  // Warp requires CUDA 11.5, which supports PTX ISA 7.5
    llvm::TargetOptions target_options;
    llvm::Reloc::Model relocation_model = llvm::Reloc::PIC_;
#if LLVM_VERSION_MAJOR >= 20
    llvm::TargetMachine* target_machine = target->createTargetMachine(
        llvm::Triple("nvptx64-nvidia-cuda"), cuda_target_arch, features, target_options, relocation_model
    );
#else
    llvm::TargetMachine* target_machine = target->createTargetMachine(
        "nvptx64-nvidia-cuda", cuda_target_arch, features, target_options, relocation_model
    );
#endif

    module->setDataLayout(target_machine->createDataLayout());

    // Link libdevice
    llvm::SMDiagnostic diagnostic;
    std::string libdevice_path = std::string(include_dir) + "/libdevice/libdevice.10.bc";
    std::unique_ptr<llvm::Module> libdevice(llvm::parseIRFile(libdevice_path, diagnostic, context));
    if (!libdevice) {
        return -1;
    }

    llvm::Linker linker(*module.get());
    if (linker.linkInModule(std::move(libdevice), llvm::Linker::Flags::LinkOnlyNeeded) == true) {
        return -1;
    }

    std::error_code error_code;
    llvm::raw_fd_ostream output(output_file, error_code, llvm::sys::fs::OF_None);

    llvm::legacy::PassManager pass_manager;
#if LLVM_VERSION_MAJOR >= 18
    llvm::CodeGenFileType file_type = llvm::CodeGenFileType::AssemblyFile;
#else
    llvm::CodeGenFileType file_type = llvm::CGFT_AssemblyFile;
#endif
    target_machine->addPassesToEmitFile(pass_manager, output, nullptr, file_type);

    pass_manager.run(*module);
    output.flush();

    delete target_machine;

    return 0;
}

// Two JIT instances: one for JITLink (default) and one for RTDyld (legacy).
// Both are created lazily on first use and kept alive so that modules loaded
// with either linker remain valid when the user switches between them.
static llvm::orc::LLJIT* jit_default = nullptr;
static llvm::orc::LLJIT* jit_legacy = nullptr;

// Protect lazy JIT creation and all access to their JITDylib registries.
// ctypes releases the GIL around native calls, so parallel Module.load()
// operations can enter wp_load_obj() concurrently. Serializing only these
// native registry operations keeps module compilation parallel while ensuring
// every successfully loaded module remains reachable for lookup and unloading.
static std::mutex jit_mutex;

// JIT-compiled cooperative kernels execute against the CPU block runtime in
// the core Warp library. Python installs this table after loading both shared
// libraries and before loading any CPU object files.
static wp_cpu_block_runtime_api cpu_block_runtime = {};

WP_API int wp_llvm_set_cpu_block_runtime(const wp_cpu_block_runtime_api* api)
{
    if (!api || !api->get_thread_idx || !api->get_active_count || !api->get_first_active_lane || !api->tile_sync
        || !api->run_block)
        return 0;

    std::lock_guard<std::mutex> lock(jit_mutex);
    cpu_block_runtime = *api;
    return 1;
}

// Return the JIT instance for the given linker mode, creating it if needed.
// The caller must hold jit_mutex.
static llvm::orc::LLJIT* get_or_create_jit(bool use_legacy_linker)
{
    if (use_legacy_linker && jit_legacy)
        return jit_legacy;
    if (!use_legacy_linker && jit_default)
        return jit_default;

    initialize_llvm();

    llvm::orc::LLJITBuilder builder;

    if (use_legacy_linker) {
        builder.setObjectLinkingLayerCreator(
#if LLVM_VERSION_MAJOR >= 21
            [](llvm::orc::ExecutionSession& session)
#else
            [](llvm::orc::ExecutionSession& session, const llvm::Triple& triple)
#endif
                -> llvm::Expected<std::unique_ptr<llvm::orc::ObjectLayer>> {
#if LLVM_VERSION_MAJOR >= 21
                auto get_memory_manager = [](const llvm::MemoryBuffer&) {
#else
                auto get_memory_manager = []() {
#endif
#if defined(_WIN32) && (defined(__aarch64__) || defined(_M_ARM64))
                    // Keep code and data in one allocation so ADRP+ADD references
                    // remain within ±4 GiB. RTDyld's COFF ARM64 relocator neither
                    // range-checks nor creates stubs for page-relative relocations.
                    return std::make_unique<llvm::SectionMemoryManager>(
                        /*MM=*/nullptr, /*ReserveAllocationSpace=*/true
                    );
#else
                    return std::make_unique<llvm::SectionMemoryManager>();
#endif
                };
                auto layer
                    = std::make_unique<llvm::orc::RTDyldObjectLinkingLayer>(session, std::move(get_memory_manager));

                layer->registerJITEventListener(*llvm::JITEventListener::createGDBRegistrationListener());

                // Make sure the debug info sections aren't stripped.
                layer->setProcessAllSections(true);

                return layer;
            }
        );
    } else {
        builder.setObjectLinkingLayerCreator(
#if LLVM_VERSION_MAJOR >= 21
            [](llvm::orc::ExecutionSession& session)
#else
            [](llvm::orc::ExecutionSession& session, const llvm::Triple& triple)
#endif
                -> llvm::Expected<std::unique_ptr<llvm::orc::ObjectLayer>> {
                auto layer = std::make_unique<llvm::orc::ObjectLinkingLayer>(session);

                // Register debug-object plugin for GDB/LLDB JIT debugging support.
                if (WP_ENABLE_DEBUG) {
#if LLVM_VERSION_MAJOR >= 22
                    // LLVM 22 replaced DebugObjectManagerPlugin + createJITLoaderGDBRegistrar
                    // with ELFDebugObjectPlugin, which resolves the GDB registration action
                    // internally and reports failure through an Error out-parameter.
                    llvm::Error err = llvm::Error::success();
                    auto plugin = std::make_shared<llvm::orc::ELFDebugObjectPlugin>(
                        session, /*RequireDebugSections=*/true, /*AutoRegisterCode=*/true, err
                    );
                    if (!err) {
                        layer->addPlugin(std::move(plugin));
                    } else {
                        llvm::consumeError(std::move(err));
                        std::cout << "Warp notice: JIT debug support is not available with "
                                     "this LLVM build. Step-through debugging of CPU kernels "
                                     "requires building Warp with --build-llvm, or setting "
                                     "wp.config.legacy_cpu_linker = True to use the legacy "
                                     "RTDyld linker."
                                  << std::endl;
                    }
#else
                    auto registrar = llvm::orc::createJITLoaderGDBRegistrar(session);
                    if (registrar) {
#if LLVM_VERSION_MAJOR >= 21
                        layer->addPlugin(
                            std::make_shared<llvm::orc::DebugObjectManagerPlugin>(
                                session, std::move(*registrar), true, true
                            )
                        );
#else
                        layer->addPlugin(
                            std::make_unique<llvm::orc::DebugObjectManagerPlugin>(session, std::move(*registrar))
                        );
#endif
                    } else {
                        llvm::consumeError(registrar.takeError());
                        std::cout << "Warp notice: JIT debug support is not available with "
                                     "this LLVM build. Step-through debugging of CPU kernels "
                                     "requires building Warp with --build-llvm, or setting "
                                     "wp.config.legacy_cpu_linker = True to use the legacy "
                                     "RTDyld linker."
                                  << std::endl;
                    }
#endif
                }

                return layer;
            }
        );
    }

    auto jit_expected = builder.create();

    if (!jit_expected) {
        std::cerr << "Failed to create JIT instance: " << toString(jit_expected.takeError()) << std::endl;
        return nullptr;
    }

    auto* jit = (*jit_expected).release();
    if (use_legacy_linker)
        jit_legacy = jit;
    else
        jit_default = jit;
    return jit;
}

// Find which JIT instance owns a module by name.
static llvm::orc::LLJIT* find_jit_for_module(const char* module_name)
{
    if (jit_default && jit_default->getJITDylibByName(module_name))
        return jit_default;
    if (jit_legacy && jit_legacy->getJITDylibByName(module_name))
        return jit_legacy;
    return nullptr;
}

// True when this warp-clang library was itself built with AddressSanitizer.
// A JIT-compiled kernel can only be instrumented when the host library carries
// the sanitizer runtime (there must be a single in-process copy and shadow
// memory). This gates both the reported sanitizer (wp_warp_clang_sanitizer) and
// the process-symbol generator that resolves a kernel's __asan_* callbacks
// (load_obj_buffer).
static bool warp_clang_is_asan_build()
{
#if defined(__SANITIZE_ADDRESS__)
    // Defined by GCC, MSVC, and Clang >= 14 when building with -fsanitize=address.
    return true;
#elif defined(__has_feature)
    return __has_feature(address_sanitizer);
#endif

    return false;
}

// Add an object to a new in-memory DLL named `module_name`.
// When `use_legacy_linker` is true, the legacy RTDyld linker is used instead
// of JITLink; this provides debug support with pre-built LLVM but is less
// robust against virtual address space fragmentation.
// Debug support (GDB/LLDB step-through) is enabled automatically in debug
// builds (WP_ENABLE_DEBUG=1).
static int load_obj_buffer(std::unique_ptr<llvm::MemoryBuffer> buffer, const char* module_name, bool use_legacy_linker)
{
    // Windows ARM64 COFF objects require RTDyld.
    use_legacy_linker = use_legacy_linker || force_legacy_cpu_linker;

    std::lock_guard<std::mutex> lock(jit_mutex);

    if (!cpu_block_runtime.run_block) {
        std::cerr << "The Warp CPU block runtime has not been bound" << std::endl;
        return -1;
    }

    auto* jit = get_or_create_jit(use_legacy_linker);
    if (!jit)
        return -1;

    auto dll = jit->createJITDylib(module_name);

    if (!dll) {
        std::cerr << "Failed to create JITDylib: " << toString(dll.takeError()) << std::endl;
        return -1;
    }

    // Define symbols for Warp's CRT functions subset
    {
#if defined(__APPLE__)
#define MANGLING_PREFIX "_"
#else
#define MANGLING_PREFIX ""
#endif

        const auto flags = llvm::JITSymbolFlags::Exported | llvm::JITSymbolFlags::Absolute;
#if LLVM_VERSION_MAJOR >= 18
#define SYMBOL(sym) { jit->getExecutionSession().intern(MANGLING_PREFIX #sym), { llvm::orc::ExecutorAddr::fromPtr(&::sym), flags} }
#define SYMBOL_T(sym, T) { jit->getExecutionSession().intern(MANGLING_PREFIX #sym), { llvm::orc::ExecutorAddr::fromPtr(static_cast<T>(&::sym)), flags} }
#define SYMBOL_PTR(sym, ptr) { jit->getExecutionSession().intern(MANGLING_PREFIX #sym), { llvm::orc::ExecutorAddr::fromPtr(ptr), flags} }

        auto error = dll->define(llvm::orc::absoluteSymbols(llvm::orc::SymbolMap({
#else
#define SYMBOL(sym) { jit->getExecutionSession().intern(MANGLING_PREFIX #sym), { llvm::pointerToJITTargetAddress(&::sym), flags} }
#define SYMBOL_T(sym, T) { jit->getExecutionSession().intern(MANGLING_PREFIX #sym), { llvm::pointerToJITTargetAddress(static_cast<T>(&::sym)), flags} }
#define SYMBOL_PTR(sym, ptr) { jit->getExecutionSession().intern(MANGLING_PREFIX #sym), { llvm::pointerToJITTargetAddress(ptr), flags} }

        auto error = dll->define(llvm::orc::absoluteSymbols({
#endif
            // Keep this table function-only on Windows ARM64. RTDyld can create
            // long-branch stubs for calls into warp-clang.dll, but not for
            // page-relative data references. Do not add data symbols here.
            SYMBOL(printf), SYMBOL(puts), SYMBOL(putchar), SYMBOL_T(abs, int (*)(int)), SYMBOL(llabs), SYMBOL(fmodf),
                SYMBOL_T(fmod, double (*)(double, double)), SYMBOL(logf), SYMBOL_T(log, double (*)(double)),
                SYMBOL(log2f), SYMBOL_T(log2, double (*)(double)), SYMBOL(log10f), SYMBOL_T(log10, double (*)(double)),
                SYMBOL(expf), SYMBOL_T(exp, double (*)(double)), SYMBOL(expm1f), SYMBOL_T(expm1, double (*)(double)),
                // LLVM may simplify power-of-two pow calls to exp2, then simplify exp2 with an integer-valued
                // exponent to ldexp. The JIT must resolve both libcall families.
                SYMBOL(exp2f), SYMBOL_T(exp2, double (*)(double)), SYMBOL(ldexpf),
                SYMBOL_T(ldexp, double (*)(double, int)), SYMBOL(sqrtf), SYMBOL_T(sqrt, double (*)(double)),
                SYMBOL(cbrtf), SYMBOL_T(cbrt, double (*)(double)), SYMBOL(powf),
                SYMBOL_T(pow, double (*)(double, double)), SYMBOL(floorf), SYMBOL_T(floor, double (*)(double)),
                SYMBOL(ceilf), SYMBOL_T(ceil, double (*)(double)), SYMBOL(fabsf), SYMBOL_T(fabs, double (*)(double)),
                SYMBOL(roundf), SYMBOL_T(round, double (*)(double)), SYMBOL(truncf),
                SYMBOL_T(trunc, double (*)(double)), SYMBOL(rintf), SYMBOL_T(rint, double (*)(double)), SYMBOL(acosf),
                SYMBOL_T(acos, double (*)(double)), SYMBOL(asinf), SYMBOL_T(asin, double (*)(double)), SYMBOL(atanf),
                SYMBOL_T(atan, double (*)(double)), SYMBOL(atan2f), SYMBOL_T(atan2, double (*)(double, double)),
                SYMBOL(cosf), SYMBOL_T(cos, double (*)(double)), SYMBOL(sinf), SYMBOL_T(sin, double (*)(double)),
                SYMBOL(tanf), SYMBOL_T(tan, double (*)(double)), SYMBOL(sinhf), SYMBOL_T(sinh, double (*)(double)),
                SYMBOL(coshf), SYMBOL_T(cosh, double (*)(double)), SYMBOL(tanhf), SYMBOL_T(tanh, double (*)(double)),
                SYMBOL(fmaf), SYMBOL_T(fma, double (*)(double, double, double)), SYMBOL(erff),
                SYMBOL_T(erf, double (*)(double)), SYMBOL(erfcf), SYMBOL_T(erfc, double (*)(double)), SYMBOL(erfinvf),
                SYMBOL_T(erfinv, double (*)(double)), SYMBOL(erfcinvf), SYMBOL_T(erfcinv, double (*)(double)),
                SYMBOL(memcpy), SYMBOL(memset), SYMBOL(memmove), SYMBOL(malloc), SYMBOL(calloc), SYMBOL(free),
                SYMBOL(_wp_assert), SYMBOL(_wp_isfinite), SYMBOL(_wp_isnan), SYMBOL(_wp_isinf),
                SYMBOL_PTR(wp_cpu_get_thread_idx, cpu_block_runtime.get_thread_idx),
                SYMBOL_PTR(wp_cpu_get_active_count, cpu_block_runtime.get_active_count),
                SYMBOL_PTR(wp_cpu_get_first_active_lane, cpu_block_runtime.get_first_active_lane),
                SYMBOL_PTR(wp_cpu_tile_sync, cpu_block_runtime.tile_sync),
                SYMBOL_PTR(wp_cpu_run_block, cpu_block_runtime.run_block),
#if defined(_WIN64)
                // For functions with large stack frames the compiler will emit a call to
                // __chkstk() to linearly touch each memory page. This grows the stack without
                // triggering the stack overflow guards.
                SYMBOL(__chkstk),
#elif defined(__APPLE__)
            SYMBOL(bzero),
            SYMBOL(_bzero),
            SYMBOL(memset_pattern16),
            SYMBOL(__sincos_stret), SYMBOL(__sincosf_stret),
#else
            SYMBOL(sincosf), SYMBOL_T(sincos, void (*)(double, double*, double*)),
#endif
#if LLVM_VERSION_MAJOR >= 18
        })));
#else
        }));
#endif

        if (error) {
            std::cerr << "Failed to define symbols: " << llvm::toString(std::move(error)) << std::endl;
            return -1;
        }
    }

    // When this library is built with AddressSanitizer, an instrumented JIT
    // kernel references the sanitizer runtime's callbacks (__asan_loadN,
    // __asan_shadow_memory_dynamic_address, etc.). Those live in the single
    // in-process sanitizer runtime this ASan-built library pulled in at load
    // time. Attach a fallback generator restricted to the sanitizer symbol
    // namespace so the kernel binds to that one runtime; the curated CRT symbol
    // set defined above stays authoritative for everything else, and non-ASan
    // builds are unaffected (no generator is added).
    if (warp_clang_is_asan_build()) {
        const char global_prefix = jit->getDataLayout().getGlobalPrefix();
        auto allow_sanitizer_symbols = [global_prefix](const llvm::orc::SymbolStringPtr& name) {
            llvm::StringRef symbol = *name;
            if (global_prefix && !symbol.empty() && symbol.front() == global_prefix)
                symbol = symbol.drop_front();
            // Match the sanitizer runtime namespaces with a version-agnostic prefix
            // check: StringRef spells this startswith() in LLVM < 16 and starts_with()
            // in >= 16, and the prebuilt LLVM may be either.
            auto has_prefix = [](llvm::StringRef s, const char* prefix) {
                const size_t n = strlen(prefix);
                return s.size() >= n && memcmp(s.data(), prefix, n) == 0;
            };
            return has_prefix(symbol, "__asan") || has_prefix(symbol, "__lsan") || has_prefix(symbol, "__ubsan")
                || has_prefix(symbol, "__sanitizer");
        };
        auto generator = llvm::orc::DynamicLibrarySearchGenerator::GetForCurrentProcess(
            global_prefix, std::move(allow_sanitizer_symbols)
        );
        if (!generator) {
            std::cerr << "Failed to create sanitizer symbol generator: " << llvm::toString(generator.takeError())
                      << std::endl;
            return -1;
        }
        (*dll).addGenerator(std::move(*generator));
    }

    auto err = jit->addObjectFile(*dll, std::move(buffer));
    if (err) {
        std::cerr << "Failed to add object file: " << llvm::toString(std::move(err)) << std::endl;
        // Remove the empty DLL after addObjectFile fails.
        if (auto remove_err = jit->getExecutionSession().removeJITDylib(*dll))
            llvm::consumeError(std::move(remove_err));
        return -1;
    }

    return 0;
}

WP_API int wp_load_obj(const char* object_file, const char* module_name, bool use_legacy_linker)
{
    if (!object_file || !module_name) {
        std::cerr << "Failed to load object: null path or module name" << std::endl;
        return -1;
    }
    auto buffer = llvm::MemoryBuffer::getFile(object_file);
    if (!buffer) {
        std::cerr << "Failed to load object file: " << buffer.getError().message() << std::endl;
        return -1;
    }
    return load_obj_buffer(std::move(*buffer), module_name, use_legacy_linker);
}

WP_API int wp_load_obj_from_bytes(const void* data, size_t size, const char* module_name, bool use_legacy_linker)
{
    if (!data || !module_name) {
        std::cerr << "Failed to load object: null data or module name" << std::endl;
        return -1;
    }
    // Copy the object, because the JIT links it lazily on the first symbol
    // lookup, which can happen after the caller has released its buffer.
    auto buffer
        = llvm::MemoryBuffer::getMemBufferCopy(llvm::StringRef(static_cast<const char*>(data), size), module_name);
    return load_obj_buffer(std::move(buffer), module_name, use_legacy_linker);
}

WP_API int wp_unload_obj(const char* module_name)
{
    std::lock_guard<std::mutex> lock(jit_mutex);

    auto* jit = find_jit_for_module(module_name);
    if (!jit)
        return 0;

    auto* dll = jit->getJITDylibByName(module_name);
    llvm::Error error = jit->getExecutionSession().removeJITDylib(*dll);

    if (error) {
        std::cerr << "Failed to unload: " << llvm::toString(std::move(error)) << std::endl;
        return -1;
    }

    return 0;
}

WP_API uint64_t wp_lookup(const char* dll_name, const char* function_name)
{
    std::lock_guard<std::mutex> lock(jit_mutex);

    auto* jit = find_jit_for_module(dll_name);
    if (!jit) {
        std::cerr << "Failed to find module: " << dll_name << std::endl;
        return 0;
    }

    auto* dll = jit->getJITDylibByName(dll_name);

    auto func = jit->lookup(*dll, function_name);

    if (!func) {
        std::cerr << "Failed to lookup symbol: " << llvm::toString(func.takeError()) << std::endl;
        return 0;
    }

    return func->getValue();
}

WP_API const char* wp_warp_clang_version() { return WP_VERSION_STRING; }

// Reports the sanitizer this warp-clang library was built with, so the Python
// layer can match JIT-compiled CPU kernels to the host runtime (a single
// in-process ASan runtime / shadow memory). Returns "address" for an
// AddressSanitizer build, or "" when no sanitizer is active. Returns a string
// (not a bool) so other sanitizers can be reported here in the future.
WP_API const char* wp_warp_clang_sanitizer() { return warp_clang_is_asan_build() ? "address" : ""; }

WP_API const char* wp_llvm_version()
{
    static char version[64];
    snprintf(version, sizeof(version), "%d.%d.%d", LLVM_VERSION_MAJOR, LLVM_VERSION_MINOR, LLVM_VERSION_PATCH);
    return version;
}

WP_API const char* wp_get_cpu_target_triple() { return target_triple; }

WP_API const char* wp_get_host_cpu_name() { return get_host_cpu_info().name.c_str(); }

WP_API const char* wp_get_host_cpu_features()
{
    // Build a comma-separated string of only the *enabled* features.
    // cpu.feature_list includes both +enabled and -disabled flags;
    // we filter to only the enabled ones and strip the leading '+'.
    static std::string enabled_features = []() {
        const auto& cpu = get_host_cpu_info();
        std::string result;
        for (const auto& flag : cpu.feature_list) {
            if (!flag.empty() && flag[0] == '+') {
                if (!result.empty())
                    result += ",";
                result += flag.substr(1);  // strip leading '+'
            }
        }
        return result;
    }();
    return enabled_features.c_str();
}

}  // extern "C"

}  // namespace wp
