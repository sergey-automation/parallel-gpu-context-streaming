#!/usr/bin/env python3
"""Opt-in parallel CUDA -> pageable host -> file save for llama.cpp b12939.
Run from the source tree, or pass its path. No network, no commit, no build.
"""
import argparse
import difflib
from pathlib import Path
import sys

MARK = 'TURBOPREFILL_PARALLEL_CONTEXT_SAVE'
INCLUDES = '''#include <cstdlib>
#include <future>
#include <map>
#include <memory>
#include <new>
#include <system_error>
'''

# Extend the existing host serializer rather than duplicate its layout logic.
METHOD = r'''    // Explicit completion for disk saves. The regular RAM-cache path is unchanged.
    size_t finish_parallel_cuda() {
        std::map<ggml_backend_dev_t, std::vector<size_t>> groups;
        std::vector<size_t> other;
        for (size_t i = 0; i < winfos.size(); ++i) {
            const auto & w = winfos[i];
            if (w.size == 0) {
                continue;
            }
            const auto * t = w.tensor;
            auto * buf = t->view_src ? t->view_src->buffer : t->buffer;
            auto * buft = ggml_backend_buffer_get_type(buf);
            auto * dev = ggml_backend_buft_get_device(buft);
            // v1: only ordinary per-device CUDA buffers run in parallel.
            // CPU and other buffer types retain a serial copy path.
            auto * reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
            if (reg && !ggml_backend_buffer_is_host(buf) &&
                    std::strcmp(ggml_backend_reg_name(reg), "CUDA") == 0 &&
                    buft == ggml_backend_dev_buffer_type(dev)) {
                groups[dev].push_back(i);
            } else {
                other.push_back(i);
            }
        }

        if (groups.size() < 2) {
            return 0; // caller uses the original streaming file writer
        }
        // Unlike get_n(), individual get() does not register the whole
        // destination span as pinned memory. The final buffer is pageable.
        const auto copy = [this](const std::vector<size_t> & indices) {
            for (size_t i : indices) {
                const auto & w = winfos[i];
                ggml_backend_tensor_get(w.tensor, base_ptr + w.data_offset, w.offset, w.size);
            }
        };
        copy(other);

        // Each future waits for its worker even during exception unwinding.
        // All destination ranges were assigned by the stock serializer.
        std::vector<std::future<void>> workers;
        workers.reserve(groups.size());
        for (const auto & entry : groups) {
            const auto * indices = &entry.second;
            workers.emplace_back(std::async(std::launch::async, [&, indices] {
                copy(*indices);
            }));
        }
        for (auto & worker : workers) {
            worker.get();
        }
        winfos.clear();
        return groups.size();
    }

'''

SAVE = r'''    // TURBOPREFILL_PARALLEL_CONTEXT_SAVE: opt-in, v1 (CUDA -> pageable RAM -> file).
    // Do not use state_seq_get_data(): its in-memory format has extra fields.
    const char * parallel_env = std::getenv("LLAMA_PARALLEL_CONTEXT_SAVE");
    if (parallel_env && std::strcmp(parallel_env, "1") == 0) {
        std::unique_ptr<uint8_t[]> payload;
        size_t payload_size = 0;
        size_t n_gpu = 0;
        const int64_t t_start = ggml_time_us();
        try {
            llama_io_write_dummy counter(false);
            payload_size = state_seq_write_data(counter, seq_id, 0);
            if (payload_size != 0) {
                // No value initialization, mlock, cudaHostAlloc or free-RAM check.
                payload.reset(new uint8_t[payload_size]);
                llama_io_write_host host(payload.get(), payload_size, true);
                const size_t n = state_seq_write_data(host, seq_id, 0);
                if (n != payload_size) {
                    throw std::runtime_error("parallel context save: serialized size changed");
                }
                n_gpu = host.finish_parallel_cuda();
            }
        } catch (const std::bad_alloc & e) {
            LLAMA_LOG_WARN("%s: parallel context save allocation failed: %s; using serial writer\n", __func__, e.what());
            n_gpu = 0;
        } catch (const std::system_error & e) {
            LLAMA_LOG_WARN("%s: parallel context save worker failed: %s; using serial writer\n", __func__, e.what());
            n_gpu = 0;
        }
        if (n_gpu != 0) {
            const int64_t t_copy = ggml_time_us();
            // Header and tokens were written by the original file path.
            // Only the payload transport is different.
            file.write_raw(payload.get(), payload_size);
            const size_t res = file.tell();
            GGML_ASSERT(res == sizeof(uint32_t) * 3 + sizeof(llama_token) * n_token_count + payload_size);
            const int64_t t_write = ggml_time_us();
            LLAMA_LOG_INFO("%s: parallel context save: %zu CUDA devices, %.2f MiB, prepare+copy %.3f ms, file write %.3f ms\n",
                    __func__, n_gpu, payload_size / 1048576.0,
                    (t_copy - t_start) / 1000.0, (t_write - t_copy) / 1000.0);
            return res;
        }
        // Release the big buffer before the original streaming path.
        payload.reset();
    }

'''


def transform(src):
    if MARK in src:
        raise ValueError('patch already installed')
    def replace_one(s, old, new):
        if s.count(old) != 1:
            raise ValueError(f'expected exactly one source anchor: {old[:120]!r}')
        return s.replace(old, new, 1)
    start = src.index('class llama_io_write_host : public llama_io_write_i {')
    end = src.index('class llama_io_read_host : public llama_io_read_i {', start)
    part = src[start:end]
    part = replace_one(part, 'uint8_t * p, size_t len) : ptr(p), base_ptr(p), buf_size(len) {}',
        'uint8_t * p, size_t len, bool explicit_finish = false) : ptr(p), base_ptr(p), buf_size(len), explicit_finish(explicit_finish) {}')
    part = replace_one(part, 'if (winfos.empty()) {', 'if (explicit_finish || winfos.empty()) {')
    part = replace_one(part, '    void write(const void * src, size_t size) override {', METHOD + '    void write(const void * src, size_t size) override {')
    part = replace_one(part, '    std::vector<write_info> winfos;', '    std::vector<write_info> winfos;\n    const bool explicit_finish;')
    src = src[:start] + part + src[end:]
    # The file function must use the exact stock serialization path (flags 0).
    start = src.index('size_t llama_context::state_seq_save_file(')
    end = src.index('size_t llama_context::state_write_data(', start)
    part = src[start:end]
    part = replace_one(part, '    // save the context state using stream saving\n    llama_io_write_file io(&file);\n    state_seq_write_data(io, seq_id, 0);',
        SAVE + '    // save the context state using stream saving\n    llama_io_write_file io(&file);\n    state_seq_write_data(io, seq_id, 0);')
    src = src[:start] + part + src[end:]
    return replace_one(src, '#include <cstring>\n', '#include <cstring>\n' + INCLUDES)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', nargs='?', default='.')
    p.add_argument('--check', action='store_true', help='validate anchors and print diff; do not edit')
    args = p.parse_args()
    root = Path(args.root).expanduser().resolve()
    path = root / 'src/llama-context.cpp'
    try:
        raw = path.read_bytes()
        original = raw.decode('utf-8')
        if '\r\n' in original:
            raise ValueError('CRLF source not supported by this installer')
        updated = transform(original)
        if args.check:
            sys.stdout.writelines(difflib.unified_diff(original.splitlines(True), updated.splitlines(True), 'a/src/llama-context.cpp', 'b/src/llama-context.cpp'))
            return 0
        backup = path.with_name(path.name + '.pre-parallel-context-save.bak')
        # Never overwrite an existing backup.
        with backup.open('xb') as f:
            f.write(raw)
        tmp = path.with_name(path.name + '.parallel-save.tmp')
        with tmp.open('xb') as f:
            f.write(updated.encode('utf-8'))
        tmp.chmod(path.stat().st_mode & 0o777)
        tmp.replace(path)
        print(f'Patched: {path}\nBackup: {backup}\nEnable: LLAMA_PARALLEL_CONTEXT_SAVE=1')
        return 0
    except (OSError, ValueError) as e:
        print(f'Not applied: {e}', file=sys.stderr)
        return 1

if __name__ == '__main__':
    sys.exit(main())
