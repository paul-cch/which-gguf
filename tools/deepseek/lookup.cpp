// Read a stream of little-endian uint32 row IDs. Return 256 floats per row.
// The actual, full-size, memory-mapped tensor is the source of GGML_OP_GET_ROWS.
#include "ggml.h"
#include "ggml-cpu.h"
#include "gguf.h"
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <iostream>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace {
constexpr int64_t rows = 768022850;
constexpr size_t width = 256;
constexpr size_t header = 192;
constexpr size_t total = header + 56 * rows;
constexpr size_t batch = 1024;
void check(bool ok, const char * reason) {
    if (!ok) {
        std::cerr << reason << '\n';
        std::exit(1);
    }
}
}

int main(int argc, char ** argv) {
    check(argc == 2, "Usage: lookup TABLE < ids.u32 > result.f32");
    const int fd = open(argv[1], O_RDONLY);
    struct stat status{};
    check(fd >= 0 && fstat(fd, &status) == 0 && S_ISREG(status.st_mode) &&
          status.st_size == static_cast<off_t>(total), "Unexpected table length");
    auto * mem = static_cast<unsigned char *>(mmap(nullptr, total, PROT_READ, MAP_PRIVATE, fd, 0));
    check(mem != MAP_FAILED, "Unable to map table");
    close(fd);
    madvise(mem, total, MADV_RANDOM);

    ggml_context * meta = nullptr;
    auto * file = gguf_init_from_buffer(mem, header, {true, &meta});
    check(file && meta && gguf_get_n_tensors(file) == 1 &&
          gguf_get_data_offset(file) == header && gguf_get_tensor_offset(file, 0) == 0,
          "Unexpected GGUF header");
    auto * table = ggml_get_tensor(meta, "per_layer_token_embd.weight");
    check(table && table->type == GGML_TYPE_PTQ1_0 && table->ne[0] == width &&
          table->ne[1] == rows && table->ne[2] == 1 && table->ne[3] == 1 &&
          ggml_nbytes(table) == total - header && table->nb[1] == 56,
          "Unexpected tensor layout");
    table->data = mem + header;

    auto * backend = ggml_backend_cpu_init();
    check(backend, "Missing CPU backend");
    ggml_backend_cpu_set_n_threads(backend, 1);
    auto * ctx = ggml_init({4 << 20, nullptr, false});
    check(ctx, "GGML initialization failed");
    auto * indices = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, batch);
    auto * result = ggml_get_rows(ctx, table, indices);
    check(result->type == GGML_TYPE_F32 && ggml_is_contiguous(result) &&
          ggml_nbytes(result) == batch * width * sizeof(float), "Invalid lookup result");
    auto * graph = ggml_new_graph_custom(ctx, 32, false);
    ggml_build_forward_expand(graph, result);
    auto * ids = static_cast<int32_t *>(indices->data);
    size_t count = 0;
    for (;;) {
        const size_t bytes = std::fread(ids, 1, batch * sizeof(int32_t), stdin);
        check(!std::ferror(stdin) && bytes % sizeof(int32_t) == 0, "Invalid ID stream");
        const size_t n = bytes / sizeof(int32_t);
        if (!n) break;
        for (size_t i = 0; i < batch; ++i) {
            if (i >= n) ids[i] = ids[0];
            check(ids[i] >= 0 && ids[i] < rows, "Row index out of bounds");
        }
        check(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS, "CPU lookup failed");
        check(std::fwrite(result->data, width * sizeof(float), n, stdout) == n, "Output error");
        count += n;
    }
    check(count && std::fflush(stdout) == 0, "No rows or write failed");
    std::cerr << "ggml_get_rows returned " << count << " CPU rows\n";
    ggml_free(ctx);
    ggml_backend_free(backend);
    ggml_free(meta);
    gguf_free(file);
    munmap(mem, total);
}
