#include "benchmark_stats.hpp"

#include "rknn_api.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

struct Options {
  std::string model_path;
  std::string input_pack_path;
  std::string rows_path;
  std::string plan_id;
  std::string runtime_artifact_sha256;
  std::string target;
  std::string runtime_name;
  std::string runtime_version;
  int warmup = 0;
  double sustained_seconds = 0.0;
  std::string telemetry_path;
};

struct InputPack {
  std::uint64_t n_rows = 0;
  std::uint64_t height = 0;
  std::uint64_t width = 0;
  std::uint64_t channels = 0;
  std::vector<float> data;
};

struct RowMeta {
  int index = -1;
  std::string image_sha256;
};

[[noreturn]] void fail(const std::string& message) {
  std::cerr << "error: " << message << std::endl;
  std::exit(2);
}

void require_rknn(int code, const char* what) {
  if (code != RKNN_SUCC) {
    std::ostringstream oss;
    oss << what << " failed with rknn code " << code;
    fail(oss.str());
  }
}

std::string json_escape(const std::string& value) {
  std::string out;
  out.reserve(value.size() + 8);
  for (unsigned char ch : value) {
    switch (ch) {
      case '\\':
        out += "\\\\";
        break;
      case '"':
        out += "\\\"";
        break;
      case '\b':
        out += "\\b";
        break;
      case '\f':
        out += "\\f";
        break;
      case '\n':
        out += "\\n";
        break;
      case '\r':
        out += "\\r";
        break;
      case '\t':
        out += "\\t";
        break;
      default:
        if (ch < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", ch);
          out += buf;
        } else {
          out.push_back(static_cast<char>(ch));
        }
    }
  }
  return out;
}

std::string format_finite(double value) {
  if (!std::isfinite(value)) {
    fail("attempted to emit a non-finite JSON number");
  }
  std::ostringstream oss;
  oss.setf(std::ios::fmtflags(0), std::ios::floatfield);
  oss << std::setprecision(17) << value;
  return oss.str();
}

bool is_sha256_hex(const std::string& value) {
  if (value.size() != 64) {
    return false;
  }
  for (char ch : value) {
    const bool ok = (ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'f');
    if (!ok) {
      return false;
    }
  }
  return true;
}

std::vector<std::uint8_t> read_file_bytes(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    fail("unable to open file: " + path);
  }
  in.seekg(0, std::ios::end);
  const std::streamoff size = in.tellg();
  if (size < 0) {
    fail("unable to size file: " + path);
  }
  in.seekg(0, std::ios::beg);
  std::vector<std::uint8_t> bytes(static_cast<std::size_t>(size));
  if (size > 0) {
    in.read(reinterpret_cast<char*>(bytes.data()), size);
    if (!in) {
      fail("unable to read file: " + path);
    }
  }
  return bytes;
}

InputPack load_input_pack(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    fail("unable to open input pack: " + path);
  }
  char magic[8];
  in.read(magic, 8);
  if (!in || std::memcmp(magic, "RKNNIN01", 8) != 0) {
    fail("input pack magic mismatch (expected RKNNIN01)");
  }
  InputPack pack;
  in.read(reinterpret_cast<char*>(&pack.n_rows), sizeof(pack.n_rows));
  in.read(reinterpret_cast<char*>(&pack.height), sizeof(pack.height));
  in.read(reinterpret_cast<char*>(&pack.width), sizeof(pack.width));
  in.read(reinterpret_cast<char*>(&pack.channels), sizeof(pack.channels));
  if (!in) {
    fail("input pack header is truncated");
  }
  if (pack.n_rows == 0 || pack.height == 0 || pack.width == 0 || pack.channels != 3) {
    fail("input pack dimensions are invalid");
  }
  const std::uint64_t elems =
      pack.n_rows * pack.height * pack.width * pack.channels;
  if (elems / pack.n_rows / pack.height / pack.width != pack.channels) {
    fail("input pack dimension overflow");
  }
  pack.data.resize(static_cast<std::size_t>(elems));
  in.read(reinterpret_cast<char*>(pack.data.data()),
          static_cast<std::streamsize>(elems * sizeof(float)));
  if (!in) {
    fail("input pack payload is truncated");
  }
  char extra = 0;
  in.read(&extra, 1);
  if (in && !in.eof()) {
    fail("input pack has trailing bytes");
  }
  return pack;
}

std::vector<RowMeta> load_rows_tsv(const std::string& path, std::uint64_t expected_count) {
  std::ifstream in(path);
  if (!in) {
    fail("unable to open rows file: " + path);
  }
  std::vector<RowMeta> rows;
  std::string line;
  int line_no = 0;
  while (std::getline(in, line)) {
    ++line_no;
    if (line.empty()) {
      fail("rows file contains an empty line at " + std::to_string(line_no));
    }
    if (!line.empty() && line.back() == '\r') {
      line.pop_back();
    }
    if (line_no == 1 && (line == "index\timage_sha256" || line.rfind("index\t", 0) == 0)) {
      // optional header
      if (line == "index\timage_sha256") {
        continue;
      }
    }
    const auto tab = line.find('\t');
    if (tab == std::string::npos) {
      fail("rows file line " + std::to_string(line_no) + " is not TSV index\\timage_sha256");
    }
    const std::string index_text = line.substr(0, tab);
    const std::string digest = line.substr(tab + 1);
    if (digest.find('\t') != std::string::npos) {
      fail("rows file line " + std::to_string(line_no) + " has extra columns");
    }
    char* end = nullptr;
    const long index = std::strtol(index_text.c_str(), &end, 10);
    if (end == index_text.c_str() || *end != '\0' || index < 0) {
      fail("rows file line " + std::to_string(line_no) + " has a non-integer index");
    }
    if (!is_sha256_hex(digest)) {
      fail("rows file line " + std::to_string(line_no) + " has a non-sha256 digest");
    }
    const int expected_index = static_cast<int>(rows.size());
    if (static_cast<int>(index) != expected_index) {
      fail("rows file indices must be sequential starting at 0");
    }
    rows.push_back(RowMeta{expected_index, digest});
  }
  if (static_cast<std::uint64_t>(rows.size()) != expected_count) {
    fail("rows file count does not match input pack n_rows");
  }
  return rows;
}

Options parse_args(int argc, char** argv) {
  Options opt;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto need = [&](const char* name) -> std::string {
      if (i + 1 >= argc) {
        fail(std::string("missing value for ") + name);
      }
      return argv[++i];
    };
    if (arg == "--model") {
      opt.model_path = need("--model");
    } else if (arg == "--input-pack") {
      opt.input_pack_path = need("--input-pack");
    } else if (arg == "--rows") {
      opt.rows_path = need("--rows");
    } else if (arg == "--plan-id") {
      opt.plan_id = need("--plan-id");
    } else if (arg == "--runtime-artifact-sha256") {
      opt.runtime_artifact_sha256 = need("--runtime-artifact-sha256");
    } else if (arg == "--target") {
      opt.target = need("--target");
    } else if (arg == "--runtime-name") {
      opt.runtime_name = need("--runtime-name");
    } else if (arg == "--runtime-version") {
      opt.runtime_version = need("--runtime-version");
    } else if (arg == "--warmup") {
      opt.warmup = std::stoi(need("--warmup"));
    } else if (arg == "--sustained-seconds") {
      opt.sustained_seconds = std::stod(need("--sustained-seconds"));
    } else if (arg == "--telemetry-out") {
      opt.telemetry_path = need("--telemetry-out");
    } else if (arg == "--help" || arg == "-h") {
      std::cerr
          << "Usage: rknn_benchmark --model PATH --input-pack PATH --rows PATH \\\n"
          << "  --plan-id ID --runtime-artifact-sha256 HEX --target ID \\\n"
          << "  --runtime-name ID --runtime-version ID [--warmup N] \\\n"
          << "  [--sustained-seconds S] [--telemetry-out PATH]\n"
          << "Stdout: hardware validation JSONL only.\n"
          << "Stderr: diagnostics and optional stability summary.\n";
      std::exit(0);
    } else {
      fail("unknown argument: " + arg);
    }
  }
  if (opt.model_path.empty() || opt.input_pack_path.empty() || opt.rows_path.empty() ||
      opt.plan_id.empty() || opt.runtime_artifact_sha256.empty() || opt.target.empty() ||
      opt.runtime_name.empty() || opt.runtime_version.empty()) {
    fail("required arguments: --model --input-pack --rows --plan-id "
         "--runtime-artifact-sha256 --target --runtime-name --runtime-version");
  }
  if (!is_sha256_hex(opt.runtime_artifact_sha256)) {
    fail("--runtime-artifact-sha256 must be lowercase 64-hex");
  }
  if (opt.warmup < 0) {
    fail("--warmup must be >= 0");
  }
  if (opt.sustained_seconds < 0.0 || !std::isfinite(opt.sustained_seconds)) {
    fail("--sustained-seconds must be finite and >= 0");
  }
  return opt;
}

class RknnContext {
 public:
  RknnContext() = default;
  RknnContext(const RknnContext&) = delete;
  RknnContext& operator=(const RknnContext&) = delete;

  void init_from_file(const std::string& path) {
    auto bytes = read_file_bytes(path);
    if (bytes.empty()) {
      fail("model file is empty: " + path);
    }
    const int rc = rknn_init(&ctx_, bytes.data(), bytes.size(), 0, nullptr);
    require_rknn(rc, "rknn_init");
    alive_ = true;
  }

  ~RknnContext() { reset(); }

  void reset() {
    if (alive_) {
      rknn_destroy(ctx_);
      alive_ = false;
      ctx_ = 0;
    }
  }

  rknn_context get() const { return ctx_; }

 private:
  rknn_context ctx_ = 0;
  bool alive_ = false;
};

void validate_tensor_attrs(rknn_context ctx, std::uint64_t height, std::uint64_t width,
                           std::uint64_t channels) {
  rknn_input_output_num io_num{};
  require_rknn(rknn_query(ctx, RKNN_QUERY_IN_OUT_NUM, &io_num, sizeof(io_num)),
               "rknn_query(IN_OUT_NUM)");
  if (io_num.n_input != 1 || io_num.n_output != 1) {
    fail("model must expose exactly one input and one output");
  }

  rknn_tensor_attr input_attr{};
  input_attr.index = 0;
  require_rknn(rknn_query(ctx, RKNN_QUERY_INPUT_ATTR, &input_attr, sizeof(input_attr)),
               "rknn_query(INPUT_ATTR)");
  rknn_tensor_attr output_attr{};
  output_attr.index = 0;
  require_rknn(rknn_query(ctx, RKNN_QUERY_OUTPUT_ATTR, &output_attr, sizeof(output_attr)),
               "rknn_query(OUTPUT_ATTR)");

  if (input_attr.n_dims < 3) {
    fail("input tensor rank is too small");
  }

  // Accept NHWC [1,H,W,C] or [H,W,C]
  bool nhwc_ok = false;
  if (input_attr.n_dims == 4 && input_attr.dims[1] == height &&
      input_attr.dims[2] == width && input_attr.dims[3] == channels) {
    nhwc_ok = true;
  } else if (input_attr.n_dims == 3 && input_attr.dims[0] == height &&
             input_attr.dims[1] == width && input_attr.dims[2] == channels) {
    nhwc_ok = true;
  }
  if (!nhwc_ok) {
    std::ostringstream oss;
    oss << "input tensor dims do not match pack NHWC "
        << height << "x" << width << "x" << channels << " (n_dims=" << input_attr.n_dims
        << ")";
    fail(oss.str());
  }

  std::uint32_t out_elems = 1;
  for (std::uint32_t i = 0; i < output_attr.n_dims; ++i) {
    out_elems *= output_attr.dims[i];
  }
  if (out_elems != 1) {
    fail("output tensor must be a scalar (single element)");
  }
}

float run_one(rknn_context ctx, float* nhwc, std::size_t nbytes, double* inference_ms) {
  rknn_input input{};
  input.index = 0;
  input.buf = nhwc;
  input.size = nbytes;
  input.pass_through = 0;
  input.type = RKNN_TENSOR_FLOAT32;
  input.fmt = RKNN_TENSOR_NHWC;
  require_rknn(rknn_inputs_set(ctx, 1, &input), "rknn_inputs_set");

  const auto t0 = std::chrono::steady_clock::now();
  require_rknn(rknn_run(ctx, nullptr), "rknn_run");
  const auto t1 = std::chrono::steady_clock::now();

  rknn_output output{};
  output.want_float = 1;
  output.is_prealloc = 0;
  require_rknn(rknn_outputs_get(ctx, 1, &output, nullptr), "rknn_outputs_get");
  if (output.buf == nullptr || output.size < sizeof(float)) {
    rknn_outputs_release(ctx, 1, &output);
    fail("rknn output buffer is empty");
  }
  const float logit = *reinterpret_cast<float*>(output.buf);
  require_rknn(rknn_outputs_release(ctx, 1, &output), "rknn_outputs_release");
  if (!std::isfinite(logit)) {
    fail("model produced a non-finite logit");
  }
  const double ms =
      std::chrono::duration<double, std::milli>(t1 - t0).count();
  if (!(ms > 0.0) || !std::isfinite(ms)) {
    fail("measured inference_ms must be positive and finite");
  }
  *inference_ms = ms;
  return logit;
}

}  // namespace

int main(int argc, char** argv) {
  const Options opt = parse_args(argc, argv);
  const InputPack pack = load_input_pack(opt.input_pack_path);
  const std::vector<RowMeta> rows = load_rows_tsv(opt.rows_path, pack.n_rows);
  const std::size_t row_floats =
      static_cast<std::size_t>(pack.height * pack.width * pack.channels);
  const std::size_t row_bytes = row_floats * sizeof(float);

  RknnContext rknn;
  rknn.init_from_file(opt.model_path);
  validate_tensor_attrs(rknn.get(), pack.height, pack.width, pack.channels);

  if (opt.warmup > 0) {
    std::cerr << "diag: warmup_begin count=" << opt.warmup << std::endl;
    for (int i = 0; i < opt.warmup; ++i) {
      double ignored = 0.0;
      (void)run_one(rknn.get(), pack.data.data(), row_bytes, &ignored);
    }
    std::cerr << "diag: warmup_end" << std::endl;
  }

  std::cout << "{\"record_type\":\"run\",\"schema_version\":1,\"plan_id\":\""
            << json_escape(opt.plan_id) << "\",\"runtime_artifact_sha256\":\""
            << json_escape(opt.runtime_artifact_sha256) << "\",\"target\":\""
            << json_escape(opt.target) << "\",\"runtime_name\":\""
            << json_escape(opt.runtime_name) << "\",\"runtime_version\":\""
            << json_escape(opt.runtime_version) << "\"}\n";

  std::vector<double> latencies;
  latencies.reserve(static_cast<std::size_t>(pack.n_rows));

  for (std::uint64_t i = 0; i < pack.n_rows; ++i) {
    float* row_ptr = pack.data.data() + static_cast<std::size_t>(i) * row_floats;
    double inference_ms = 0.0;
    const float logit = run_one(rknn.get(), row_ptr, row_bytes, &inference_ms);
    latencies.push_back(inference_ms);
    const RowMeta& meta = rows[static_cast<std::size_t>(i)];
    std::cout << "{\"record_type\":\"observation\",\"index\":" << meta.index
              << ",\"image_sha256\":\"" << json_escape(meta.image_sha256)
              << "\",\"logit\":" << format_finite(static_cast<double>(logit))
              << ",\"inference_ms\":" << format_finite(inference_ms) << "}\n";
  }
  std::cout.flush();

  try {
    const auto summary = rk3588_rknn::summarize_latencies_ms(latencies);
    std::cerr << "stability_summary: min_ms=" << summary.min_ms
              << " mean_ms=" << summary.mean_ms << " p50_ms=" << summary.p50_ms
              << " p95_ms=" << summary.p95_ms << " p99_ms=" << summary.p99_ms
              << " max_ms=" << summary.max_ms << std::endl;
  } catch (const std::exception& ex) {
    std::cerr << "diag: stability_summary_failed " << ex.what() << std::endl;
  }

  if (opt.sustained_seconds > 0.0) {
    std::cerr << "diag: sustained_begin seconds=" << opt.sustained_seconds << std::endl;
    std::ofstream telemetry;
    if (!opt.telemetry_path.empty()) {
      telemetry.open(opt.telemetry_path);
      if (!telemetry) {
        fail("unable to open telemetry output: " + opt.telemetry_path);
      }
      telemetry << "elapsed_s\tinference_ms\trow_index\n";
    }
    const auto start = std::chrono::steady_clock::now();
    std::uint64_t step = 0;
    std::vector<double> sustained;
    while (true) {
      const auto now = std::chrono::steady_clock::now();
      const double elapsed =
          std::chrono::duration<double>(now - start).count();
      if (elapsed >= opt.sustained_seconds) {
        break;
      }
      const std::uint64_t row = step % pack.n_rows;
      float* row_ptr = pack.data.data() + static_cast<std::size_t>(row) * row_floats;
      double inference_ms = 0.0;
      (void)run_one(rknn.get(), row_ptr, row_bytes, &inference_ms);
      sustained.push_back(inference_ms);
      if (telemetry) {
        telemetry << elapsed << '\t' << inference_ms << '\t' << row << '\n';
      }
      ++step;
    }
    if (!sustained.empty()) {
      const auto summary = rk3588_rknn::summarize_latencies_ms(sustained);
      std::cerr << "stability_summary_sustained: samples=" << sustained.size()
                << " min_ms=" << summary.min_ms << " mean_ms=" << summary.mean_ms
                << " p50_ms=" << summary.p50_ms << " p95_ms=" << summary.p95_ms
                << " p99_ms=" << summary.p99_ms << " max_ms=" << summary.max_ms
                << std::endl;
    }
    std::cerr << "diag: sustained_end" << std::endl;
  }

  return 0;
}
