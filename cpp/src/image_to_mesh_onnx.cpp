// image_to_mesh_onnx: TripoSR's density and color grids for one prepared picture, through ONNX Runtime's
// CUDA provider. No Python, no PyTorch.
//
//   image_to_mesh_onnx --models <dir> --input <rgb.bin> --out <prefix> [--grid 256] [--tf32 0|1]
//                      [--cuda-dir <dir>]...
//
// --input: 1 x 512 x 512 x 3 float32, 0..1, as export/prepare_image.py writes it.
// Writes <prefix>_density.bin (grid^3 float32) and <prefix>_color.bin (grid^3 x 3 float32, 0..1),
// x slowest and z fastest, over (-radius, radius) from <models>/model.json.
// --cuda-dir: folders holding CUDA 13's and cuDNN 9's DLLs, put first on PATH before the CUDA provider
// loads. Without it they must already be on PATH.
#define NOMINMAX
#include <windows.h>

#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
using Clock = std::chrono::steady_clock;

double secondsSince(Clock::time_point t0)
{
    return std::chrono::duration<double>(Clock::now() - t0).count();
}

std::wstring widen(const std::string& s)
{
    if (s.empty())
        return std::wstring();
    int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), int(s.size()), nullptr, 0);
    std::wstring w(size_t(n), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), int(s.size()), w.data(), n);
    return w;
}

std::vector<float> readFloats(const std::string& path, size_t count)
{
    std::vector<float> v(count);
    std::ifstream f(widen(path), std::ios::binary);
    f.read(reinterpret_cast<char*>(v.data()), std::streamsize(count * sizeof(float)));
    if (size_t(f.gcount()) != count * sizeof(float))
        throw std::runtime_error("expected " + std::to_string(count) + " floats in " + path);
    return v;
}

void writeFloats(const std::string& path, const std::vector<float>& v)
{
    std::ofstream f(widen(path), std::ios::binary);
    f.write(reinterpret_cast<const char*>(v.data()), std::streamsize(v.size() * sizeof(float)));
    if (!f)
        throw std::runtime_error("could not write " + path);
}

// The one number the program needs from model.json, without a JSON library.
float readRadius(const std::string& modelsDir)
{
    std::ifstream f(widen(modelsDir + "\\model.json"));
    std::stringstream ss;
    ss << f.rdbuf();
    const std::string text = ss.str();
    const size_t at = text.find("\"radius\"");
    if (at == std::string::npos)
        throw std::runtime_error("no \"radius\" in " + modelsDir + "\\model.json");
    return std::stof(text.substr(text.find(':', at) + 1));
}

void prependToPath(const std::vector<std::string>& dirs)
{
    if (dirs.empty())
        return;
    std::wstring path;
    for (const auto& d : dirs)
        path += widen(d) + L";";
    DWORD n = GetEnvironmentVariableW(L"PATH", nullptr, 0);
    std::wstring old(n, L'\0');
    GetEnvironmentVariableW(L"PATH", old.data(), n);
    SetEnvironmentVariableW(L"PATH", (path + old.c_str()).c_str());
}

Ort::SessionOptions cudaOptions(bool tf32)
{
    Ort::SessionOptions so;
    const OrtApi& api = Ort::GetApi();
    OrtCUDAProviderOptionsV2* cuda = nullptr;
    Ort::ThrowOnError(api.CreateCUDAProviderOptions(&cuda));
    const char* keys[] = {"device_id", "use_tf32"};
    const char* values[] = {"0", tf32 ? "1" : "0"};
    Ort::ThrowOnError(api.UpdateCUDAProviderOptions(cuda, keys, values, 2));
    so.AppendExecutionProvider_CUDA_V2(*cuda);
    api.ReleaseCUDAProviderOptions(cuda);
    return so;
}

struct Args
{
    std::string models, input, out;
    int grid = 256;
    bool tf32 = true;
    std::vector<std::string> cudaDirs;
};

Args parse(int argc, char** argv)
{
    Args a;
    for (int i = 1; i < argc; ++i)
    {
        const std::string k = argv[i];
        if (i + 1 >= argc)
            throw std::invalid_argument("missing value after " + k);
        const std::string v = argv[++i];
        if (k == "--models") a.models = v;
        else if (k == "--input") a.input = v;
        else if (k == "--out") a.out = v;
        else if (k == "--grid") a.grid = std::stoi(v);
        else if (k == "--tf32") a.tf32 = v != "0";
        else if (k == "--cuda-dir") a.cudaDirs.push_back(v);
        else throw std::invalid_argument("unknown option " + k);
    }
    if (a.models.empty() || a.input.empty() || a.out.empty())
        throw std::invalid_argument("--models, --input and --out are needed");
    if (a.grid < 2)
        throw std::invalid_argument("--grid must be 2 or more");
    return a;
}
}   // namespace

int main(int argc, char** argv)
{
    try
    {
        const Args a = parse(argc, argv);
        const float radius = readRadius(a.models);
        const size_t chunk = 262144;
        const int64_t size = 512;

        auto t0 = Clock::now();
        prependToPath(a.cudaDirs);
        Ort::Env env(ORT_LOGGING_LEVEL_ERROR, "image_to_mesh_onnx");
        Ort::SessionOptions so = cudaOptions(a.tf32);
        Ort::Session encoder(env, widen(a.models + "\\encoder.onnx").c_str(), so);
        Ort::Session query(env, widen(a.models + "\\query.onnx").c_str(), so);
        std::printf("loaded the models in %.2f s\n", secondsSince(t0));

        Ort::MemoryInfo cpu = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        std::vector<float> rgb = readFloats(a.input, size_t(size * size * 3));
        std::array<int64_t, 4> rgbShape{1, size, size, 3};
        Ort::Value rgbIn = Ort::Value::CreateTensor<float>(cpu, rgb.data(), rgb.size(), rgbShape.data(), 4);

        const char* encIn[] = {"rgb"};
        const char* encOut[] = {"triplane"};
        auto te = Clock::now();
        std::vector<Ort::Value> code = encoder.Run(Ort::RunOptions{nullptr}, encIn, &rgbIn, 1, encOut, 1);
        std::printf("encoder: %.2f s\n", secondsSince(te));

        const int N = a.grid;
        std::vector<float> lin(static_cast<size_t>(N));
        for (int i = 0; i < N; ++i)
            lin[size_t(i)] = -radius + 2.0f * radius * float(i) / float(N - 1);
        const size_t total = size_t(N) * N * N;
        std::vector<float> density(total), color(total * 3), pts(chunk * 3);

        const char* qIn[] = {"positions", "triplane"};
        const char* qOut[] = {"density", "color"};
        auto tq = Clock::now();
        for (size_t start = 0; start < total; start += chunk)
        {
            const size_t n = std::min(chunk, total - start);
            for (size_t p = 0; p < n; ++p)
            {
                const size_t idx = start + p;
                pts[3 * p + 0] = lin[idx / (size_t(N) * N)];
                pts[3 * p + 1] = lin[(idx / N) % N];
                pts[3 * p + 2] = lin[idx % N];
            }
            std::array<int64_t, 2> pShape{int64_t(n), 3};
            std::array<Ort::Value, 2> inputs{
                Ort::Value::CreateTensor<float>(cpu, pts.data(), n * 3, pShape.data(), 2),
                std::move(code[0])};
            auto res = query.Run(Ort::RunOptions{nullptr}, qIn, inputs.data(), 2, qOut, 2);
            code[0] = std::move(inputs[1]);
            const float* d = res[0].GetTensorData<float>();
            const float* c = res[1].GetTensorData<float>();
            std::copy(d, d + n, density.begin() + std::ptrdiff_t(start));
            std::copy(c, c + 3 * n, color.begin() + std::ptrdiff_t(3 * start));
        }
        std::printf("density and color on a %d^3 grid: %.2f s\n", N, secondsSince(tq));
        writeFloats(a.out + "_density.bin", density);
        writeFloats(a.out + "_color.bin", color);
        std::printf("wrote %s_density.bin and %s_color.bin (%.2f s in all)\n", a.out.c_str(), a.out.c_str(),
                    secondsSince(t0));
    }
    catch (const Ort::Exception& e)
    {
        std::fprintf(stderr, "ONNX Runtime: %s\n", e.what());
        return 1;
    }
    catch (const std::exception& e)
    {
        std::fprintf(stderr, "error: %s\n\nusage: image_to_mesh_onnx --models <dir> --input <rgb.bin> --out <prefix>"
                             " [--grid 256] [--tf32 0|1] [--cuda-dir <dir>]...\n", e.what());
        return 2;
    }
    return 0;
}
