/* Throwaway probe: can the published Kokoro graph render audio on strict CUDA? */
#define _POSIX_C_SOURCE 200809L
#include <dlfcn.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include "ort.h"

static const OrtApi *api;

static void fail(const char *message) {
    fprintf(stderr, "%s\n", message);
    exit(EXIT_FAILURE);
}

static void check(OrtStatus *status) {
    if (status) fail(api->GetErrorMessage(status));
}

static double now(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts)) fail("clock_gettime failed");
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static void le(FILE *file, uint32_t value, int bytes) {
    for (int i = 0; i < bytes; ++i) fputc((value >> (8 * i)) & 255, file);
}

static void wav(const char *path, const float *samples, uint32_t n) {
    FILE *f = fopen(path, "wb");
    if (!f) fail("cannot open WAV output");
    fputs("RIFF", f); le(f, 36 + 2 * n, 4);
    fputs("WAVEfmt ", f); le(f, 16, 4); le(f, 1, 2); le(f, 1, 2);
    le(f, 24000, 4); le(f, 48000, 4); le(f, 2, 2); le(f, 16, 2);
    fputs("data", f); le(f, 2 * n, 4);
    for (uint32_t i = 0; i < n; ++i)
        le(f, (uint32_t)(int32_t)lrintf(fmaxf(-1, fminf(1, samples[i])) * 32767), 2);
    if (ferror(f) || fclose(f)) fail("WAV write failed");
}

int main(int argc, char **argv) {
    if (argc < 7 || argc > 516)
        fail("usage: probe libonnxruntime.so model.onnx voice.bin output.wav speed token-id...");

    char *end;
    float speed = strtof(argv[5], &end);
    if (*end || end == argv[5] || !isfinite(speed) || speed <= 0) fail("invalid speed");
    int n = argc - 6;
    int64_t ids[512] = {0};
    for (int i = 0; i < n; ++i) {
        long id = strtol(argv[i + 6], &end, 10);
        if (*end || end == argv[i + 6] || id <= 0 || id >= 178) fail("invalid token id");
        ids[i + 1] = id;
    }

    float style[256];
    FILE *voice = fopen(argv[3], "rb");
    // Match KPipeline's pack[len(phonemes) - 1] for a 510-row voice.
    if (!voice || fseek(voice, (n - 1) * sizeof(style), SEEK_SET) ||
        fread(style, sizeof(style), 1, voice) != 1) fail("invalid voice pack");
    fclose(voice);

    void *lib = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!lib) fail(dlerror());
    const OrtApiBase *(*base)(void) = (const OrtApiBase *(*)(void))dlsym(lib, "OrtGetApiBase");
    if (!base) fail(dlerror());
    api = base()->GetApi(ORT_API_VERSION);
    if (!api) fail("ORT C API version unavailable");
    fprintf(stderr, "ORT %s, CUDA device 0, CPU EP fallback disabled\n", base()->GetVersionString());

    OrtEnv *env;
    OrtSessionOptions *options;
    OrtCUDAProviderOptionsV2 *cuda;
    OrtSession *session;
    OrtMemoryInfo *memory;
    OrtAllocator *allocator;
    OrtValue *input[3], *output = NULL;
    check(api->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "kokoro-spike", &env));
    check(api->CreateSessionOptions(&options));
    check(api->SetIntraOpNumThreads(options, 1));
    check(api->AddSessionConfigEntry(options, "session.disable_cpu_ep_fallback", "1"));
    check(api->CreateCUDAProviderOptions(&cuda));
    // Arena only: CUDA context, CUDA libraries and driver allocations are additional.
    const char *keys[] = {"device_id", "gpu_mem_limit", "arena_extend_strategy", "cudnn_conv_algo_search", "cudnn_conv_use_max_workspace"};
    const char *values[] = {"0", "1073741824", "kSameAsRequested", "HEURISTIC", "0"};
    check(api->UpdateCUDAProviderOptions(cuda, keys, values, 5));
    check(api->SessionOptionsAppendExecutionProvider_CUDA_V2(options, cuda));
    api->ReleaseCUDAProviderOptions(cuda);

    double started = now();
    check(api->CreateSession(env, argv[2], options, &session));
    fprintf(stderr, "session %.3f s, %d phoneme tokens, speed %g\n", now() - started, n, speed);
    check(api->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &memory));
    check(api->GetAllocatorWithDefaultOptions(&allocator));
    char *output_name;
    check(api->SessionGetOutputName(session, 0, allocator, &output_name));
    const char *outputs[] = {output_name};
    const char *inputs[] = {"input_ids", "style", "speed"};
    const int64_t id_shape[] = {1, n + 2}, style_shape[] = {1, 256}, speed_shape[] = {1};
    check(api->CreateTensorWithDataAsOrtValue(memory, ids, (n + 2) * sizeof(*ids),
          id_shape, 2, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, &input[0]));
    check(api->CreateTensorWithDataAsOrtValue(memory, style, sizeof(style),
          style_shape, 2, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &input[1]));
    check(api->CreateTensorWithDataAsOrtValue(memory, &speed, sizeof(speed),
          speed_shape, 1, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &input[2]));
    for (int i = 0; i < 4; ++i) {
        started = now();
        check(api->Run(session, NULL, inputs, (const OrtValue *const *)input, 3, outputs, 1, &output));
        fprintf(stderr, "inference %d %.3f s\n", i, now() - started);
        if (i != 3) {
            api->ReleaseValue(output);
            output = NULL;
        }
    }
    OrtTensorTypeAndShapeInfo *shape;
    ONNXTensorElementDataType type;
    size_t count;
    void *bytes;
    check(api->GetTensorTypeAndShape(output, &shape));
    check(api->GetTensorElementType(shape, &type));
    check(api->GetTensorShapeElementCount(shape, &count));
    if (type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT || !count || count > (UINT32_MAX - 36) / 2)
        fail("unexpected audio tensor");
    check(api->GetTensorMutableData(output, &bytes));
    const float *samples = bytes;
    double sumsq = 0;
    float peak = 0;
    for (size_t i = 0; i < count; ++i) {
        if (!isfinite(samples[i])) fail("nonfinite audio");
        peak = fmaxf(peak, fabsf(samples[i]));
        sumsq += (double)samples[i] * samples[i];
    }
    if (peak < 0.001f) fail("silent audio");
    fprintf(stderr, "%zu samples, %.3f s audio, peak %.4f, RMS %.4f\n",
            count, (double)count / 24000, peak, sqrt(sumsq / count));
    wav(argv[4], samples, (uint32_t)count);
    api->ReleaseTensorTypeAndShapeInfo(shape);
    check(api->AllocatorFree(allocator, output_name));
    api->ReleaseValue(output);
    for (int i = 0; i < 3; ++i) api->ReleaseValue(input[i]);
    api->ReleaseMemoryInfo(memory);
    api->ReleaseSession(session);
    api->ReleaseSessionOptions(options);
    api->ReleaseEnv(env);
}
