#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <vector>
#include <fstream>
#include <iostream>
#include <cuda_runtime.h>
#include <cufft.h>

#define BLOCK_SIZE 256
#define PI 3.14159265358979323846f

#define CUDA_CHECK(call)                                      \
do {                                                          \
    cudaError_t err = call;                                   \
    if (err != cudaSuccess) {                                 \
        fprintf(stderr, "CUDA: %s\n",                         \
                cudaGetErrorString(err));                     \
        exit(EXIT_FAILURE);                                   \
    }                                                         \
} while (0)

#define CUFFT_CHECK(call)                                     \
do {                                                          \
    cufftResult err = call;                                   \
    if (err != CUFFT_SUCCESS) {                               \
        fprintf(stderr, "cuFFT error: %d\n", err);            \
        exit(EXIT_FAILURE);                                   \
    }                                                         \
} while (0)

// windowing function
__device__ float window_value(int i, int n, int window_type){
    float x = 2.0f * PI * i / (float)(n - 1);

    switch (window_type)
    {
        case 1: // hann
            return 0.5f - 0.5f * cosf(x);
        case 2: // hamming
            return 0.54f - 0.46f * cosf(x);
        case 3: // blackman
            return 0.42f - 0.5f * cosf(x) + 0.08f * cosf(2.0f * x);
        default: // rectangular
            return 1.0f;
    }
}

// apply window
__global__ void apply_window(cufftComplex* data, int n, int window_type){
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    // making sure it's not out of range
    if (i < n)
    {
        // running the window func here
        float w = window_value(i, n, window_type);

        data[i].x *= w;
        data[i].y *= w;
    }
}

// calculate the spectrum
__global__ void calculate_spectrum(cufftComplex* fft_data, float* spectrum, int n, float sample_rate, float window_sum){
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    // removing the unnecessary spectrum
    int spectrum_size = n / 2 + 1;

    if (i < spectrum_size)
    {
        float real = fft_data[i].x;
        float imag = fft_data[i].y;
        float magnitude = sqrtf(real * real + imag * imag);
        float scale = 2.0f / window_sum;

        if (i == 0 || i == n / 2)
            scale = 1.0f / window_sum;
        magnitude *= scale;
        spectrum[i] = 20.0f * log10f(fmaxf(magnitude, 1.0e-12f));
    }
}

// window sum to renormalize
float calculate_window_sum(int n, int type){
    double sum = 0.0;
    for (int i = 0; i < n; i++){
        float x = 2.0f * PI * i / (float)(n - 1);
        float w = 1.0f;

        switch (type)
        {
            case 1:
                w = 0.5f - 0.5f * cosf(x);
                break;

            case 2:
                w = 0.54f - 0.46f * cosf(x);
                break;

            case 3:
                w = 0.42f
                  - 0.5f * cosf(x)
                  + 0.08f * cosf(2.0f * x);
                break;
        }
        sum += w;
    }

    return (float)sum;
}

// main func
int main(int argc, char** argv){
    if (argc != 6){
        printf(
            "Usage: spectrum_analyzer "
            "input.bin output.csv N sample_rate window\n"
        );
        return EXIT_FAILURE;
    }

    const char* input_file = argv[1];
    const char* output_file = argv[2];

    int N = atoi(argv[3]);
    float sample_rate = atof(argv[4]);

    const char* window_name = argv[5];

    int window_type = 0;
    if (!strcmp(window_name, "hann"))
        window_type = 1;
    else if (!strcmp(window_name, "hamming"))
        window_type = 2;
    else if (!strcmp(window_name, "blackman"))
        window_type = 3;
    else if (strcmp(window_name, "rectangular") != 0)
    {
        printf("Unknown window function\n");
        return EXIT_FAILURE;
    }

    if (N < 2 || (N & (N - 1)) != 0 || !std::isfinite(sample_rate) || sample_rate <= 0)
    {
        printf("Invalid input config\n");
        return EXIT_FAILURE;
    }

    // info to print on terminal
    printf("CUDA Spectrum Analyzer\n");
    printf("FFT Size: %d\n", N);
    printf("Sample Rate: %.2f Hz\n", sample_rate);
    printf("Window: %s\n", window_name);

    // starting cuda
    int device_count = 0;

    CUDA_CHECK(cudaGetDeviceCount(&device_count));
    if (device_count == 0)
    {
        printf("No GPU detected\n");
        return EXIT_FAILURE;
    }

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("GPU: %s\n", prop.name);

    // read inputs
    std::vector<cufftComplex> host_data(N);
    std::ifstream input(input_file, std::ios::binary);

    if (!input){
        printf("Couldn't open input file\n");
        return EXIT_FAILURE;
    }
    input.read(
        reinterpret_cast<char*>(host_data.data()),
        sizeof(cufftComplex) * N
    );
    if (input.gcount() !=static_cast<std::streamsize>(sizeof(cufftComplex) * N)){
        printf("Input doesn't have enough samples\n");
        return EXIT_FAILURE;
    }
    input.close();

    // gpu allocation
    cufftComplex* device_data = nullptr;
    float* device_spectrum = nullptr;

    int spectrum_size = N / 2 + 1;

    CUDA_CHECK(cudaMalloc(
        &device_data,
        sizeof(cufftComplex) * N
    ));

    CUDA_CHECK(cudaMalloc(
        &device_spectrum,
        sizeof(float) * spectrum_size
    ));

    CUDA_CHECK(cudaMemcpy(
        device_data,
        host_data.data(),
        sizeof(cufftComplex) * N,
        cudaMemcpyHostToDevice
    ));

    // cufft plan
    cufftHandle plan;

    CUFFT_CHECK(cufftPlan1d(
        &plan,
        N,
        CUFFT_C2C,
        1
    ));

    //apply windowing
    int blocks = (N + BLOCK_SIZE - 1) / BLOCK_SIZE;
    apply_window<<<blocks, BLOCK_SIZE>>>(device_data, N, window_type);

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    float window_sum = calculate_window_sum(N, window_type);

    // running the fft
    cudaEvent_t start, stop;

    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start));
    CUFFT_CHECK(cufftExecC2C(plan, device_data, device_data, CUFFT_FORWARD));

    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float fft_ms = 0.0f;

    CUDA_CHECK(cudaEventElapsedTime(&fft_ms, start, stop));

    // calculating spectrum
    int spectrum_blocks = (spectrum_size + BLOCK_SIZE - 1) / BLOCK_SIZE;

    calculate_spectrum<<<spectrum_blocks, BLOCK_SIZE>>>(device_data, device_spectrum, N, sample_rate, window_sum);

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    // copy results
    std::vector<float> host_spectrum(spectrum_size);

    CUDA_CHECK(cudaMemcpy(host_spectrum.data(), device_spectrum, sizeof(float) * spectrum_size, cudaMemcpyDeviceToHost));

    // export to csv
    std::ofstream output(output_file);

    if (!output){
        printf("Couldn't make output file\n");
        return EXIT_FAILURE;
    }
    output << "Frequency_Hz,Amplitude_dBFS\n";
    for (int i = 0; i < spectrum_size; i++){
        float frequency = (float)i * sample_rate / (float)N;
        output << frequency << "," << host_spectrum[i] << "\n";
    }

    output.close();

    // results in terminal
    printf("\nFFT completed successfully.\n");
    printf("GPU FFT time: %.6f ms\n", fft_ms);
    printf("Frequency resolution: %.6f Hz\n",
           sample_rate / N);

    printf("Spectrum: %s\n", output_file);

    // end
    cufftDestroy(plan);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(device_data);
    cudaFree(device_spectrum);
    return EXIT_SUCCESS;
}
