#include "md5.h"
#include <cuda_runtime.h>
#include <device_launch_parameters.h>

// MD5 轮常量
__constant__ unsigned int cns[] = {
    0xd76aa478, 0xe8c7b756, 0x242070db, 0xc1bdceee,
    0xf57c0faf, 0x4787c62a, 0xa8304613, 0xfd469501,
    0x698098d8, 0x8b44f7af, 0xffff5bb1, 0x895cd7be,
    0x6b901122, 0xfd987193, 0xa679438e, 0x49b40821,
    0xf61e2562, 0xc040b340, 0x265e5a51, 0xe9b6c7aa,
    0xd62f105d, 0x02441453, 0xd8a1e681, 0xe7d3fbc8,
    0x21e1cde6, 0xc33707d6, 0xf4d50d87, 0x455a14ed,
    0xa9e3e905, 0xfcefa3f8, 0x676f02d9, 0x8d2a4c8a,
    0xfffa3942, 0x8771f681, 0x6d9d6122, 0xfde5380c,
    0xa4beea44, 0x4bdecfa9, 0xf6bb4b60, 0xbebfbc70,
    0x289b7ec6, 0xeaa127fa, 0xd4ef3085, 0x04881d05,
    0xd9d4d039, 0xe6db99e5, 0x1fa27cf8, 0xc4ac5665,
    0xf4292244, 0x432aff97, 0xab9423a7, 0xfc93a039,
    0x655b59c3, 0x8f0ccc92, 0xffeff47d, 0x85845dd1,
    0x6fa87e4f, 0xfe2ce6e0, 0xa3014314, 0x4e0811a1,
    0xf7537e82, 0xbd3af235, 0x2ad7d2bb, 0xeb86d391
};

__constant__ int sl[] = {
    7,12,17,22, 7,12,17,22, 7,12,17,22, 7,12,17,22,
    5, 9,14,20, 5, 9,14,20, 5, 9,14,20, 5, 9,14,20,
    4,11,16,23, 4,11,16,23, 4,11,16,23, 4,11,16,23,
    6,10,15,21, 6,10,15,21, 6,10,15,21, 6,10,15,21
};

__constant__ int idxs[] = {
    0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,
    1,6,11,0,5,10,15,4,9,14,3,8,13,2,7,12,
    5,8,11,14,1,4,7,10,13,0,3,6,9,12,15,2,
    0,7,14,5,12,3,10,1,8,15,6,13,4,11,2,9
};

__device__ unsigned int rotl(unsigned int x, int n) {
    return (x << n) | (x >> (32 - n));
}

// 每个线程独立计算一个 MD5 哈希
// input: 扁平化的口令数据, 每个口令最多 64 字节, 以 '\0' 分隔
// lengths: 每个口令的长度
// offset: 每个口令在 input 中的偏移
// hashes: 输出缓冲区, 每 4 个 unsigned int 对应一个口令的 MD5
// n: 口令个数
__global__ void md5_gpu_kernel(
    const char* input,
    const unsigned int* lengths,
    const unsigned int* offsets,
    unsigned int* hashes,
    int n
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    int len = lengths[idx];
    const char* msg = input + offsets[idx];

    // ---- padding + 长度附加 (同 StringProcess) ----
    int bitLen = len * 8;
    int paddingBits = bitLen % 512;
    if (paddingBits > 448) paddingBits = 512 - (paddingBits - 448);
    else if (paddingBits < 448) paddingBits = 448 - paddingBits;
    else if (paddingBits == 448) paddingBits = 512;

    int paddingBytes = paddingBits / 8;
    int paddedLen = len + paddingBytes + 8;
    unsigned char block[64]; // 单块, 假设口令 pad 后 ≤64 字节
    // 对于长口令需要多块, 但键盘猜测的口令通常很短 (<55 字节)

    // 复制原消息
    for (int i = 0; i < len; i++) block[i] = msg[i];
    block[len] = 0x80;
    for (int i = len + 1; i < paddedLen - 8; i++) block[i] = 0;
    // 附加长度 (64-bit, little-endian)
    unsigned long long totalBits = (unsigned long long)len * 8;
    for (int i = 0; i < 8; i++)
        block[paddedLen - 8 + i] = (totalBits >> (i * 8)) & 0xFF;

    int n_blocks = paddedLen / 64;

    // ---- MD5 状态初始化 ----
    unsigned int state[4] = {0x67452301, 0xefcdab89, 0x98badcfe, 0x10325476};

    // 逐块处理
    for (int blk = 0; blk < n_blocks; blk++) {
        unsigned int x[16];
        int base = blk * 64;
        for (int j = 0; j < 16; j++) {
            x[j] = ((unsigned int)block[base + j*4]) |
                   ((unsigned int)block[base + j*4 + 1] << 8) |
                   ((unsigned int)block[base + j*4 + 2] << 16) |
                   ((unsigned int)block[base + j*4 + 3] << 24);
        }

        unsigned int a = state[0], b = state[1], c = state[2], d = state[3];
        unsigned int f, g;

        for (int i = 0; i < 64; i++) {
            if (i < 16) {
                f = (b & c) | ((~b) & d);
                g = i;
            } else if (i < 32) {
                f = (d & b) | ((~d) & c);
                g = (5 * i + 1) % 16;
            } else if (i < 48) {
                f = b ^ c ^ d;
                g = (3 * i + 5) % 16;
            } else {
                f = c ^ (b | (~d));
                g = (7 * i) % 16;
            }

            unsigned int temp = d;
            d = c;
            c = b;
            b = b + rotl(a + f + cns[i] + x[g], sl[i]);
            a = temp;
        }

        state[0] += a;
        state[1] += b;
        state[2] += c;
        state[3] += d;
    }

    // 字节序转换 (小端 -> 大端)
    for (int i = 0; i < 4; i++) {
        unsigned int v = state[i];
        hashes[idx * 4 + i] = ((v & 0xff) << 24) |
                              ((v & 0xff00) << 8) |
                              ((v & 0xff0000) >> 8) |
                              ((v & 0xff000000) >> 24);
    }
}

// CPU wrapper: 批量 GPU MD5 哈希
extern "C" void MD5Hash_GPU_Batch(
    const vector<string>& passwords,
    vector<array<bit32, 4>>& hashes
) {
    int n = (int)passwords.size();
    hashes.resize(n);

    // 1. 扁平化数据
    vector<unsigned int> lengths(n);
    vector<unsigned int> offsets(n);
    string all_pws;
    unsigned int cur_offset = 0;
    for (int i = 0; i < n; i++) {
        offsets[i] = cur_offset;
        lengths[i] = (unsigned int)passwords[i].length();
        all_pws += passwords[i];
        cur_offset += lengths[i];
    }

    // 2. 分配 GPU 内存
    char *d_input;
    unsigned int *d_lengths, *d_offsets, *d_hashes;
    cudaMalloc(&d_input, all_pws.size());
    cudaMalloc(&d_lengths, n * sizeof(unsigned int));
    cudaMalloc(&d_offsets, n * sizeof(unsigned int));
    cudaMalloc(&d_hashes, n * 4 * sizeof(unsigned int));

    // 3. 拷贝到 GPU
    cudaMemcpy(d_input, all_pws.c_str(), all_pws.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_lengths, lengths.data(), n * sizeof(unsigned int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_offsets, offsets.data(), n * sizeof(unsigned int), cudaMemcpyHostToDevice);

    // 4. 启动 kernel
    int blockSize = 256;
    int gridSize = (n + blockSize - 1) / blockSize;
    md5_gpu_kernel<<<gridSize, blockSize>>>(d_input, d_lengths, d_offsets, d_hashes, n);
    cudaDeviceSynchronize();

    // 5. 拷贝回 CPU
    vector<unsigned int> raw_hashes(n * 4);
    cudaMemcpy(raw_hashes.data(), d_hashes, n * 4 * sizeof(unsigned int), cudaMemcpyDeviceToHost);
    for (int i = 0; i < n; i++)
        for (int j = 0; j < 4; j++)
            hashes[i][j] = raw_hashes[i * 4 + j];

    // 6. 释放
    cudaFree(d_input);
    cudaFree(d_lengths);
    cudaFree(d_offsets);
    cudaFree(d_hashes);
}
