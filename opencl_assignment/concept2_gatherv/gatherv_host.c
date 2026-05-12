/*
 * Concept 2: MPI_Gatherv Equivalent using OpenCL
 * ===============================================
 * Host Program
 *
 * - Launches 10 work-items (one per "process")
 * - Pre-selects coordinator randomly
 * - Kernel handles gather via shared global memory
 * - Coordinator computes dot product of gathered data with sparse array
 * - Host displays final dot product
 *
 * Compile:
 *   gcc -o gatherv_host gatherv_host.c -lOpenCL -lm
 *
 * Run:
 *   ./gatherv_host
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef __APPLE__
  #include <OpenCL/opencl.h>
#else
  #include <CL/cl.h>
#endif

/* ---- Constants matching kernel ---- */
#define NUM_PROCESSES      10
#define MIN_SEND           20
#define MAX_SEND           200
#define MAX_GATHER_BUF     (MAX_SEND * NUM_PROCESSES)   /* 2000 */

#define IDX_COORDINATOR    0
#define IDX_SENDCOUNTS     1
#define IDX_DISPLACEMENTS  11
#define IDX_TOTAL_GATHERED 21
#define IDX_GATHER_BUF     22
#define IDX_SPARSE_ARR     2022
#define IDX_DOT_PRODUCT    4022
#define IDX_SEND_OFFSETS   4023
#define IDX_SEND_DATA      4033
#define IDX_READY_FLAG     6033

#define SHARED_MEM_SIZE    6034

/* ---- Utility: read kernel source ---- */
static char* read_kernel_file(const char* filename, size_t* length) {
    FILE* f = fopen(filename, "rb");
    if (!f) { fprintf(stderr, "Cannot open kernel file: %s\n", filename); exit(1); }
    fseek(f, 0, SEEK_END);
    *length = (size_t)ftell(f);
    rewind(f);
    char* src = (char*)malloc(*length + 1);
    if (!src) { fclose(f); fprintf(stderr, "malloc failed\n"); exit(1); }
    fread(src, 1, *length, f);
    src[*length] = '\0';
    fclose(f);
    return src;
}

/* ---- Utility: CL error string ---- */
static const char* cl_err_str(cl_int err) {
    switch(err) {
        case CL_SUCCESS:                return "CL_SUCCESS";
        case CL_DEVICE_NOT_FOUND:       return "CL_DEVICE_NOT_FOUND";
        case CL_BUILD_PROGRAM_FAILURE:  return "CL_BUILD_PROGRAM_FAILURE";
        case CL_INVALID_KERNEL_ARGS:    return "CL_INVALID_KERNEL_ARGS";
        default: return "UNKNOWN_ERROR";
    }
}

#define CHECK_CL(err, msg) \
    if ((err) != CL_SUCCESS) { \
        fprintf(stderr, "[CL ERROR] %s: %s (code %d)\n", (msg), cl_err_str(err), (int)(err)); \
        exit(1); \
    }

int main(void) {
    srand((unsigned)time(NULL));

    printf("===========================================\n");
    printf("  Concept 2: MPI_Gatherv via OpenCL\n");
    printf("  Processes (work-items): %d\n", NUM_PROCESSES);
    printf("===========================================\n\n");

    /* ---- 1. Pick coordinator randomly ---- */
    int coordinator = rand() % NUM_PROCESSES;
    printf("[Host] Randomly selected coordinator: Process %d\n", coordinator);

    /* ---- 2. Setup OpenCL ---- */
    cl_platform_id platform;
    cl_device_id   device;
    cl_int         err;

    err = clGetPlatformIDs(1, &platform, NULL);
    CHECK_CL(err, "clGetPlatformIDs");

    err = clGetDeviceIDs(platform, CL_DEVICE_TYPE_CPU, 1, &device, NULL);
    if (err != CL_SUCCESS) {
        fprintf(stderr, "[Host] CPU device not found, falling back to ANY device\n");
        err = clGetDeviceIDs(platform, CL_DEVICE_TYPE_ALL, 1, &device, NULL);
        CHECK_CL(err, "clGetDeviceIDs (fallback)");
    }

    char dev_name[256];
    clGetDeviceInfo(device, CL_DEVICE_NAME, sizeof(dev_name), dev_name, NULL);
    printf("[Host] Using device: %s\n\n", dev_name);

    cl_context context = clCreateContext(NULL, 1, &device, NULL, NULL, &err);
    CHECK_CL(err, "clCreateContext");

    cl_command_queue queue = clCreateCommandQueue(context, device, 0, &err);
    CHECK_CL(err, "clCreateCommandQueue");

    /* ---- 3. Build kernel ---- */
    size_t src_len;
    char*  src = read_kernel_file("gatherv_kernel.cl", &src_len);

    cl_program program = clCreateProgramWithSource(context, 1, (const char**)&src, &src_len, &err);
    CHECK_CL(err, "clCreateProgramWithSource");
    free(src);

    err = clBuildProgram(program, 1, &device, NULL, NULL, NULL);
    if (err != CL_SUCCESS) {
        size_t log_size;
        clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, 0, NULL, &log_size);
        char* log = (char*)malloc(log_size);
        clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, log_size, log, NULL);
        fprintf(stderr, "Build log:\n%s\n", log);
        free(log);
        exit(1);
    }

    cl_kernel kernel = clCreateKernel(program, "gatherv_kernel", &err);
    CHECK_CL(err, "clCreateKernel");

    /* ---- 4. Allocate buffers ---- */
    int* h_shared = (int*)calloc(SHARED_MEM_SIZE, sizeof(int));
    if (!h_shared) { fprintf(stderr, "calloc failed\n"); exit(1); }

    /* Pre-set coordinator */
    h_shared[IDX_COORDINATOR] = coordinator;

    /* Per-process RNG seeds */
    int h_seeds[NUM_PROCESSES];
    for (int i = 0; i < NUM_PROCESSES; i++)
        h_seeds[i] = rand();

    /* dot product output buffer (64-bit) */
    long long h_dot_out = 0;

    cl_mem d_shared = clCreateBuffer(context, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR,
                                     SHARED_MEM_SIZE * sizeof(int), h_shared, &err);
    CHECK_CL(err, "clCreateBuffer d_shared");

    cl_mem d_seeds = clCreateBuffer(context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                    NUM_PROCESSES * sizeof(int), h_seeds, &err);
    CHECK_CL(err, "clCreateBuffer d_seeds");

    cl_mem d_dot_out = clCreateBuffer(context, CL_MEM_WRITE_ONLY,
                                      sizeof(long long), NULL, &err);
    CHECK_CL(err, "clCreateBuffer d_dot_out");

    /* ---- 5. Set kernel args ---- */
    err  = clSetKernelArg(kernel, 0, sizeof(cl_mem), &d_shared);
    err |= clSetKernelArg(kernel, 1, sizeof(cl_mem), &d_seeds);
    err |= clSetKernelArg(kernel, 2, sizeof(cl_mem), &d_dot_out);
    CHECK_CL(err, "clSetKernelArg");

    /* ---- 6. Launch kernel ---- */
    size_t global_size = NUM_PROCESSES;
    size_t local_size  = NUM_PROCESSES;

    printf("[Host] Launching %zu work-items (1 work-group)...\n\n", global_size);
    err = clEnqueueNDRangeKernel(queue, kernel, 1, NULL, &global_size, &local_size, 0, NULL, NULL);
    CHECK_CL(err, "clEnqueueNDRangeKernel");

    clFinish(queue);

    /* ---- 7. Read back results ---- */
    err = clEnqueueReadBuffer(queue, d_shared, CL_TRUE, 0,
                              SHARED_MEM_SIZE * sizeof(int), h_shared, 0, NULL, NULL);
    CHECK_CL(err, "clEnqueueReadBuffer d_shared");

    err = clEnqueueReadBuffer(queue, d_dot_out, CL_TRUE, 0,
                              sizeof(long long), &h_dot_out, 0, NULL, NULL);
    CHECK_CL(err, "clEnqueueReadBuffer d_dot_out");

    clFinish(queue);

    /* ---- 8. Display results ---- */
    int total_gathered = h_shared[IDX_TOTAL_GATHERED];
    printf("[Host] Gather Summary (from Coordinator Process %d):\n", coordinator);
    printf("  %-10s %-12s %-12s\n", "Process", "SendCount", "Displacement");
    printf("  %-10s %-12s %-12s\n", "-------", "---------", "------------");
    for (int i = 0; i < NUM_PROCESSES; i++) {
        printf("  %-10d %-12d %-12d\n",
               i,
               h_shared[IDX_SENDCOUNTS    + i],
               h_shared[IDX_DISPLACEMENTS + i]);
    }
    printf("\n  Total elements gathered: %d\n", total_gathered);

    /* Print first few elements of gather buffer */
    printf("\n  Gathered buffer (first 20 elements):\n  [ ");
    for (int i = 0; i < 20 && i < MAX_GATHER_BUF; i++)
        printf("%d ", h_shared[IDX_GATHER_BUF + i]);
    printf("... ]\n");

    /* Print first few elements of sparse array */
    printf("\n  Sparse array (first 20 elements, 0=gap):\n  [ ");
    for (int i = 0; i < 20 && i < MAX_GATHER_BUF; i++)
        printf("%d ", h_shared[IDX_SPARSE_ARR + i]);
    printf("... ]\n");

    printf("\n[Host] Coordinator (Process %d) computed dot product: %lld\n",
           coordinator, h_dot_out);

    /* ---- 9. Verify dot product manually ---- */
    long long expected_dot = 0;
    for (int i = 0; i < MAX_GATHER_BUF; i++) {
        expected_dot += (long long)h_shared[IDX_GATHER_BUF + i] *
                        (long long)h_shared[IDX_SPARSE_ARR + i];
    }

    printf("\n===========================================\n");
    printf("  DOT PRODUCT (from coordinator): %lld\n", h_dot_out);
    printf("  Expected (host verification):   %lld\n", expected_dot);
    printf("  Verification: %s\n", (h_dot_out == expected_dot) ? "PASSED ✓" : "FAILED ✗");
    printf("===========================================\n");

    /* ---- 10. Cleanup ---- */
    clReleaseMemObject(d_shared);
    clReleaseMemObject(d_seeds);
    clReleaseMemObject(d_dot_out);
    clReleaseKernel(kernel);
    clReleaseProgram(program);
    clReleaseCommandQueue(queue);
    clReleaseContext(context);
    free(h_shared);

    return 0;
}
