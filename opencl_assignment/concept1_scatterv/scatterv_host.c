/*
 * Concept 1: MPI_Scatterv Equivalent using OpenCL
 * ================================================
 * Host Program
 *
 * - Launches 10 work-items (one per "process")
 * - Pre-selects coordinator randomly
 * - Kernel handles scatter via shared global memory
 * - Host collects local sums and computes global sum
 *
 * Compile:
 *   gcc -o scatterv_host scatterv_host.c -lOpenCL -lm
 *
 * Run:
 *   ./scatterv_host
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <math.h>

#ifdef __APPLE__
  #include <OpenCL/opencl.h>
#else
  #include <CL/cl.h>
#endif

/* ---- Constants matching the kernel ---- */
#define NUM_PROCESSES    10
#define MAX_ELEMENTS     10000
#define MIN_ELEMENTS     1000

#define IDX_COORDINATOR   0
#define IDX_TOTAL_ELEMS   1
#define IDX_SENDCOUNTS    2
#define IDX_DISPLACEMENTS 12
#define IDX_SCATTER_BUF   22
#define IDX_LOCAL_SUMS    10022
#define IDX_READY_FLAG    10032

/* Total shared memory size in ints */
#define SHARED_MEM_SIZE  10033

/* ---- Utility: read kernel source from file ---- */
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
        case CL_SUCCESS:                         return "CL_SUCCESS";
        case CL_DEVICE_NOT_FOUND:               return "CL_DEVICE_NOT_FOUND";
        case CL_DEVICE_NOT_AVAILABLE:           return "CL_DEVICE_NOT_AVAILABLE";
        case CL_BUILD_PROGRAM_FAILURE:          return "CL_BUILD_PROGRAM_FAILURE";
        case CL_INVALID_KERNEL_ARGS:            return "CL_INVALID_KERNEL_ARGS";
        case CL_INVALID_WORK_GROUP_SIZE:        return "CL_INVALID_WORK_GROUP_SIZE";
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
    printf("  Concept 1: MPI_Scatterv via OpenCL\n");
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

    /* Prefer CPU device as per assignment */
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
    char*  src = read_kernel_file("scatterv_kernel.cl", &src_len);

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

    cl_kernel kernel = clCreateKernel(program, "scatterv_kernel", &err);
    CHECK_CL(err, "clCreateKernel");

    /* ---- 4. Allocate buffers ---- */

    /* Shared memory region */
    int* h_shared = (int*)calloc(SHARED_MEM_SIZE, sizeof(int));
    if (!h_shared) { fprintf(stderr, "calloc failed\n"); exit(1); }

    /* Pre-set coordinator in shared memory */
    h_shared[IDX_COORDINATOR] = coordinator;

    /* Per-process RNG seeds */
    int h_seeds[NUM_PROCESSES];
    for (int i = 0; i < NUM_PROCESSES; i++)
        h_seeds[i] = rand();

    /* Per-process receive buffer on device */
    /* recv_counts output */
    int h_recv_counts[NUM_PROCESSES];
    memset(h_recv_counts, 0, sizeof(h_recv_counts));

    cl_mem d_shared = clCreateBuffer(context, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR,
                                     SHARED_MEM_SIZE * sizeof(int), h_shared, &err);
    CHECK_CL(err, "clCreateBuffer d_shared");

    cl_mem d_seeds = clCreateBuffer(context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                    NUM_PROCESSES * sizeof(int), h_seeds, &err);
    CHECK_CL(err, "clCreateBuffer d_seeds");

    cl_mem d_recv_buf = clCreateBuffer(context, CL_MEM_READ_WRITE,
                                       (size_t)NUM_PROCESSES * MAX_ELEMENTS * sizeof(int), NULL, &err);
    CHECK_CL(err, "clCreateBuffer d_recv_buf");

    cl_mem d_recv_counts = clCreateBuffer(context, CL_MEM_WRITE_ONLY,
                                          NUM_PROCESSES * sizeof(int), NULL, &err);
    CHECK_CL(err, "clCreateBuffer d_recv_counts");

    /* ---- 5. Set kernel args ---- */
    err  = clSetKernelArg(kernel, 0, sizeof(cl_mem), &d_shared);
    err |= clSetKernelArg(kernel, 1, sizeof(cl_mem), &d_seeds);
    err |= clSetKernelArg(kernel, 2, sizeof(cl_mem), &d_recv_buf);
    err |= clSetKernelArg(kernel, 3, sizeof(cl_mem), &d_recv_counts);
    CHECK_CL(err, "clSetKernelArg");

    /* ---- 6. Launch kernel ---- */
    size_t global_size = NUM_PROCESSES;
    size_t local_size  = NUM_PROCESSES;  /* single work-group so barriers work */

    printf("[Host] Launching %zu work-items (1 work-group)...\n\n", global_size);
    err = clEnqueueNDRangeKernel(queue, kernel, 1, NULL, &global_size, &local_size, 0, NULL, NULL);
    CHECK_CL(err, "clEnqueueNDRangeKernel");

    clFinish(queue);

    /* ---- 7. Read back results ---- */
    err = clEnqueueReadBuffer(queue, d_shared, CL_TRUE, 0,
                              SHARED_MEM_SIZE * sizeof(int), h_shared, 0, NULL, NULL);
    CHECK_CL(err, "clEnqueueReadBuffer d_shared");

    err = clEnqueueReadBuffer(queue, d_recv_counts, CL_TRUE, 0,
                              NUM_PROCESSES * sizeof(int), h_recv_counts, 0, NULL, NULL);
    CHECK_CL(err, "clEnqueueReadBuffer d_recv_counts");

    clFinish(queue);

    /* ---- 8. Display results ---- */
    int total_elements = h_shared[IDX_TOTAL_ELEMS];
    printf("[Host] Scatter buffer total elements: %d\n", total_elements);
    printf("[Host] Coordinator (Process %d) distribution:\n", coordinator);
    printf("  %-10s %-12s %-12s\n", "Process", "SendCount", "Displacement");
    printf("  %-10s %-12s %-12s\n", "-------", "---------", "------------");
    for (int i = 0; i < NUM_PROCESSES; i++) {
        printf("  %-10d %-12d %-12d\n",
               i,
               h_shared[IDX_SENDCOUNTS    + i],
               h_shared[IDX_DISPLACEMENTS + i]);
    }

    printf("\n[Host] Local sums reported by each process:\n");
    long long global_sum = 0;
    for (int i = 0; i < NUM_PROCESSES; i++) {
        int ls = h_shared[IDX_LOCAL_SUMS + i];
        printf("  Process %2d: local_sum = %d  (received %d elements)\n",
               i, ls, h_recv_counts[i]);
        global_sum += ls;
    }

    printf("\n===========================================\n");
    printf("  GLOBAL SUM (computed by host): %lld\n", global_sum);
    printf("===========================================\n");

    /* ---- 9. Verify: compute expected sum directly ---- */
    long long expected = 0;
    for (int i = 0; i < total_elements; i++)
        expected += h_shared[IDX_SCATTER_BUF + i];
    printf("  Expected (scatter buffer sum):  %lld\n", expected);
    printf("  Verification: %s\n", (global_sum == expected) ? "PASSED ✓" : "FAILED ✗");
    printf("===========================================\n");

    /* ---- 10. Cleanup ---- */
    clReleaseMemObject(d_shared);
    clReleaseMemObject(d_seeds);
    clReleaseMemObject(d_recv_buf);
    clReleaseMemObject(d_recv_counts);
    clReleaseKernel(kernel);
    clReleaseProgram(program);
    clReleaseCommandQueue(queue);
    clReleaseContext(context);
    free(h_shared);

    return 0;
}
