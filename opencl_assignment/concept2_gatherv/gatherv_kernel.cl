// =============================================================
// Concept 2: MPI_Gatherv equivalent using OpenCL
// Each work-item = 1 MPI process
// Communication via shared global memory with barriers
// =============================================================
//
// Shared memory layout (all ints):
//   [0]           = coordinator ID
//   [1..10]       = sendcounts[10]  (how many elements each process sends)
//   [11..20]      = displacements[10] (where in gather buf each process data goes)
//   [21]          = total gathered elements
//   [22..2221]    = gather buffer (max 200 * 10 = 2000 elements, sparse possible)
//   [2222..4421]  = sparse array (same size as gather buf, random values)
//   [4422]        = dot product result from coordinator
//   [4423..4432]  = per-process send buffers offsets (for double indirection)
//   [4433..6632]  = per-process send data (packed, max 200 per process)
//   [6633]        = gather_ready flag

#define NUM_PROCESSES     10
#define MIN_SEND          20
#define MAX_SEND          200
#define MAX_GATHER_BUF   (MAX_SEND * NUM_PROCESSES)   // 2000

#define IDX_COORDINATOR   0
#define IDX_SENDCOUNTS    1       // [1..10]
#define IDX_DISPLACEMENTS 11      // [11..20]
#define IDX_TOTAL_GATHERED 21
#define IDX_GATHER_BUF    22      // [22..2021]
#define IDX_SPARSE_ARR    2022    // [2022..4021]
#define IDX_DOT_PRODUCT   4022
#define IDX_SEND_OFFSETS  4023    // [4023..4032]  not used; layout simplified
#define IDX_SEND_DATA     4033    // [4033..6032]  per-process packed data
#define IDX_READY_FLAG    6033

__kernel void gatherv_kernel(
    __global int* shared_mem,
    __global int* rng_seeds,
    __global long* dot_product_out   // coordinator writes final dot product here
)
{
    int gid = get_global_id(0);

    uint seed = (uint)(rng_seeds[gid]);
    #define RAND_NEXT(s)          (s = s * 1664525u + 1013904223u)
    #define RAND_RANGE(s, lo, hi) ((int)((RAND_NEXT(s) >> 16) % ((unsigned)((hi)-(lo)+1)) + (lo)))

    barrier(CLK_GLOBAL_MEM_FENCE);

    int coordinator = shared_mem[IDX_COORDINATOR];
    bool is_coord   = (gid == coordinator);

    // ----------------------------------------------------------------
    // PHASE 1: Each process decides how many elements to send and
    //          populates its portion in IDX_SEND_DATA
    //          The coordinator decides sendcounts and displacements.
    // ----------------------------------------------------------------

    // Each process generates its own data count (MIN_SEND..MAX_SEND)
    // and fills the send-data slot [IDX_SEND_DATA + gid*MAX_SEND .. +count]
    int my_count = RAND_RANGE(seed, MIN_SEND, MAX_SEND);
    __global int* my_send_slot = shared_mem + IDX_SEND_DATA + gid * MAX_SEND;
    for (int i = 0; i < my_count; i++) {
        my_send_slot[i] = RAND_RANGE(seed, 1, 50);
    }
    // Store sendcount so coordinator can read it
    shared_mem[IDX_SENDCOUNTS + gid] = my_count;

    barrier(CLK_GLOBAL_MEM_FENCE);

    // ----------------------------------------------------------------
    // PHASE 2: Coordinator computes displacements and sets up gather buf
    // ----------------------------------------------------------------
    if (is_coord) {
        // Compute displacements (prefix sums of sendcounts)
        int disp = 0;
        for (int i = 0; i < NUM_PROCESSES; i++) {
            shared_mem[IDX_DISPLACEMENTS + i] = disp;
            disp += shared_mem[IDX_SENDCOUNTS + i];
        }
        int total_gathered = disp;
        shared_mem[IDX_TOTAL_GATHERED] = total_gathered;

        // Initialize gather buffer to 0 (sparse: gaps remain 0)
        for (int i = 0; i < MAX_GATHER_BUF; i++) {
            shared_mem[IDX_GATHER_BUF + i] = 0;
        }

        // Gather: copy each process's data into the right displacement slot
        for (int p = 0; p < NUM_PROCESSES; p++) {
            int cnt  = shared_mem[IDX_SENDCOUNTS    + p];
            int d    = shared_mem[IDX_DISPLACEMENTS + p];
            __global int* src = shared_mem + IDX_SEND_DATA + p * MAX_SEND;
            __global int* dst = shared_mem + IDX_GATHER_BUF + d;
            for (int i = 0; i < cnt; i++) {
                dst[i] = src[i];
            }
        }

        // Build sparse array: same logical size as gather buf, random values
        // "sparse" meaning some positions may be 0 to match gaps in gathered data
        // Here we create a companion array of the same size with random values
        // (non-zero at gathered positions, 0 elsewhere for sparsity illusion)
        uint s2 = seed ^ 0xDEADBEEFu;
        for (int i = 0; i < MAX_GATHER_BUF; i++) {
            shared_mem[IDX_SPARSE_ARR + i] = 0;  // default sparse = 0
        }
        // Only fill values at positions that correspond to gathered data
        int total = shared_mem[IDX_TOTAL_GATHERED];
        for (int p = 0; p < NUM_PROCESSES; p++) {
            int cnt = shared_mem[IDX_SENDCOUNTS    + p];
            int d   = shared_mem[IDX_DISPLACEMENTS + p];
            for (int i = 0; i < cnt; i++) {
                shared_mem[IDX_SPARSE_ARR + d + i] = RAND_RANGE(s2, 1, 10);
            }
        }

        // Compute dot product: gather_buf . sparse_arr over gathered positions
        long dot = 0L;
        for (int i = 0; i < MAX_GATHER_BUF; i++) {
            dot += (long)shared_mem[IDX_GATHER_BUF + i] *
                   (long)shared_mem[IDX_SPARSE_ARR + i];
        }
        shared_mem[IDX_DOT_PRODUCT] = (int)(dot & 0x7FFFFFFF); // lower 31 bits for int
        dot_product_out[0] = dot;  // full 64-bit result to host

        shared_mem[IDX_READY_FLAG] = 1;
    }

    barrier(CLK_GLOBAL_MEM_FENCE);
    // Host reads dot_product_out[0] (the coordinator's dot product)
}
