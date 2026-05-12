// =============================================================
// Concept 1: MPI_Scatterv equivalent using OpenCL
// Each work-item = 1 MPI process
// Communication via shared global memory with barriers
// =============================================================

// Shared control structure layout in shared_mem:
//   [0]         = coordinator ID (randomly chosen)
//   [1]         = total_elements in scatter buffer
//   [2..11]     = sendcounts[10]
//   [12..21]    = displacements[10]
//   [22..10021] = scatter buffer (max 10000 elements)
//   [10022..10031] = local sums (one per work-item)
//   [10032]     = ready flag (set by coordinator when scatter buffer is filled)

#define NUM_PROCESSES    10
#define MAX_ELEMENTS     10000
#define MIN_ELEMENTS     1000

#define IDX_COORDINATOR  0
#define IDX_TOTAL_ELEMS  1
#define IDX_SENDCOUNTS   2          // [2..11]
#define IDX_DISPLACEMENTS 12        // [12..21]
#define IDX_SCATTER_BUF  22         // [22..10021]
#define IDX_LOCAL_SUMS   10022      // [10022..10031]
#define IDX_READY_FLAG   10032

__kernel void scatterv_kernel(
    __global int* shared_mem,       // large shared memory region
    __global int* rng_seeds,        // per work-item RNG seeds
    __global int* local_recv_buf,   // per-process receive buffer (MAX_ELEMENTS * NUM_PROCESSES)
    __global int* recv_counts       // output: how many elements each process received
)
{
    int gid = get_global_id(0);     // This work-item's "process ID"

    // ---- Simple LCG RNG per work-item ----
    uint seed = (uint)(rng_seeds[gid]);
    #define RAND_NEXT(s) (s = s * 1664525u + 1013904223u)
    #define RAND_RANGE(s, lo, hi) ((int)((RAND_NEXT(s) >> 16) % ((hi)-(lo)+1) + (lo)))

    // ----------------------------------------------------------------
    // PHASE 0: Coordinator selection
    //   All work-items read shared_mem[IDX_COORDINATOR] which was
    //   pre-set by the host before kernel launch.
    // ----------------------------------------------------------------
    barrier(CLK_GLOBAL_MEM_FENCE);

    int coordinator = shared_mem[IDX_COORDINATOR];
    bool is_coord   = (gid == coordinator);

    // ----------------------------------------------------------------
    // PHASE 1: Coordinator builds scatter buffer, sendcounts, displacements
    // ----------------------------------------------------------------
    if (is_coord) {
        // Determine total size: MIN_ELEMENTS..MAX_ELEMENTS
        uint s = seed;
        int total = RAND_RANGE(s, MIN_ELEMENTS, MAX_ELEMENTS);
        seed = s;
        shared_mem[IDX_TOTAL_ELEMS] = total;

        // Build sendcounts that sum to <= total
        // Strategy: randomly assign chunks ensuring sum == total
        int remaining = total;
        int sendcounts[NUM_PROCESSES];
        for (int i = 0; i < NUM_PROCESSES - 1; i++) {
            int max_for_this = remaining - (NUM_PROCESSES - 1 - i); // leave at least 1 each
            if (max_for_this < 1) max_for_this = 1;
            int cnt = RAND_RANGE(seed, 1, max_for_this);
            sendcounts[i] = cnt;
            remaining -= cnt;
        }
        sendcounts[NUM_PROCESSES - 1] = remaining > 0 ? remaining : 1;

        // Compute displacements (prefix sum of sendcounts)
        int disp = 0;
        for (int i = 0; i < NUM_PROCESSES; i++) {
            shared_mem[IDX_SENDCOUNTS   + i] = sendcounts[i];
            shared_mem[IDX_DISPLACEMENTS + i] = disp;
            disp += sendcounts[i];
        }

        // Fill scatter buffer with random values (recompute total after adjustments)
        int actual_total = 0;
        for (int i = 0; i < NUM_PROCESSES; i++) actual_total += sendcounts[i];
        shared_mem[IDX_TOTAL_ELEMS] = actual_total;

        for (int i = 0; i < actual_total; i++) {
            shared_mem[IDX_SCATTER_BUF + i] = RAND_RANGE(seed, 1, 100);
        }

        // Signal that scatter buffer is ready
        shared_mem[IDX_READY_FLAG] = 1;
    }

    // All work-items wait until coordinator has prepared the data
    barrier(CLK_GLOBAL_MEM_FENCE);

    // ----------------------------------------------------------------
    // PHASE 2: Each work-item reads its portion (scatter)
    //   Equivalent to receiving data in MPI_Scatterv
    // ----------------------------------------------------------------
    int my_count = shared_mem[IDX_SENDCOUNTS    + gid];
    int my_disp  = shared_mem[IDX_DISPLACEMENTS + gid];

    // Copy from scatter buffer into per-process receive buffer
    __global int* my_recv = local_recv_buf + (gid * MAX_ELEMENTS);
    for (int i = 0; i < my_count; i++) {
        my_recv[i] = shared_mem[IDX_SCATTER_BUF + my_disp + i];
    }
    recv_counts[gid] = my_count;

    // ----------------------------------------------------------------
    // PHASE 3: Each process computes local sum
    // ----------------------------------------------------------------
    int local_sum = 0;
    for (int i = 0; i < my_count; i++) {
        local_sum += my_recv[i];
    }
    shared_mem[IDX_LOCAL_SUMS + gid] = local_sum;

    barrier(CLK_GLOBAL_MEM_FENCE);
    // Host will read IDX_LOCAL_SUMS to compute global sum
}
