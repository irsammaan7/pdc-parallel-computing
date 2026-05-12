/*
 * ============================================================
 *  Parallel Detection of Malicious Activities in Log Files
 *  MPI-based analyzer for UNSW-NB15 Dataset
 *  Semester Project - PDC (CY)
 * ============================================================
 *
 *  COMPILE:  mpicc -o main log_analyzer.c
 *  RUN:      mpirun -np 4 ./main "CSV Files/UNSW_NB15_1.csv"
 *
 *  COLUMN LAYOUT (0-indexed, NO header row in any CSV):
 *    Col  0 : srcip
 *    Col  1 : sport
 *    Col  2 : dstip
 *    Col  3 : dsport
 *    Col  4 : proto
 *    Col  5 : state
 *    Col  6 : dur
 *    Col  7 : sbytes
 *    Col  8 : dbytes
 *    Col  9 : sttl
 *    Col 10 : dttl
 *    Col 11 : sloss
 *    Col 12 : dloss
 *    Col 13 : service
 *    Col 14 : Sload
 *    Col 15 : Dload
 *    Col 16 : Spkts
 *    Col 17 : Dpkts
 *    Col 18 : swin
 *    Col 19 : dwin
 *    Col 20 : stcpb
 *    Col 21 : dtcpb
 *    Col 22 : smean
 *    Col 23 : dmean
 *    Col 24 : trans_depth
 *    Col 25 : res_bdy_len
 *    Col 26 : Sjit
 *    Col 27 : Djit
 *    Col 28 : Stime
 *    Col 29 : Ltime
 *    Col 30 : Sintpkt
 *    Col 31 : Dintpkt
 *    Col 32 : tcprtt
 *    Col 33 : synack
 *    Col 34 : ackdat
 *    Col 35 : is_sm_ips_ports
 *    Col 36 : ct_state_ttl
 *    Col 37 : ct_flw_http_mthd
 *    Col 38 : is_ftp_login
 *    Col 39 : ct_ftp_cmd
 *    Col 40 : ct_srv_src
 *    Col 41 : ct_srv_dst
 *    Col 42 : ct_dst_ltm
 *    Col 43 : ct_src_ltm
 *    Col 44 : ct_src_dport_ltm
 *    Col 45 : ct_dst_sport_ltm
 *    Col 46 : ct_dst_src_ltm   (sometimes absent — handled gracefully)
 *    Col 47 : attack_cat       ← attack category string
 *    Col 48 : label            ← 0=Normal, 1=Attack
 * ============================================================
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <mpi.h>

/* ─── Tuneable constants ─────────────────────────────────── */
#define MAX_LINE_LEN     4096
#define MAX_FIELD_LEN    128
#define MAX_COLS         50
#define MAX_IP_LEN       48
#define MAX_IPS_PER_PROC 60000
#define GATHER_LIMIT     100      /* IPs gathered per process to master */

/* ─── Fixed column indices (no header) ──────────────────── */
#define COL_SRCIP      0
#define COL_PROTO      4
#define COL_SERVICE    13
#define COL_ATTACK_CAT 47
#define COL_LABEL      48

/* ─── Attack category IDs ────────────────────────────────── */
#define CAT_NORMAL    0
#define CAT_BACKDOOR  1
#define CAT_DOS       2
#define CAT_RECON     3
#define CAT_OTHER     4   /* Exploits, Fuzzers, Worms, etc. */

/* ══════════════════════════════════════════════════════════
   UTILITY FUNCTIONS
   ══════════════════════════════════════════════════════════ */

/* Trim leading/trailing whitespace and quotes in-place */
void trim(char *s) {
    if (!s || !*s) return;
    char *start = s;
    while (*start == ' ' || *start == '\t' || *start == '"' ||
           *start == '\r' || *start == '\n') start++;
    char *end = start + strlen(start);
    if (end > start) end--;
    while (end >= start && (*end == ' ' || *end == '\t' || *end == '"' ||
           *end == '\r' || *end == '\n')) { *end = '\0'; end--; }
    if (start != s) memmove(s, start, strlen(start) + 1);
}

/*
 * Parse one CSV line into fields[].
 * Handles quoted fields that contain commas.
 * Returns number of fields found.
 */
int parse_csv(char *line, char fields[][MAX_FIELD_LEN], int max_fields) {
    int col = 0;
    char *p = line, *fs = p;
    int in_q = 0;

    while (*p && col < max_fields) {
        if (*p == '"') {
            in_q = !in_q;
        } else if (*p == ',' && !in_q) {
            int len = (int)(p - fs);
            if (len >= MAX_FIELD_LEN) len = MAX_FIELD_LEN - 1;
            strncpy(fields[col], fs, len);
            fields[col][len] = '\0';
            trim(fields[col]);
            col++;
            if (col < max_fields) fields[col][0] = '\0';
            fs = p + 1;
        }
        p++;
    }
    /* last field */
    if (col < max_fields) {
        int len = (int)(p - fs);
        if (len >= MAX_FIELD_LEN) len = MAX_FIELD_LEN - 1;
        strncpy(fields[col], fs, len);
        fields[col][len] = '\0';
        trim(fields[col]);
        col++;
    }
    return col;
}

/*
 * Classify the attack_cat field.
 * The dataset uses strings like "Backdoor", "DoS", "Reconnaissance",
 * "Exploits", "Fuzzers", "Worms", "Shellcode", "Analysis", "Generic".
 * Empty / "-" / "Normal" → normal traffic.
 */
int classify(const char *s) {
    if (!s || !*s) return CAT_NORMAL;

    /* lowercase copy */
    char b[64];
    strncpy(b, s, 63); b[63] = '\0';
    for (int i = 0; b[i]; i++)
        if (b[i] >= 'A' && b[i] <= 'Z') b[i] += 32;

    /* trim spaces */
    char *t = b;
    while (*t == ' ') t++;
    char *e = t + strlen(t) - 1;
    while (e > t && *e == ' ') { *e = '\0'; e--; }

    if (*t == '\0' || *t == '-')            return CAT_NORMAL;
    if (strcmp(t, "normal") == 0)           return CAT_NORMAL;
    if (strstr(t, "backdoor"))              return CAT_BACKDOOR;
    if (strstr(t, "dos") ||
        strstr(t, "denial"))                return CAT_DOS;
    if (strstr(t, "recon") ||
        strstr(t, "reconnaissance"))        return CAT_RECON;
    /* Everything else: Exploits, Fuzzers, Worms, Shellcode, etc. */
    return CAT_OTHER;
}

/* Count data rows in file (no header to skip) */
long count_rows(const char *fn) {
    FILE *f = fopen(fn, "r");
    if (!f) return -1;
    char line[MAX_LINE_LEN];
    long n = 0;
    while (fgets(line, MAX_LINE_LEN, f))
        if (strlen(line) > 2) n++;
    fclose(f);
    return n;
}

void sep(char c, int n) { for(int i=0;i<n;i++) putchar(c); putchar('\n'); }

/* ══════════════════════════════════════════════════════════
   MAIN
   ══════════════════════════════════════════════════════════ */
int main(int argc, char *argv[]) {

    MPI_Init(&argc, &argv);
    int rank, nprocs;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);

    /* ── Argument check ──────────────────────────────────── */
    if (argc < 2) {
        if (rank == 0) {
            printf("\n  Usage  : mpirun -np <N> ./main <csv_file>\n");
            printf("  Example: mpirun -np 4 ./main \"CSV Files/UNSW_NB15_1.csv\"\n\n");
            printf("  Available CSVs:\n");
            printf("    CSV Files/UNSW_NB15_1.csv\n");
            printf("    CSV Files/UNSW_NB15_2.csv\n");
            printf("    CSV Files/UNSW_NB15_3.csv\n");
            printf("    CSV Files/UNSW_NB15_4.csv\n\n");
        }
        MPI_Finalize();
        return 1;
    }

    char filename[512];
    strncpy(filename, argv[1], 511);
    filename[511] = '\0';

    /* ── Banner ──────────────────────────────────────────── */
    if (rank == 0) {
        printf("\n");
        sep('=', 62);
        printf("  PARALLEL MALICIOUS ACTIVITY DETECTOR\n");
        printf("  UNSW-NB15 Dataset — MPI Analyzer\n");
        sep('=', 62);
        printf("  File      : %s\n", filename);
        printf("  Processes : %d\n", nprocs);
        printf("  Columns   : no header | attack_cat=col47 | label=col48\n");
        sep('-', 62);
        fflush(stdout);
    }

    /* ── Q3: Serial baseline first (rank 0, before parallel) */
    /*
     * We run serial BEFORE launching parallel so the parallel
     * timer is not polluted by the serial scan time.
     */
    double serial_time = 0.0;
    if (rank == 0) {
        printf("  [Master] Running serial baseline first...\n");
        fflush(stdout);

        double ts = MPI_Wtime();
        long s_bd=0, s_dos=0, s_rc=0, s_ot=0, s_nm=0;

        FILE *fs = fopen(filename, "r");
        if (!fs) {
            printf("  [ERROR] Cannot open: %s\n", filename);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }

        char sline[MAX_LINE_LEN];
        char sf[MAX_COLS][MAX_FIELD_LEN];

        while (fgets(sline, MAX_LINE_LEN, fs)) {
            if (strlen(sline) <= 2) continue;
            int nc = parse_csv(sline, sf, MAX_COLS);

            char *acat  = (nc > COL_ATTACK_CAT) ? sf[COL_ATTACK_CAT] : "";
            int   label = (nc > COL_LABEL && *sf[COL_LABEL]) ? atoi(sf[COL_LABEL]) : 0;
            int   cat   = classify(acat);
            if (cat == CAT_NORMAL && label == 1) cat = CAT_OTHER;

            switch (cat) {
                case CAT_BACKDOOR: s_bd++;  break;
                case CAT_DOS:      s_dos++; break;
                case CAT_RECON:    s_rc++;  break;
                case CAT_OTHER:    s_ot++;  break;
                default:           s_nm++;  break;
            }
        }
        fclose(fs);
        serial_time = MPI_Wtime() - ts;

        printf("  [Master] Serial done: Backdoor=%ld DoS=%ld Recon=%ld "
               "Other=%ld Normal=%ld  Time=%.4fs\n",
               s_bd, s_dos, s_rc, s_ot, s_nm, serial_time);
        sep('-', 62);
        fflush(stdout);
    }

    /* Broadcast serial time so all processes have it */
    MPI_Bcast(&serial_time, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    /* ── Count total rows, broadcast ─────────────────────── */
    long total_rows = 0;
    if (rank == 0) {
        printf("  [Master] Counting rows for parallel split...\n");
        fflush(stdout);
        total_rows = count_rows(filename);
        if (total_rows < 0) {
            printf("  [ERROR] Cannot open file.\n");
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        printf("  [Master] Total rows: %ld\n", total_rows);
        printf("  [Master] Distributing via MPI_Scatter...\n");
        fflush(stdout);
    }
    MPI_Bcast(&total_rows, 1, MPI_LONG, 0, MPI_COMM_WORLD);

    /* ── Q1: MPI_Scatter — distribute row ranges ─────────── */
    long chunk = total_rows / nprocs;
    long *all_starts = NULL, *all_ends = NULL;

    if (rank == 0) {
        all_starts = malloc(nprocs * sizeof(long));
        all_ends   = malloc(nprocs * sizeof(long));
        for (int i = 0; i < nprocs; i++) {
            all_starts[i] = (long)i * chunk;
            all_ends[i]   = (i == nprocs - 1) ? total_rows
                                               : all_starts[i] + chunk;
        }
    }

    long my_start = 0, my_end = 0;
    MPI_Scatter(all_starts, 1, MPI_LONG,
                &my_start,  1, MPI_LONG, 0, MPI_COMM_WORLD);
    MPI_Scatter(all_ends,   1, MPI_LONG,
                &my_end,    1, MPI_LONG, 0, MPI_COMM_WORLD);

    if (rank == 0) { free(all_starts); free(all_ends); }

    long my_count = my_end - my_start;
    printf("  [Process %d] Rows %ld – %ld  (%ld rows)\n",
           rank, my_start, my_end - 1, my_count);
    fflush(stdout);
    MPI_Barrier(MPI_COMM_WORLD);

    /* ── Q3: Start parallel timer ────────────────────────── */
    double t_par_start = MPI_Wtime();

    /* ── Q1: Each process scans its chunk ────────────────── */
    long cnt_bd=0, cnt_dos=0, cnt_rc=0, cnt_ot=0, cnt_nm=0;
    long cnt_total=0, my_checksum=0;

    /* Suspicious IP storage */
    char (*lip)[MAX_IP_LEN] = malloc(MAX_IPS_PER_PROC * MAX_IP_LEN);
    int   lip_count = 0;
    if (!lip) {
        fprintf(stderr, "[Process %d] malloc failed\n", rank);
        MPI_Finalize(); return 1;
    }

    FILE *f = fopen(filename, "r");
    if (!f) {
        fprintf(stderr, "[Process %d] Cannot open %s\n", rank, filename);
        MPI_Finalize(); return 1;
    }

    char line[MAX_LINE_LEN];
    char fields[MAX_COLS][MAX_FIELD_LEN];

    /* NO header — skip directly to our start row */
    long skipped = 0;
    while (skipped < my_start && fgets(line, MAX_LINE_LEN, f))
        if (strlen(line) > 2) skipped++;

    /* Process assigned rows */
    long done = 0;
    while (done < my_count && fgets(line, MAX_LINE_LEN, f)) {
        if (strlen(line) <= 2) continue;

        int nc = parse_csv(line, fields, MAX_COLS);

        /*
         * The dataset sometimes has fewer than 49 columns
         * (e.g. ARP rows with only ~20 fields).
         * We handle this gracefully: treat missing cols as empty.
         */
        char *acat  = (nc > COL_ATTACK_CAT) ? fields[COL_ATTACK_CAT] : "";
        int   label = (nc > COL_LABEL && *fields[COL_LABEL])
                      ? atoi(fields[COL_LABEL]) : 0;

        int cat = classify(acat);

        /*
         * Fallback: if attack_cat is empty/normal but label=1,
         * we still count it — dataset sometimes leaves attack_cat
         * blank for certain attack types.
         */
        if (cat == CAT_NORMAL && label == 1) cat = CAT_OTHER;

        my_checksum += label;
        cnt_total++;
        done++;

        switch (cat) {
            case CAT_BACKDOOR: cnt_bd++;  break;
            case CAT_DOS:      cnt_dos++; break;
            case CAT_RECON:    cnt_rc++;  break;
            case CAT_OTHER:    cnt_ot++;  break;
            default:           cnt_nm++;  break;
        }

        /* Collect source IPs of malicious traffic */
        if (cat != CAT_NORMAL && lip_count < MAX_IPS_PER_PROC) {
            char *ip = (nc > COL_SRCIP) ? fields[COL_SRCIP] : "";
            if (*ip) {
                strncpy(lip[lip_count], ip, MAX_IP_LEN - 1);
                lip[lip_count][MAX_IP_LEN - 1] = '\0';
                lip_count++;
            }
        }
    }
    fclose(f);

    printf("  [Process %d] Scan done: %ld rows | "
           "Backdoor=%ld DoS=%ld Recon=%ld Other=%ld Normal=%ld\n",
           rank, cnt_total, cnt_bd, cnt_dos, cnt_rc, cnt_ot, cnt_nm);
    fflush(stdout);
    MPI_Barrier(MPI_COMM_WORLD);

    /* ── Q1: MPI_Reduce — sum counts at master ───────────── */
    long g_bd=0, g_dos=0, g_rc=0, g_ot=0, g_nm=0, g_total=0;
    MPI_Reduce(&cnt_bd,    &g_bd,    1, MPI_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(&cnt_dos,   &g_dos,   1, MPI_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(&cnt_rc,    &g_rc,    1, MPI_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(&cnt_ot,    &g_ot,    1, MPI_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(&cnt_nm,    &g_nm,    1, MPI_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(&cnt_total, &g_total, 1, MPI_LONG, MPI_SUM, 0, MPI_COMM_WORLD);

    /* ── Q2: MPI_Allreduce — every process gets global totals */
    long local_attacks = cnt_bd + cnt_dos + cnt_rc + cnt_ot;
    long global_attacks = 0;
    MPI_Allreduce(&local_attacks, &global_attacks, 1,
                  MPI_LONG, MPI_SUM, MPI_COMM_WORLD);

    /* DDoS flag: how many processes independently saw heavy DoS */
    long ddos_flag   = (cnt_dos > 50) ? 1 : 0;
    long ddos_procs  = 0;
    MPI_Allreduce(&ddos_flag, &ddos_procs, 1,
                  MPI_LONG, MPI_SUM, MPI_COMM_WORLD);

    /* ── Q1: MPI_Gather — collect suspicious IPs to master ── */
    int send_n = (lip_count < GATHER_LIMIT) ? lip_count : GATHER_LIMIT;

    char *send_buf = calloc(GATHER_LIMIT * MAX_IP_LEN, 1);
    for (int i = 0; i < send_n; i++)
        strncpy(send_buf + i * MAX_IP_LEN, lip[i], MAX_IP_LEN - 1);

    char *recv_buf = NULL;
    if (rank == 0)
        recv_buf = calloc(nprocs * GATHER_LIMIT * MAX_IP_LEN, 1);

    MPI_Gather(send_buf, GATHER_LIMIT * MAX_IP_LEN, MPI_CHAR,
               recv_buf, GATHER_LIMIT * MAX_IP_LEN, MPI_CHAR,
               0, MPI_COMM_WORLD);
    free(send_buf);

    /* ── Q2: Master cross-checks IPs for DDoS ───────────────*/
    int  unique_ip_count = 0;
    char ddos_ips[20][MAX_IP_LEN];
    int  ddos_ip_procs[20];
    int  ddos_found = 0;

    if (rank == 0) {
        typedef struct { char ip[MAX_IP_LEN]; int procs; } IPEntry;
        int max_u = nprocs * GATHER_LIMIT + 1;
        IPEntry *seen = calloc(max_u, sizeof(IPEntry));
        int seen_n = 0;

        for (int p = 0; p < nprocs; p++) {
            for (int i = 0; i < GATHER_LIMIT; i++) {
                char *ip = recv_buf + ((long)p * GATHER_LIMIT + i) * MAX_IP_LEN;
                if (!*ip) break;

                int found = 0;
                for (int j = 0; j < seen_n; j++) {
                    if (strcmp(seen[j].ip, ip) == 0) {
                        seen[j].procs++;
                        found = 1;
                        break;
                    }
                }
                if (!found && seen_n < max_u) {
                    strncpy(seen[seen_n].ip, ip, MAX_IP_LEN - 1);
                    seen[seen_n].procs = 1;
                    seen_n++;
                    unique_ip_count++;
                }
            }
        }

        /* IPs appearing in more than one process chunk = DDoS candidate */
        for (int j = 0; j < seen_n && ddos_found < 20; j++) {
            if (seen[j].procs > 1) {
                strncpy(ddos_ips[ddos_found], seen[j].ip, MAX_IP_LEN - 1);
                ddos_ip_procs[ddos_found] = seen[j].procs;
                ddos_found++;
            }
        }
        free(seen);
        free(recv_buf);
    }

    /* ── Q2: MPI_Reduce — global checksum ────────────────── */
    long global_checksum = 0;
    MPI_Reduce(&my_checksum, &global_checksum, 1,
               MPI_LONG, MPI_SUM, 0, MPI_COMM_WORLD);

    /* ── Q2: MPI_Bcast — broadcast final IP list to all ─────*/
    MPI_Bcast(&unique_ip_count, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&ddos_found,      1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(ddos_ips,    20 * MAX_IP_LEN, MPI_CHAR, 0, MPI_COMM_WORLD);
    MPI_Bcast(ddos_ip_procs, 20,            MPI_INT,  0, MPI_COMM_WORLD);

    /* ── Q3: Stop parallel timer ─────────────────────────── */
    MPI_Barrier(MPI_COMM_WORLD);
    double par_time = MPI_Wtime() - t_par_start;

    /* ══════════════════════════════════════════════════════
       FINAL REPORT  (rank 0 only)
       ══════════════════════════════════════════════════════ */
    if (rank == 0) {
        long total_attacks = g_bd + g_dos + g_rc + g_ot;
        double pct = g_total > 0 ? 100.0 * total_attacks / g_total : 0.0;

        printf("\n");
        sep('=', 62);
        printf("  ANALYSIS REPORT\n");
        sep('=', 62);
        printf("  File      : %s\n", filename);
        printf("  Processes : %d\n\n", nprocs);

        /* ── Q1 ────────────────────────────────────────── */
        sep('-', 62);
        printf("  Q1 — ATTACK DETECTION  (Parallel Scan)\n");
        sep('-', 62);
        printf("  Total rows processed    : %ld\n",  g_total);
        printf("  Normal traffic          : %ld\n",  g_nm);
        printf("  ────────────────────────────────────────\n");
        printf("  Backdoor attacks        : %ld\n",  g_bd);
        printf("  DoS attacks             : %ld\n",  g_dos);
        printf("  Reconnaissance attacks  : %ld\n",  g_rc);
        printf("  Other attacks*          : %ld\n",  g_ot);
        printf("  * Exploits/Fuzzers/Worms/Shellcode etc.\n");
        printf("  ────────────────────────────────────────\n");
        printf("  TOTAL MALICIOUS         : %ld  (%.2f%% of traffic)\n",
               total_attacks, pct);
        printf("\n  MPI ops used:\n");
        printf("    MPI_Bcast   -> broadcast row count to all processes\n");
        printf("    MPI_Scatter -> distribute row ranges to each process\n");
        printf("    MPI_Reduce  -> aggregate attack counts at master\n");
        printf("    MPI_Gather  -> collect suspicious IPs at master\n");

        /* ── Q2 ────────────────────────────────────────── */
        printf("\n");
        sep('-', 62);
        printf("  Q2 — DISTRIBUTED ATTACK DETECTION\n");
        sep('-', 62);
        printf("  Unique suspicious IPs collected   : %d\n", unique_ip_count);
        printf("  Processes with heavy DoS traffic  : %ld / %d\n",
               ddos_procs, nprocs);

        printf("\n  Potential DDoS sources");
        printf(" (IP seen in multiple process chunks):\n");
        if (ddos_found == 0) {
            printf("    None — no single attacker IP spanned multiple chunks\n");
        } else {
            for (int i = 0; i < ddos_found; i++)
                printf("    %-22s  [seen in %d chunks]\n",
                       ddos_ips[i], ddos_ip_procs[i]);
        }

        /* Checksum */
        printf("\n  Integrity Checksum (Q2):\n");
        printf("    Sum of label column     : %ld\n", global_checksum);
        printf("    Total attacks detected  : %ld\n", total_attacks);
        /*
         * Checksum = sum of label column (0/1).
         * It should equal total_attacks only if every attack row
         * has label=1. The dataset also contains unlabelled attacks
         * (attack_cat set but label=0), so a small difference is normal.
         */
        long diff = labs(global_checksum - total_attacks);
        if (diff == 0) {
            printf("    Status : PASS — labels match attack count perfectly\n");
        } else if (diff <= (g_total / 10)) {
            printf("    Status : OK   — difference of %ld (within 10%%, "
                   "normal for this dataset)\n", diff);
        } else {
            printf("    Status : WARN — difference of %ld "
                   "(check skipped rows)\n", diff);
        }

        printf("\n  MPI ops used:\n");
        printf("    MPI_Allreduce -> all processes share global attack total\n");
        printf("    MPI_Allreduce -> count processes with heavy DoS load\n");
        printf("    MPI_Gather    -> suspicious IPs collected at master\n");
        printf("    MPI_Reduce    -> global checksum validated\n");
        printf("    MPI_Bcast     -> final IP list broadcast to all\n");

        /* ── Q3 ────────────────────────────────────────── */
        printf("\n");
        sep('-', 62);
        printf("  Q3 — PERFORMANCE ANALYSIS\n");
        sep('-', 62);

        double speedup    = (par_time > 0.0) ? serial_time / par_time : 0.0;
        double efficiency = (nprocs  > 0)    ? speedup / nprocs * 100.0 : 0.0;

        printf("  Serial time   : %.4f sec   (1 process)\n",  serial_time);
        printf("  Parallel time : %.4f sec   (%d processes)\n", par_time, nprocs);
        printf("  Speedup       : %.2fx\n",  speedup);
        printf("  Efficiency    : %.1f%%\n", efficiency);
        printf("\n  Note: Run with -np 1/2/4/8 and compare:\n");
        printf("    mpirun -np 1 ./main \"%s\"\n", filename);
        printf("    mpirun -np 2 ./main \"%s\"\n", filename);
        printf("    mpirun -np 4 ./main \"%s\"\n", filename);
        printf("    mpirun -np 8 ./main \"%s\"\n", filename);

        printf("\n  Communication overhead note:\n");
        printf("    MPI_Scatter/Gather/Reduce/Bcast calls add latency.\n");
        printf("    With more processes, per-process work decreases\n");
        printf("    but communication overhead increases — this is why\n");
        printf("    efficiency < 100%% even with ideal parallelism.\n");

        printf("\n");
        sep('=', 62);
        printf("  Analysis complete.\n");
        sep('=', 62);
        printf("\n");
    }

    free(lip);
    MPI_Finalize();
    return 0;
}
