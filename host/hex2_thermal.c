#define _GNU_SOURCE
#include "hex2_thermal.h"

#include <dirent.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int read_int_fd(int fd, long *out) {
    char buf[32];
    const ssize_t n = pread(fd, buf, sizeof(buf) - 1U, 0);
    if (n <= 0) return -1;
    buf[n] = '\0';
    char *p = buf;
    while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') ++p;
    int neg = 0;
    if (*p == '-') { neg = 1; ++p; }
    else if (*p == '+') { ++p; }
    if (*p < '0' || *p > '9') return -1;
    long v = 0;
    while (*p >= '0' && *p <= '9') {
        v = v * 10L + (*p - '0');
        ++p;
    }
    *out = neg ? -v : v;
    return 0;
}

void hex2_thermal_init_dir(hex2_thermal_t *t, const char *sysfs_dir) {
    if (!t) return;
    memset(t, 0, sizeof(*t));
    t->cpu_c = t->npu_c = t->gpu_c = -1;
    const char *surf_env = getenv("HEX2_THERMAL_SURF");
    t->surf_enabled = (!surf_env || atoi(surf_env) != 0) ? 1 : 0;
    t->inited = 1;

    const char *root = (sysfs_dir && *sysfs_dir) ? sysfs_dir : "/sys/class/thermal";
    DIR *dir = opendir(root);
    if (!dir) return;

    struct dirent *de;
    char path[512], type[64];
    while ((de = readdir(dir)) != NULL && t->n_zones < HEX2_THERMAL_MAX_ZONES) {
        if (strncmp(de->d_name, "thermal_zone", 12) != 0) continue;
        if (snprintf(path, sizeof(path), "%s/%s/type", root, de->d_name) >= (int)sizeof(path)) continue;
        const int tfd = open(path, O_RDONLY | O_CLOEXEC);
        if (tfd < 0) continue;
        const ssize_t rn = read(tfd, type, sizeof(type) - 1U);
        close(tfd);
        if (rn <= 0) continue;
        type[rn] = '\0';

        uint8_t kind = 255U;
        if (strncmp(type, "cpu-", 4) == 0) kind = 0U;
        else if (strncmp(type, "nsp", 3) == 0 || strncmp(type, "npu", 3) == 0) kind = 1U;
        else if (strncmp(type, "gpuss", 5) == 0) kind = 2U;
        if (kind == 255U) continue;

        if (snprintf(path, sizeof(path), "%s/%s/temp", root, de->d_name) >= (int)sizeof(path)) continue;
        const int fd = open(path, O_RDONLY | O_CLOEXEC);
        if (fd < 0) continue;
        t->zones[t->n_zones].fd = fd;
        t->zones[t->n_zones].kind = kind;
        t->n_zones++;
    }
    closedir(dir);
}

void hex2_thermal_init(hex2_thermal_t *t) {
    hex2_thermal_init_dir(t, "/sys/class/thermal");
}

void hex2_thermal_close(hex2_thermal_t *t) {
    if (!t) return;
    for (int i = 0; i < t->n_zones; ++i) {
        if (t->zones[i].fd >= 0) close(t->zones[i].fd);
    }
    memset(t, 0, sizeof(*t));
    t->cpu_c = t->npu_c = t->gpu_c = -1;
}

int hex2_thermal_poll(hex2_thermal_t *t) {
    if (!t) return -1;
    if (!t->inited) hex2_thermal_init(t);
    int cpu = -1, npu = -1, gpu = -1, ok = 0;
    for (int i = 0; i < t->n_zones; ++i) {
        long mc = 0;
        if (read_int_fd(t->zones[i].fd, &mc) != 0) continue;
        const int c = (int)(mc / 1000L);
        ok = 1;
        if (t->zones[i].kind == 0U) { if (c > cpu) cpu = c; }
        else if (t->zones[i].kind == 1U) { if (c > npu) npu = c; }
        else if (t->zones[i].kind == 2U) { if (c > gpu) gpu = c; }
    }
    t->cpu_c = cpu;
    t->npu_c = npu;
    t->gpu_c = gpu;
    return ok ? 0 : -1;
}

hex2_thermal_state_t hex2_thermal_surf_eval(int cpu_c, int npu_c, int gpu_c,
                                            uint32_t *sleep_ms, uint32_t *gemm_thread_cap) {
    (void)gpu_c;
    if (cpu_c >= HEX2_THERM_CPU_GUARD_C || npu_c >= HEX2_THERM_NPU_GUARD_C) {
        if (sleep_ms) *sleep_ms = 200U;
        if (gemm_thread_cap) *gemm_thread_cap = 4U;
        return HEX2_THERM_GUARD;
    }
    if (cpu_c >= HEX2_THERM_CPU_SURF_C || npu_c >= HEX2_THERM_NPU_SURF_C) {
        const int ex_cpu = (cpu_c >= HEX2_THERM_CPU_SURF_C) ? (cpu_c - HEX2_THERM_CPU_SURF_C) : -1;
        const int ex_npu = (npu_c >= HEX2_THERM_NPU_SURF_C) ? (npu_c - HEX2_THERM_NPU_SURF_C) : -1;
        const int ex = (ex_cpu > ex_npu) ? ex_cpu : ex_npu;
        uint32_t ms = 50U + (uint32_t)ex * 50U;
        if (ms > 250U) ms = 250U;
        if (sleep_ms) *sleep_ms = ms;
        if (gemm_thread_cap) *gemm_thread_cap = (ex >= 2) ? 4U : 6U;
        return HEX2_THERM_SURF;
    }
    if (sleep_ms) *sleep_ms = 0U;
    if (gemm_thread_cap) *gemm_thread_cap = 0U;
    return HEX2_THERM_COOL;
}

hex2_thermal_state_t hex2_thermal_surf_check(hex2_thermal_t *t,
                                             uint32_t *out_sleep_ms,
                                             uint32_t *out_gemm_cap) {
    if (!t) return HEX2_THERM_COOL;
    (void)hex2_thermal_poll(t);
    uint32_t sleep_ms = 0U, cap = 0U;
    const hex2_thermal_state_t st = hex2_thermal_surf_eval(t->cpu_c, t->npu_c, t->gpu_c, &sleep_ms, &cap);
    if (out_sleep_ms) *out_sleep_ms = (st == HEX2_THERM_SURF && !t->surf_enabled) ? 0U : sleep_ms;
    if (out_gemm_cap) *out_gemm_cap = (st == HEX2_THERM_SURF && !t->surf_enabled) ? 0U : cap;

    if (st == HEX2_THERM_GUARD) {
        fprintf(stderr, "(cooling: CPU %d C, NPU %d C) ", t->cpu_c, t->npu_c);
        fflush(stderr);
        for (int i = 0; i < 300 && (t->cpu_c >= HEX2_THERM_CPU_RESUME_C || t->npu_c >= HEX2_THERM_NPU_RESUME_C); ++i) {
            usleep(200000U);
            t->total_backoff_ms += 200U;
            (void)hex2_thermal_poll(t);
        }
        t->surf_events++;
    } else if (st == HEX2_THERM_SURF && t->surf_enabled) {
        fprintf(stderr, "(thermal-surf: CPU %d C, NPU %d C, backoff %u ms) ", t->cpu_c, t->npu_c, sleep_ms);
        fflush(stderr);
        usleep(sleep_ms * 1000U);
        t->surf_events++;
        t->total_backoff_ms += sleep_ms;
    }
    return st;
}
