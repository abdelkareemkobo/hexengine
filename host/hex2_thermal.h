#ifndef HEX2_THERMAL_H
#define HEX2_THERMAL_H

#include <stdint.h>

#define HEX2_THERMAL_MAX_ZONES 128

#define HEX2_THERM_CPU_SURF_C   78
#define HEX2_THERM_NPU_SURF_C   70
#define HEX2_THERM_CPU_GUARD_C  83
#define HEX2_THERM_NPU_GUARD_C  73
#define HEX2_THERM_CPU_RESUME_C 78
#define HEX2_THERM_NPU_RESUME_C 68

typedef enum {
    HEX2_THERM_COOL  = 0,
    HEX2_THERM_SURF  = 1,
    HEX2_THERM_GUARD = 2,
} hex2_thermal_state_t;

typedef struct {
    int fd;
    uint8_t kind; /* 0 = cpu, 1 = npu, 2 = gpu */
} hex2_thermal_zone_t;

typedef struct {
    hex2_thermal_zone_t zones[HEX2_THERMAL_MAX_ZONES];
    int n_zones;
    int inited;
    int surf_enabled; /* default 1; disabled via HEX2_THERMAL_SURF=0 */
    int cpu_c;        /* hottest cpu-* zone in deg C, or -1 */
    int npu_c;        /* hottest nsp* / npu* zone in deg C, or -1 */
    int gpu_c;        /* hottest gpuss* zone in deg C, or -1 */
    uint64_t surf_events;
    uint64_t total_backoff_ms;
} hex2_thermal_t;

/* Initialize thermal zone cache from /sys/class/thermal (or custom sysfs_dir). */
void hex2_thermal_init(hex2_thermal_t *t);
void hex2_thermal_init_dir(hex2_thermal_t *t, const char *sysfs_dir);
void hex2_thermal_close(hex2_thermal_t *t);

/* Poll all cached zone fds via pread() (zero directory walks). Returns 0 if any zone read. */
int hex2_thermal_poll(hex2_thermal_t *t);

/* Pure policy evaluation for given temperatures.
 * Sets *sleep_ms (0 when cool, 50..250 ms during soft surf, 200 ms for guard) and
 * *gemm_thread_cap (0 = uncapped, 4..6 when thermally constrained). */
hex2_thermal_state_t hex2_thermal_surf_eval(int cpu_c, int npu_c, int gpu_c,
                                            uint32_t *sleep_ms, uint32_t *gemm_thread_cap);

/* Poll + apply soft thermal surf backoff (when surf_enabled) or hard thermal guard (<85 C CPU / <75 C NPU).
 * Logs cleanly to stderr only when triggered. Optional outputs receive recommended backoff / thread cap. */
hex2_thermal_state_t hex2_thermal_surf_check(hex2_thermal_t *t,
                                             uint32_t *out_sleep_ms,
                                             uint32_t *out_gemm_cap);

#endif /* HEX2_THERMAL_H */
