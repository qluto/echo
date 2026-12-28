// Power / CPU / GPU / memory sampler that needs no sudo.
//   clang -O2 -o sampler sampler.c -framework CoreFoundation -framework IOKit -lIOReport
//   sampler <interval_ms> <seconds> [pid...]
// One CSV row per interval. System-wide energy comes from IOReport's "Energy Model"
// (the counters powermetrics reads), per-process numbers from proc_pid_rusage
// (CPU time, CPU energy, footprint) and the IORegistry (Metal GPU time).
#include <CoreFoundation/CoreFoundation.h>
#include <IOKit/IOKitLib.h>
#include <libproc.h>
#include <mach/mach_time.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <time.h>
#include <unistd.h>

typedef struct IOReportSubscription *SubRef;
extern CFMutableDictionaryRef IOReportCopyChannelsInGroup(CFStringRef, CFStringRef, uint64_t, uint64_t, uint64_t);
extern void IOReportMergeChannels(CFMutableDictionaryRef, CFMutableDictionaryRef, CFTypeRef);
extern SubRef IOReportCreateSubscription(void *, CFMutableDictionaryRef, CFMutableDictionaryRef *, uint64_t, CFTypeRef);
extern CFDictionaryRef IOReportCreateSamples(SubRef, CFMutableDictionaryRef, CFTypeRef);
extern CFDictionaryRef IOReportCreateSamplesDelta(CFDictionaryRef, CFDictionaryRef, CFTypeRef);
extern CFStringRef IOReportChannelGetGroup(CFDictionaryRef);
extern CFStringRef IOReportChannelGetSubGroup(CFDictionaryRef);
extern CFStringRef IOReportChannelGetChannelName(CFDictionaryRef);
extern CFStringRef IOReportChannelGetUnitLabel(CFDictionaryRef);
extern int64_t IOReportSimpleGetIntegerValue(CFDictionaryRef, int32_t);
extern int32_t IOReportStateGetCount(CFDictionaryRef);
extern CFStringRef IOReportStateGetNameForIndex(CFDictionaryRef, int32_t);
extern int64_t IOReportStateGetResidency(CFDictionaryRef, int32_t);

static void str(CFStringRef s, char *b, size_t n) { b[0] = 0; if (s) CFStringGetCString(s, b, n, kCFStringEncodingUTF8); }

// Metal GPU time (ns) of `pid`, summed over its user clients.
static uint64_t gpu_ns(int pid) {
  uint64_t total = 0; io_iterator_t it; io_registry_entry_t acc;
  if (IOServiceGetMatchingServices(kIOMainPortDefault, IOServiceMatching("IOAccelerator"), &it)) return 0;
  while ((acc = IOIteratorNext(it))) {
    io_iterator_t kids; io_registry_entry_t k;
    if (!IORegistryEntryGetChildIterator(acc, kIOServicePlane, &kids)) {
      while ((k = IOIteratorNext(kids))) {
        CFStringRef c = IORegistryEntryCreateCFProperty(k, CFSTR("IOUserClientCreator"), NULL, 0);
        char b[128]; int p = -1; str(c, b, sizeof b); if (c) CFRelease(c);
        if (sscanf(b, "pid %d,", &p) == 1 && p == pid) {
          CFArrayRef u = IORegistryEntryCreateCFProperty(k, CFSTR("AppUsage"), NULL, 0);
          for (CFIndex i = 0; u && i < CFArrayGetCount(u); i++) {
            CFNumberRef v = CFDictionaryGetValue(CFArrayGetValueAtIndex(u, i), CFSTR("accumulatedGPUTime"));
            uint64_t ns = 0; if (v) CFNumberGetValue(v, kCFNumberSInt64Type, &ns); total += ns;
          }
          if (u) CFRelease(u);
        }
        IOObjectRelease(k);
      }
      IOObjectRelease(kids);
    }
    IOObjectRelease(acc);
  }
  IOObjectRelease(it);
  return total;
}

static double unit_to_mj(const char *u) {
  if (strstr(u, "nJ")) return 1e-6; if (strstr(u, "uJ")) return 1e-3; if (strstr(u, "mJ")) return 1; return 0;
}

typedef struct { double cpu, gpu, dram, ane, gpu_active, gpu_total; } Sys;
static int verbose;
static Sys read_delta(CFDictionaryRef d) {
  Sys s = {0}; CFArrayRef a = CFDictionaryGetValue(d, CFSTR("IOReportChannels"));
  for (CFIndex i = 0; a && i < CFArrayGetCount(a); i++) {
    CFDictionaryRef c = CFArrayGetValueAtIndex(a, i);
    char g[64], sg[96], n[96], u[32];
    str(IOReportChannelGetGroup(c), g, 64); str(IOReportChannelGetSubGroup(c), sg, 96);
    str(IOReportChannelGetChannelName(c), n, 96); str(IOReportChannelGetUnitLabel(c), u, 32);
    if (!strcmp(g, "Energy Model")) {
      double mj = IOReportSimpleGetIntegerValue(c, 0) * unit_to_mj(u);
      if (verbose) fprintf(stderr, "%s | %s | %s | %.3f mJ\n", g, n, u, mj);
      if (!strcmp(n, "CPU Energy")) s.cpu += mj; else if (!strcmp(n, "GPU Energy")) s.gpu += mj;
      else if (!strncmp(n, "DRAM", 4)) s.dram += mj; else if (!strncmp(n, "ANE", 3)) s.ane += mj;
    } else if (!strcmp(sg, "GPU Performance States") && !strcmp(n, "GPUPH")) {
      for (int k = 0; k < IOReportStateGetCount(c); k++) {
        char st[32]; str(IOReportStateGetNameForIndex(c, k), st, 32);
        double r = IOReportStateGetResidency(c, k);
        if (verbose) fprintf(stderr, "GPUPH %s %.0f\n", st, r);
        s.gpu_total += r; if (strcmp(st, "OFF") && strcmp(st, "IDLE")) s.gpu_active += r;
      }
    }
  }
  return s;
}

static double now(void) { struct timespec t; clock_gettime(CLOCK_REALTIME, &t); return t.tv_sec + t.tv_nsec / 1e9; }

int main(int argc, char **argv) {
  int ms = argc > 1 ? atoi(argv[1]) : 1000; double secs = argc > 2 ? atof(argv[2]) : 10;
  int np = argc > 3 ? argc - 3 : 0; if (np > 8) np = 8; int pids[8];
  for (int i = 0; i < np; i++) pids[i] = atoi(argv[3 + i]);
  verbose = getenv("VERBOSE") != NULL;
  mach_timebase_info_data_t tb; mach_timebase_info(&tb); double tick = (double)tb.numer / tb.denom / 1e9;
  CFMutableDictionaryRef ch = IOReportCopyChannelsInGroup(CFSTR("Energy Model"), NULL, 0, 0, 0);
  CFMutableDictionaryRef g = IOReportCopyChannelsInGroup(CFSTR("GPU Stats"), CFSTR("GPU Performance States"), 0, 0, 0);
  if (g) IOReportMergeChannels(ch, g, NULL);
  CFMutableDictionaryRef sub = NULL; SubRef s = IOReportCreateSubscription(NULL, ch, &sub, 0, NULL);
  if (!s) { fprintf(stderr, "IOReport subscription failed\n"); return 1; }
  printf("t,dt,sys_cpu_mw,sys_gpu_mw,sys_dram_mw,sys_ane_mw,sys_gpu_active");
  for (int i = 0; i < np; i++) printf(",p%d_cpu_pct,p%d_cpu_mw,p%d_gpu_pct,p%d_footprint_mb,p%d_wakeups_s", i, i, i, i, i);
  printf("\n"); setlinebuf(stdout);
  CFDictionaryRef prev = IOReportCreateSamples(s, sub, NULL); double t0 = now(), tp = t0;
  struct rusage_info_v6 r0[8], r1[8]; uint64_t g0[8], g1[8];
  for (int i = 0; i < np; i++) { memset(&r0[i], 0, sizeof r0[i]); proc_pid_rusage(pids[i], RUSAGE_INFO_V6, (rusage_info_t *)&r0[i]); g0[i] = gpu_ns(pids[i]); }
  while (now() - t0 < secs) {
    usleep(ms * 1000);
    CFDictionaryRef cur = IOReportCreateSamples(s, sub, NULL); double t = now(), dt = t - tp;
    CFDictionaryRef d = IOReportCreateSamplesDelta(prev, cur, NULL); Sys y = read_delta(d);
    printf("%.3f,%.3f,%.0f,%.0f,%.0f,%.0f,%.4f", t, dt, y.cpu / dt, y.gpu / dt, y.dram / dt, y.ane / dt, y.gpu_total ? y.gpu_active / y.gpu_total : 0);
    int alive = 1;
    for (int i = 0; i < np; i++) {
      if (proc_pid_rusage(pids[i], RUSAGE_INFO_V6, (rusage_info_t *)&r1[i])) { alive = 0; break; }
      g1[i] = gpu_ns(pids[i]);
      double cpu = (r1[i].ri_user_time + r1[i].ri_system_time - r0[i].ri_user_time - r0[i].ri_system_time) * tick;
      double wk = (double)(r1[i].ri_pkg_idle_wkups + r1[i].ri_interrupt_wkups - r0[i].ri_pkg_idle_wkups - r0[i].ri_interrupt_wkups);
      printf(",%.2f,%.1f,%.2f,%.1f,%.0f", 100 * cpu / dt, (r1[i].ri_energy_nj - r0[i].ri_energy_nj) / 1e6 / dt,
             g1[i] >= g0[i] ? 100 * (g1[i] - g0[i]) / 1e9 / dt : 0, r1[i].ri_phys_footprint / 1048576.0, wk / dt);
      r0[i] = r1[i]; g0[i] = g1[i];
    }
    printf("\n"); CFRelease(d); CFRelease(prev); prev = cur; tp = t;
    if (!alive) break;
  }
  return 0;
}
