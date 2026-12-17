/*
 * GGML PSE Integration - Master Header for POWER8/9
 * Elyan Labs 2025
 *
 * COMPLETE INTEGRATION including:
 * - Vec_perm non-bijunctive collapse
 * - PowerLISP symbolic layer
 * - Neuromorphic cognitive routing
 */

#ifndef GGML_PSE_INTEGRATION_H
#define GGML_PSE_INTEGRATION_H

#include <stdio.h>
#include <stdbool.h>
#include <stdlib.h>
#include <stdint.h>

/* ═══════════════════════════════════════════════════════════════════════════
 * PSE COMPONENT INCLUDES
 * ═══════════════════════════════════════════════════════════════════════════ */

/*
 * Optional components. These headers are NOT part of this repository: most are
 * published in github.com/Scottcjn/ram-coffers (AGPL-3.0-or-later, a different
 * license from this Apache-2.0 repository). Each one is used when it is on the
 * include path and replaced by a no-op fallback when it is not, so this header
 * compiles from a clean clone. Define PSE_NO_OPTIONAL to force the fallbacks,
 * or predefine a PSE_HAVE_* macro on compilers without __has_include.
 */
#if !defined(PSE_NO_OPTIONAL) && defined(__has_include)
#  if !defined(PSE_HAVE_VCIPHER) && __has_include("ggml-vcipher-collapse.h")
#    define PSE_HAVE_VCIPHER 1
#  endif
#  if !defined(PSE_HAVE_COFFERS) && __has_include("ggml-ram-coffers.h")
#    define PSE_HAVE_COFFERS 1
#  endif
#  if !defined(PSE_HAVE_SYMBOLIC_GATE) && __has_include("ggml-pse-symbolic-gate.h")
#    define PSE_HAVE_SYMBOLIC_GATE 1
#  endif
#  if !defined(PSE_HAVE_NEUROMORPHIC) && __has_include("ggml-neuromorphic-coffers.h")
#    define PSE_HAVE_NEUROMORPHIC 1
#  endif
#  if !defined(PSE_HAVE_SYMBOLIC_BRIDGE) && __has_include("ggml-symbolic-neural-bridge.h")
#    define PSE_HAVE_SYMBOLIC_BRIDGE 1
#  endif
#endif

/* Core PSE components */
#include "power8-compat.h"
#include "ggml-p9-collapse.h"         /* POWER9 paths; otherwise includes ggml-intelligent-collapse.h + ggml-topk-collapse-vsx.h */
#ifdef PSE_HAVE_VCIPHER
#include "ggml-vcipher-collapse.h"     /* Hardware crypto collapse (ISA 2.07 vcipher) */
#endif
#include "pse-entropy-burst.h"
#ifdef PSE_HAVE_COFFERS
#include "ggml-ram-coffers.h"
#endif
#include "ggml-dcbt-resident.h"
#include "ggml-sparse-softmax.h"  /* Skip-before-softmax pruning */

/* PowerLISP symbolic integration (optional, see above) */
#ifdef PSE_HAVE_SYMBOLIC_GATE
#include "ggml-pse-symbolic-gate.h"
#endif
#ifdef PSE_HAVE_NEUROMORPHIC
#include "ggml-neuromorphic-coffers.h"
#endif
#ifdef PSE_HAVE_SYMBOLIC_BRIDGE
#include "ggml-symbolic-neural-bridge.h"
#endif

/* ═══════════════════════════════════════════════════════════════════════════
 * PSE VERSION - Now includes PowerLISP
 * ═══════════════════════════════════════════════════════════════════════════ */

#define PSE_VERSION_MAJOR 4
#define PSE_VERSION_MINOR 0
#define PSE_VERSION_PATCH 0
#define PSE_VERSION_STRING "4.0.0-vcipher"

/* Alias constants */
#define PSE_TOPK_DEFAULT INTELLIGENT_COLLAPSE_TOP_K
#define PSE_AMPLIFY_DEFAULT INTELLIGENT_COLLAPSE_AMPLIFY
#define PSE_PRUNE_THRESHOLD 0.01f
#define PSE_ENTROPY_STRENGTH PSE_BURST_STRENGTH

/* ═══════════════════════════════════════════════════════════════════════════
 * PSE STATE STRUCTURES
 * ═══════════════════════════════════════════════════════════════════════════ */

/* PSE collapse state */
typedef struct {
    int topk;
    float amplify_factor;
    float prune_threshold;
    float entropy_strength;
    int burst_interval;
    uint64_t token_count;
    uint64_t last_entropy;
} pse_collapse_state_t;

/* Global PSE state */
typedef struct {
    bool initialized;
    bool enabled;
    bool powerlisp_enabled;     /* NEW: Symbolic layer active */
    bool neuromorphic_enabled;  /* NEW: Cognitive routing active */
    int numa_nodes;
    size_t total_ram_gb;
    const char* arch_name;
} pse_global_state_t;

/* Global state instances */
#ifdef __cplusplus
extern "C" {
#endif
extern pse_collapse_state_t g_pse_state;
extern pse_global_state_t g_pse_global;
#ifdef __cplusplus
}
#endif

/* ═══════════════════════════════════════════════════════════════════════════
 * POWERLISP SYMBOLIC GATING
 *
 * Instead of collapsing EVERY softmax, use symbolic rules to decide WHEN
 * ═══════════════════════════════════════════════════════════════════════════ */

/*
 * Wrapper for collapse decision that uses symbolic gating
 */
static inline bool pse_should_collapse_gated(
    int ne00,           /* Attention window */
    int ne01,           /* Batch size */
    int head_id,
    int position
) {
    /* If PowerLISP disabled, always collapse */
    if (!g_pse_global.powerlisp_enabled) {
        return true;
    }

#ifdef PSE_HAVE_SYMBOLIC_GATE
    /* Use symbolic gate rules */
    return pse_should_collapse(ne00, ne01, head_id, position);
#else
    /* Symbolic gate not built in: always collapse */
    (void)ne00; (void)ne01; (void)head_id; (void)position;
    return true;
#endif
}

/* ═══════════════════════════════════════════════════════════════════════════
 * NEUROMORPHIC COGNITIVE ROUTING
 * ═══════════════════════════════════════════════════════════════════════════ */

/*
 * Route attention to appropriate cognitive function
 */
static inline int pse_cognitive_route(const float* query_embed, int embed_dim __attribute__((unused))) {
    if (!g_pse_global.neuromorphic_enabled) {
        return 0;  /* Default coffer */
    }

#if defined(PSE_HAVE_COFFERS) || defined(PSE_HAVE_NEUROMORPHIC)
    /* Use neuromorphic routing */
    return route_to_coffer(query_embed);
#else
    /* Coffers not built in: one default coffer */
    (void)query_embed;
    return 0;
#endif
}

/* ═══════════════════════════════════════════════════════════════════════════
 * INITIALIZATION
 * ═══════════════════════════════════════════════════════════════════════════ */

static inline void pse_print_banner(void) {
    fprintf(stderr, "\nPSE Vec_Perm Collapse Active - POWER8 S824\n");
    fprintf(stderr, " - Top-K: %d | Amplify: %.2f | Entropy: mftb\n",
           INTELLIGENT_COLLAPSE_TOP_K, (double)INTELLIGENT_COLLAPSE_AMPLIFY);
#ifdef PSE_HAVE_COFFERS
    fprintf(stderr, " - RAM Coffers: ENABLED | NUMA-aware weight banking\n");
#else
    fprintf(stderr, " - RAM Coffers: not built in\n");
#endif
    if (g_pse_global.powerlisp_enabled) {
        fprintf(stderr, " - PowerLISP Symbolic: ENABLED | Tetranary logic\n");
    }
    if (g_pse_global.neuromorphic_enabled) {
        fprintf(stderr, " - Neuromorphic Routing: ENABLED | Brain hemisphere mapping\n");
    }
    fprintf(stderr, "\n");
}

static inline void intelligent_collapse_init(void) {
    /* Initialize collapse stats */
}

static inline bool pse_env_disable(void) {
    const char * v = getenv("GGML_PSE_DISABLE");
    if (v && (v[0] == 0x31 || v[0] == 0x74 || v[0] == 0x54 || v[0] == 0x79 || v[0] == 0x59)) {
        return true;
    }
    return false;
}

static inline bool pse_env_disable_powerlisp(void) {
    const char * v = getenv("GGML_PSE_NO_POWERLISP");
    if (v && (v[0] == 0x31 || v[0] == 0x74 || v[0] == 0x54 || v[0] == 0x79 || v[0] == 0x59)) {
        return true;
    }
    return false;
}

/* Check if PSE is currently enabled */
static inline bool pse_is_enabled(void) {
    return g_pse_global.initialized && g_pse_global.enabled;
}

static inline int pse_init(void) {
    if (g_pse_global.initialized) return 0;
    g_pse_global.enabled = true;
    g_pse_global.powerlisp_enabled = true;
    g_pse_global.neuromorphic_enabled = true;

    if (pse_env_disable()) {
        g_pse_global.enabled = false;
    }

    if (pse_env_disable_powerlisp()) {
        g_pse_global.powerlisp_enabled = false;
        g_pse_global.neuromorphic_enabled = false;
    }

    /* Features whose headers are not built in are reported as disabled. */
#if !defined(PSE_HAVE_SYMBOLIC_GATE) && !defined(PSE_HAVE_SYMBOLIC_BRIDGE)
    g_pse_global.powerlisp_enabled = false;
#endif
#if !defined(PSE_HAVE_COFFERS) && !defined(PSE_HAVE_NEUROMORPHIC)
    g_pse_global.neuromorphic_enabled = false;
#endif

#ifdef __powerpc__
    g_pse_global.arch_name = "POWER8/9";
    if (g_pse_global.enabled) {
#ifdef PSE_HAVE_COFFERS
        coffer_init_numa();
        /* Count initialized coffers */
        for (int i = 0; i < MAX_COFFERS; i++) {
            if (g_coffers[i].numa_node >= 0) {
                g_pse_global.numa_nodes++;
                /* Convert bytes to GB */
                g_pse_global.total_ram_gb += g_coffers[i].mmap_size / (1024ULL * 1024 * 1024);
            }
        }
#endif
        intelligent_collapse_init();

        /* Initialize PowerLISP symbolic layer */
#ifdef PSE_HAVE_SYMBOLIC_BRIDGE
        if (g_pse_global.powerlisp_enabled) {
            init_symbolic_neural_bridge();
        }
#endif
    }
#endif
    g_pse_global.initialized = true;
    return 0;
}

static inline void pse_print_startup_banner(void) {
    fprintf(stderr, "\n════════════════════════════════════════════════════════════════\n");
    if (!g_pse_global.enabled) {
        fprintf(stderr, "  PSE Module Disabled\n");
        fprintf(stderr, "════════════════════════════════════════════════════════════════\n\n");
        return;
    }
#ifdef PSE_HAVE_VCIPHER
    fprintf(stderr, "  POWER8 PSE v%s - vcipher HARDWARE CRYPTO COLLAPSE\n", PSE_VERSION_STRING);
#else
    fprintf(stderr, "  POWER8 PSE v%s\n", PSE_VERSION_STRING);
#endif
    fprintf(stderr, "────────────────────────────────────────────────────────────────\n");
#ifdef PSE_HAVE_VCIPHER
    fprintf(stderr, "   - Hebbian vcipher collapse: ACTIVE (ISA 2.07 hw crypto)\n");
#else
    fprintf(stderr, "   - Hebbian vec_perm collapse: ACTIVE\n");
#endif
#ifdef PSE_HAVE_COFFERS
    fprintf(stderr, "   - NUMA neuromorphic coffers: ACTIVE\n");
#else
    fprintf(stderr, "   - NUMA coffers: not built in\n");
#endif
    fprintf(stderr, "   - Cache prefetch helpers (dcbt): included\n");
    fprintf(stderr, "   - IBM MASS vsexp/vstanh: ACTIVE\n");
    if (g_pse_global.powerlisp_enabled) {
        fprintf(stderr, "   - PowerLISP Symbolic Layer: ACTIVE\n");
        fprintf(stderr, "   - Tetranary Logic (4-state): ACTIVE\n");
        fprintf(stderr, "   - Neural ↔ Symbolic Bridge: ACTIVE\n");
    }
    if (g_pse_global.neuromorphic_enabled) {
        fprintf(stderr, "   - Cognitive Hemisphere Routing: ACTIVE\n");
    }
    fprintf(stderr, "════════════════════════════════════════════════════════════════\n\n");
    pse_print_banner();
#ifdef PSE_HAVE_VCIPHER
    vcipher_collapse_banner();
#endif
    fprintf(stderr, "PSE Burst Entropy Active\n");
    fprintf(stderr, " - Interval: %d | Strength: %.3f | TopK: %d\n",
           PSE_BURST_INTERVAL, (double)PSE_BURST_STRENGTH, PSE_TOPK_ENTROPY);
    fprintf(stderr, "\n");
#if defined(__powerpc__) && defined(PSE_HAVE_COFFERS)
    if (g_coffers_initialized) {
        coffer_print_stats();
    }
#endif
}

/* ═══════════════════════════════════════════════════════════════════════════
 * STATISTICS REPORTING
 * ═══════════════════════════════════════════════════════════════════════════ */

static inline void pse_print_all_stats(void) {
#ifdef PSE_HAVE_SYMBOLIC_GATE
    /* Symbolic gate stats */
    pse_gate_report();
#endif

#ifdef PSE_HAVE_SYMBOLIC_BRIDGE
    /* Symbolic bridge stats */
    if (g_pse_global.powerlisp_enabled) {
        print_bridge_stats();
    }
#endif

    /* Coffer stats */
#if defined(__powerpc__) && defined(PSE_HAVE_COFFERS)
    if (g_coffers_initialized) {
        coffer_print_stats();
    }
#endif
}

#endif /* GGML_PSE_INTEGRATION_H */
