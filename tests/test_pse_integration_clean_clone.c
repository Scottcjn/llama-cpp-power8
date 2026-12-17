/*
 * ggml-pse-integration.h must compile, link and run from a clean clone of this
 * repository, where the optional headers (RAM coffers, vcipher collapse,
 * symbolic gate, neuromorphic routing, symbolic bridge) are not present.
 * PSE_NO_OPTIONAL forces the fallbacks even if those headers are on the path.
 */
#define PSE_NO_OPTIONAL 1
#include "ggml-pse-integration.h"

#include <stdio.h>

#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #cond); return 1; } } while (0)

int main(void) {
    float q[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    CHECK(!pse_is_enabled());            /* not initialized yet */
    CHECK(pse_init() == 0);
    CHECK(g_pse_global.initialized);
    CHECK(pse_init() == 0);              /* second call is a no-op */

    /* Features whose headers are absent must report as disabled. */
    CHECK(!g_pse_global.powerlisp_enabled);
    CHECK(!g_pse_global.neuromorphic_enabled);
    CHECK(g_pse_global.numa_nodes == 0);

    /* Fallbacks: always collapse, single default coffer. */
    CHECK(pse_should_collapse_gated(64, 1, 0, 0));
    CHECK(pse_cognitive_route(q, 4) == 0);

    pse_print_startup_banner();
    pse_print_all_stats();
    puts("PASS");
    return 0;
}
