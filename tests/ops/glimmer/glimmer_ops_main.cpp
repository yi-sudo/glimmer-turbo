#include "ops/suite.h"
void add_glimmer_rmsnorm(ninfer::test::OpSuite&);
void add_glimmer_fused(ninfer::test::OpSuite&);
void add_glimmer_resadd(ninfer::test::OpSuite&);
void add_glimmer_sigmoid(ninfer::test::OpSuite&);
void add_glimmer_softcap(ninfer::test::OpSuite&);
void add_glimmer_rope(ninfer::test::OpSuite&);
void add_glimmer_sampling(ninfer::test::OpSuite&);
void add_glimmer_embedding(ninfer::test::OpSuite&);
void add_glimmer_api(ninfer::test::OpSuite&);
void add_glimmer_swa(ninfer::test::OpSuite&);
void add_glimmer_selector(ninfer::test::OpSuite&);
void add_glimmer_silu(ninfer::test::OpSuite&);
int main(int argc, char** argv) {
    ninfer::test::OpSuite suite;
    add_glimmer_rmsnorm(suite);
    add_glimmer_fused(suite);
    add_glimmer_resadd(suite);
    add_glimmer_sigmoid(suite);
    add_glimmer_softcap(suite);
    add_glimmer_rope(suite);
    add_glimmer_sampling(suite);
    add_glimmer_embedding(suite);
    add_glimmer_api(suite);
    add_glimmer_swa(suite);
    add_glimmer_selector(suite);
    add_glimmer_silu(suite);
    return suite.main(argc, argv);
}
