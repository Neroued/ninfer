#include "ops/suite.h"

void add_candidate_selector_cases(ninfer::test::OpSuite&);
void add_verification_width_cases(ninfer::test::OpSuite&);
void add_vocabulary_cases(ninfer::test::OpSuite&);
void add_vocabulary_sparse_cases(ninfer::test::OpSuite&);

int main(int argc, char** argv) {
    ninfer::test::OpSuite suite;
    add_vocabulary_cases(suite);
    add_verification_width_cases(suite);
    add_vocabulary_sparse_cases(suite);
    add_candidate_selector_cases(suite);
    return suite.main(argc, argv);
}
