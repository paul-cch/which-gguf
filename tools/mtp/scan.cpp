// Print one bounded header report per build. Pass every split part in order.
#include "directory.h"
#include <iostream>

int main(int argc, char ** argv) {
    nextn::Directory report;
    if (!nextn::inspect(argc-1, argv+1, report)) return 1;
    report.print(std::cout);
    return 0;
}
