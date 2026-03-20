#include <iostream>
#include "conv_code.h"


using namespace std;
using json = nlohmann::ordered_json;

int main(int argc, char** argv) {

    string cc_bin_file, cc_nb_json, fname = "temp.json";
    int q, k;


    for (int i=1; i<argc; i++){
        if (strcmp(argv[i], "-q") == 0) q = atoi(argv[i+1]);
        if (strcmp(argv[i], "-binary") == 0) cc_bin_file = string(argv[i+1]);
        if (strcmp(argv[i], "-fname") == 0) fname = string(argv[i+1]);
    }

    cc_syn_nb cc_test(cc_bin_file, q);

    cout << cc_bin_file << " -> " << fname << endl;
    if(!is_file_exist(fname)) {  cc_test.saveToFile(fname, k);}
    cout << "(" << cc_test.c << ", " << cc_test.b << ", K=" << cc_test.K << ", df=" << cc_test.df << ")" << endl;

    return 0;
}

