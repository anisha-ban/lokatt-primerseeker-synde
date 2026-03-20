//
// Created by ge73wor on 21.02.24.
//

#include <iostream>
#include "conv_code.h"
#include <cstring>
#include <cstdlib>

using namespace std;
using json = nlohmann::ordered_json;

int main(int argc, char** argv) {

    string cc_nb_json = "syndrome_JSON/cc_3_2_4.json"; // default
    vector<uint8_t> cw;

    for (int i=1; i<argc; i++){
        if (strcmp(argv[i], "-file") == 0) cc_nb_json = string(argv[i+1]);

        if (strcmp(argv[i], "-cw") == 0) {
          string cw_str = argv[i + 1];
          for (char c : cw_str) {
            cw.push_back(static_cast<uint8_t>(c - '0'));
          }
        }

    }

    assert(!cw.empty());

    cc_syn_nb cc(cc_nb_json);

    vector<uint8_t> info((cw.size() - cc.num_term_code_symbols) * cc.b / cc.c,0);
    cc.get_info_vec(cw, info);

    for(auto cn : info)     cout << (int) cn;
    cout << endl;

    return 0;
}
