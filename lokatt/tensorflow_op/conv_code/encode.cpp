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
    vector<uint8_t> rand_msg;

    for (int i=1; i<argc; i++){
        if (strcmp(argv[i], "-file") == 0) cc_nb_json = string(argv[i+1]);

        if (strcmp(argv[i], "-msg") == 0) {
          string msg_str = argv[i + 1];
          for (char c : msg_str) {
            rand_msg.push_back(static_cast<uint8_t>(c - '0'));
          }
        }

    }

    if (rand_msg.empty())
        rand_msg = {1, 2, 0, 3, 0, 1};

    cc_syn_nb cc_test2(cc_nb_json);
    vector<uint8_t> cw2 = cc_test2.encode(rand_msg);

    //cout << "cw: ";
    for(auto cn : cw2)     cout << (int) cn << " ";
    cout << endl;

    return 0;
}
