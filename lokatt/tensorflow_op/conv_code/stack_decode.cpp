//
// Created by ge73wor on 21.02.24.
//

#include <iostream>
#include "conv_code.h"
#include "IDS_ch.h"
#include "auxiliary.h"
#include "stack.h"
#include "node.h"
#include <cstring>
#include <cstdlib>

using namespace std;
using json = nlohmann::ordered_json;


vector<vector<vector<double>>> getTransitionLikelihoods(IDS_ch& ch, int c, pair<int,int>& rd){

    int im = rd.second, dm = rd.first;
    vector<vector<vector<double>>> F(im - dm + 1, vector<vector<double>>((int) pow(ch.q, c)));
    for (int i = 0; i < im - dm + 1; i++)
        for (int j = 0; j < (pow(ch.q, c)); j++)
            F[i][j] = vector<double>(((int) pow(ch.q, (c + i + dm))), 0.0);
    compute_probYX(F, ch, c, rd);

    return F;
}

vector<vector<vector<double>>> getPY(IDS_ch& ch, vector<vector<uint8_t>>& y, cc_syn_nb& cc, vector<vector<double>> LX,
                                     vector<uint8_t>& off_cc, bool use_offset, maxs& maxS){

    // !!!!!!!! NOTE: do not pass LX by reference !!!!!!!!!!!!!!!!!
    // adjust LX for offset
    double tmp = 0.0;
    if(use_offset) {
        for (int ix = 0; ix < off_cc.size(); ix++)
            if (off_cc[ix] != 0) {
                vector<double> temp(ch.q, 0);
                for(int ii = 0; ii < ch.q; ii++)
                  temp[(ii + off_cc[ix]) % ch.q] = LX[ix][ii];
                for(int ii = 0; ii < ch.q; ii++)
                  LX[ix][ii] = temp[ii];
            }
    }
    auto yp = getProbChain(ch, y, LX, maxS);
    return yp;
}

int main(int argc, char** argv) {

    double pI = 0.0, pD = 0.0, pS = 0.0;
    int q = 4, cw_len = 0, dmax = 0, dmin = 0, M = 1, Z1 = 10000;

    vector<uint8_t> offset;
    vector<vector<uint8_t>> y = {{}};

    string fname, dec = "stack";

    for (int i=1; i<argc; i++){
        if (strcmp(argv[i], "-file") == 0)
          fname = string(argv[i+1]);
        if (strcmp(argv[i], "-stack") == 0) dec = "stack";
        if (strcmp(argv[i], "-bcjr") == 0) dec = "bcjr";

        if (strcmp(argv[i], "-pi") == 0) pI = strtod(argv[i+1], nullptr);
        if (strcmp(argv[i], "-pd") == 0) pD = strtod(argv[i+1], nullptr);
        if (strcmp(argv[i], "-ps") == 0) pS = strtod(argv[i+1], nullptr);
        if (strcmp(argv[i], "-dmax") == 0) dmax = atoi(argv[i+1]);
        if (strcmp(argv[i], "-dmin") == 0) dmin = atoi(argv[i+1]);

        if (strcmp(argv[i], "-offset") == 0 && offset.empty()) {
          string offset_str = argv[i + 1];
          for (char c : offset_str) {
            offset.push_back(static_cast<uint8_t>(c - '0'));
          }
        }

        if (strcmp(argv[i], "-rec") == 0 && y[0].empty()) {
          string rec_str = argv[i + 1];
          for (char c : rec_str) {
            y[0].push_back(static_cast<uint8_t>(c - '0'));
          }
        }

      }

    assert(!offset.empty());
    assert(!y[0].empty());

    IDS_ch ch(q, pI, pD, pS);
    cc_syn_nb cc(fname);

    cw_len = offset.size();
    int L = (cw_len - cc.num_term_code_symbols) / cc.c;
    int msg_len = L * cc.b;

    assert((cw_len - cc.num_term_code_symbols) % cc.c == 0);

    maxs maxS = maxs();
    vector<vector<double>> LX = cc.getPx(msg_len, maxS);

    // ---- storage variables for stack decoding ----
    NodePool np = NodePool(Z1, M, cw_len);

    stackParams sp;
    sp.rel_drift.first = (ch.pD == 0) ? 0 : -1;
    sp.rel_drift.second = (ch.pI == 0) ? 0 : 1;
    sp.D_min = (ch.pD == 0) ? 0 : dmin;
    sp.D_max = (ch.pI == 0) ? 0 : dmax;
    sp.maxSteps = 100;
    
    vector<vector<vector<double>>> F = getTransitionLikelihoods(ch, 1, sp.rel_drift);
    auto yp = getPY(ch, y, cc, LX, offset, true, maxS);

    stack_cond sc = {0, 0};
    StackSyn_NB sdd(cc, ch, L, sp, y, offset, F, yp, true);
    node root = node(1, cw_len);
    node term = node(1, cw_len);
    vector<uint8_t> u_est(msg_len);
    vector<uint8_t> c_est(cw_len);

    term = sdd.decode(root, sc, np);
    term.get_path(c_est, u_est, cc);
    //c_est.resize(term.t);
    //u_est.resize((term.t - cc.num_term_code_symbols) * cc.b / cc.c);

    /// Erasure handling -> fill up u_est with random bits
    //for(int ji = (term.t - cc.num_term_code_symbols) * cc.b / cc.c; ji < msg_len; ji++)
    //    u_est[ji] = rand() % ch.q;

    cout << "u_est: ";
    for(auto cn : u_est)     cout << (int) cn << " ";
    cout << endl;

    cout << "c_est: ";
    for(auto cn : c_est)     cout << (int) cn << " ";
    cout << endl;

    return 0;
}
