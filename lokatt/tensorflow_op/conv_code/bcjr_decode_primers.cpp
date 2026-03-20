
//
// Created by ge73wor on 21.02.24.
//

#include <iostream>
#include "conv_code.h"
#include "IDS_ch.h"
#include "auxiliary.h"
#include "bcjr.h"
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

int main(int argc, char** argv) {

    double pI = 0.0, pD = 0.0, pS = 0.0;
    int q = 4, cw_len = 0, primer_len = 0, dmax = 0, dmin = 0;

    vector<uint8_t> offset, fwd_primer, bck_primer;
    vector<vector<uint8_t>> y = {{}};

    string fname;

    for (int i=1; i<argc; i++){
        if (strcmp(argv[i], "-file") == 0)
          fname = string(argv[i+1]);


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

        if (strcmp(argv[i], "-fprim") == 0 && fwd_primer.empty()) {
          string rec_str = argv[i + 1];
          for (char c : rec_str) {
            fwd_primer.push_back(static_cast<uint8_t>(c - '0'));
          }
        }

        if (strcmp(argv[i], "-bprim") == 0 && bck_primer.empty()) {
          string rec_str = argv[i + 1];
          for (char c : rec_str) {
            bck_primer.push_back(static_cast<uint8_t>(c - '0'));
          }
        }

      }

    assert(!offset.empty());
    assert(!y[0].empty());
    assert(!fwd_primer.empty());
    assert(!bck_primer.empty());
    assert(bck_primer.size() == fwd_primer.size());

    cw_len = offset.size();
    primer_len = fwd_primer.size();

    IDS_ch ch(q, pI, pD, pS);

    cc_syn_nb cc(fname);

    assert((cw_len - cc.num_term_code_symbols) % cc.c == 0);
    int msg_len = (cw_len - cc.num_term_code_symbols) * cc.b / cc.c;

    maxs maxS = maxs();

    vector<vector<double>> LX = cc.getPx(msg_len, maxS);

    bcjrParams bp;
    bp.rel_drift.first = (ch.pD == 0) ? 0 : -1;
    bp.rel_drift.second = (ch.pI == 0) ? 0 : 1;
    bp.D_min = (ch.pD == 0) ? 0 : dmin;
    bp.D_max = (ch.pI == 0) ? 0 : dmax;

    //cout << "\ndmin: " << bp.D_min << ", dmax: " << bp.D_max << endl;

    vector<vector<vector<double>>> F = getTransitionLikelihoods(ch, 1, bp.rel_drift);

    BCJR_syn_nb bcd(cc, ch, bp, y, offset, F, true, primer_len);

    vector<uint8_t> u_est = bcd.decode(LX, fwd_primer, bck_primer);
    vector<uint8_t> c_est = cc.encode(u_est);

    cout << "u_est: ";
    for(auto cn : u_est)     cout << (int) cn << " ";
    cout << endl;

    cout << "c_est: ";
    for(auto cn : c_est)     cout << (int) cn << " ";
    cout << endl;

    return 0;
}
