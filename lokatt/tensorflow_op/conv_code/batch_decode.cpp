#include <iostream>
#include <fstream>
#include "conv_code.h"
#include "IDS_ch.h"
#include "auxiliary.h"
#include "bcjr.h"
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

vector<uint8_t> stringToVector(const string& line) {
    vector<uint8_t> vec;
    for (char c : line) vec.push_back(c - '0');
    return vec;
}

int main(int argc, char** argv) {

    double pI = 0.0, pD = 0.0, pS = 0.0;
    int q = 4, cw_len = 0, dmax = 0, dmin = 0, M = 1, Z1 = 20000;

    string input_fname, output_fname, cc_fname, dec = "stack";

    for (int i=1; i<argc; i++){
        if (strcmp(argv[i], "-input") == 0) input_fname = string(argv[i+1]);
        if (strcmp(argv[i], "-output") == 0) output_fname = string(argv[i+1]);
        if (strcmp(argv[i], "-cc") == 0) cc_fname = string(argv[i+1]);

        if (strcmp(argv[i], "-dec") == 0) dec = string(argv[i+1]);

        if (strcmp(argv[i], "-pi") == 0) pI = strtod(argv[i+1], nullptr);
        if (strcmp(argv[i], "-pd") == 0) pD = strtod(argv[i+1], nullptr);
        if (strcmp(argv[i], "-ps") == 0) pS = strtod(argv[i+1], nullptr);
        if (strcmp(argv[i], "-dmax") == 0) dmax = atoi(argv[i+1]);
        if (strcmp(argv[i], "-dmin") == 0) dmin = atoi(argv[i+1]);

    }

    IDS_ch ch(q, pI, pD, pS);
    cc_syn_nb cc(cc_fname);

    // load all lines in input file
    // Open input file
    std::ifstream inputFile(input_fname);
    if (!inputFile.is_open()) {
        cerr << "Error: Cannot open input file " << input_fname << std::endl;
        return 1;
    }
    vector<string> allLines;
    string line;
    while (getline(inputFile, line)) allLines.push_back(line);
    inputFile.close();

    // initialization for decoders
    maxs maxS = maxs();
    NodePool np;

    stackParams sp;
    sp.rel_drift.first = (ch.pD == 0) ? 0 : -1;
    sp.rel_drift.second = (ch.pI == 0) ? 0 : 1;
    sp.D_min = (ch.pD == 0) ? 0 : dmin;
    sp.D_max = (ch.pI == 0) ? 0 : dmax;
    sp.maxSteps = 20000;

    bcjrParams bp;
    bp.rel_drift.first = (ch.pD == 0) ? 0 : -1;
    bp.rel_drift.second = (ch.pI == 0) ? 0 : 1;
    bp.D_min = (ch.pD == 0) ? 0 : dmin;
    bp.D_max = (ch.pI == 0) ? 0 : dmax;

    vector<vector<vector<double>>> F = getTransitionLikelihoods(ch, 1, (dec == "stack") ? sp.rel_drift : bp.rel_drift);
    vector<uint8_t> test_offset = stringToVector(allLines[0]);
    cw_len = test_offset.size();
    assert((cw_len - cc.num_term_code_symbols) % cc.c == 0);
    int L = (cw_len - cc.num_term_code_symbols) / cc.c;
    int msg_len = L * cc.b;

    vector<vector<double>> LX = cc.getPx(msg_len, maxS);
    vector<vector<uint8_t>> dec_codewords(allLines.size() / 2, vector<uint8_t>(cw_len, 0));
    if(dec == "stack")
      np = NodePool(Z1, M, cw_len);

    // start batch decoding
    for(int count = 0; count < allLines.size() / 2; count++){
      vector<uint8_t> offset = {};
      vector<uint8_t> y_line = {};
      for (char c : allLines[2 * count]) offset.push_back(static_cast<uint8_t>(c - '0'));
      for (char c : allLines[2 * count + 1]) y_line.push_back(static_cast<uint8_t>(c - '0'));
      vector<vector<uint8_t>> y = {y_line};

      assert(!offset.empty());
      assert(!y[0].empty());
      assert(offset.size() == y[0].size());
      assert(offset.size() == cw_len);

      vector<uint8_t> u_est, c_est;

      if(dec == "bcjr"){
        BCJR_syn_nb bcd(cc, ch, bp, y, offset, F, true, 0);
        u_est = bcd.decode(LX);
        c_est = cc.encode(u_est);
      }
      else if(dec == "stack"){
        auto yp = getPY(ch, y, cc, LX, offset, true, maxS);
        stack_cond sc = {0, 0};
        StackSyn_NB sdd(cc, ch, L, sp, y, offset, F, yp, true);
        node root = node(1, cw_len);
        node term = node(1, cw_len);
        term = sdd.decode(root, sc, np);
        //cout << "term.t = " << term.t << endl;
        u_est.resize(msg_len);
        c_est.resize(cw_len);
        term.get_path(c_est, u_est, cc);
        if(term.t < cw_len)
          c_est = vector<uint8_t>(cw_len, 2);
      }
      dec_codewords[count] = c_est;
    }
    // write c_est to outputFile
    ofstream outputFile(output_fname);
    if (!outputFile.is_open()) {
    cerr << "Error: Cannot open output file " << output_fname << endl;
    return 1;
    }

    for (const auto& innerVec : dec_codewords) {
        for (auto val : innerVec) {
            outputFile << (int)val;
        }
        outputFile << endl;
    }
    outputFile.close();

    return 0;
}
