#ifndef STACK_SOFT_BCJR_FAST_H
#define STACK_SOFT_BCJR_FAST_H

#include "conv_code.h"
#include "auxiliary.h"


struct bcjrParams{
    pair<int,int> rel_drift;
    int D_min, D_max;
};

class BCJR_syn_nb{

    cc_syn_nb cc;
    IDS_ch ch;
    bcjrParams bp;
    maxs maxS;
    int L, M, cw_len, primer_len;

    vector<uint8_t> off, fwd_primer, bck_primer;
    vector<vector<uint8_t>>& y;
    vector<uint32_t> numStates;
    vector<set<uint32_t>> possibleSynStates_term;
    vector<int> numInputs;
    vector<vector<vector<vector<double>>>> AF;

    vector<int> yLen, numDriftStates; // # drift states at time t, # outgoing drift edges per state at time t
    vector<vector<int>> D_max, D_min;

public:
    BCJR_syn_nb(cc_syn_nb& c1, IDS_ch& ch1, bcjrParams& bp1, vector<vector<uint8_t>> &y,
                             vector<uint8_t>& off1, vector<vector<vector<double>>> &F1, bool use_offset, int primer_len);

    vector<vector<double>> getLLRs(vector<vector<double>> &LX);
    vector<vector<double>> getLLRs(vector<vector<double>> &LX, vector<uint8_t>& fwd_primer, vector<uint8_t>& bck_primer);
    vector<uint8_t> decode(vector<vector<double>> &LX);
    vector<uint8_t> decode(vector<vector<double>> &LX, vector<uint8_t>& fwd_primer, vector<uint8_t>& bck_primer);
    ~BCJR_syn_nb() = default;
private:
    int drift2dec(const vector<int> &d, int t);
    void dec2drift(int dec, std::vector<int> &d, int t);
    bool drift_check(vector<int> &d, int t);

    void forwardPass(vector<unordered_map<uint32_t, vector<double>>> &Al, vector<vector<double>> &LX);
    void backwardPass(vector<unordered_map<uint32_t, vector<double>>> &Be, vector<vector<double>> &LX);
    void LLRPass(vector<vector<double>> &LE, vector<unordered_map<uint32_t, vector<double>>> &Al,
                 vector<unordered_map<uint32_t, vector<double>>> &Be, vector<vector<double>> &LX);


    void forwardPass(vector<unordered_map<uint32_t, vector<double>>> &Al, vector<vector<double>> &LX, vector<uint8_t>& fwd_primer, vector<uint8_t>& bck_primer);
    void backwardPass(vector<unordered_map<uint32_t, vector<double>>> &Be, vector<vector<double>> &LX, vector<uint8_t>& fwd_primer, vector<uint8_t>& bck_primer);
    void LLRPass(vector<vector<double>> &LE, vector<unordered_map<uint32_t, vector<double>>> &Al,
                vector<unordered_map<uint32_t, vector<double>>> &Be, vector<vector<double>> &LX, vector<uint8_t>& fwd_primer, vector<uint8_t>& bck_primer);
};

BCJR_syn_nb::BCJR_syn_nb(cc_syn_nb& c1, IDS_ch& ch1, bcjrParams& bp1, vector<vector<uint8_t>>& y,
                         vector<uint8_t>& off1, vector<vector<vector<double>>> &F1, bool use_offset, int primer_len):
                        off(off1), cc(c1), ch(ch1), bp(bp1), y(y), primer_len(primer_len){
    maxS = maxs();
    M = y.size();

    assert(!off.empty());
    cw_len = off.size();

    assert((cw_len - cc.num_term_code_symbols) % cc.c == 0);
    L = (cw_len - cc.num_term_code_symbols) / cc.c;

    assert(bp.rel_drift.first >= -1);
    assert(ch.q == cc.q);

    numStates.resize(cw_len + 2 * primer_len + 1, 0);
    numInputs.resize(cw_len + 2 * primer_len, 1);

    // forward primer
    for(int i = 0; i < primer_len; i++)
        numStates[i] = 1;

    // codeword / payload
    for(int i = 0; i < L * cc.c; i++) {
        numStates[primer_len + i] = cc.possibleSynStates[i % cc.c].size();
        numInputs[primer_len + i] = cc.allowedEdges[i % cc.c][0].size();
    }

    possibleSynStates_term.resize(cc.num_term_code_symbols + 1);

    // compute number of terminating states
    uint32_t cur_state = 0; int b = 0;

    for(uint32_t cs : cc.possibleSynStates[0]){
        cur_state = cs;
        possibleSynStates_term[0].insert(cs);
        for(int j = 0; j < cc.num_term_code_symbols; j++){
            b = cc.allowedEdges_term[j][cur_state][0];
            cur_state = cc.nextSynState[j % cc.c][(cur_state << cc.ext) | b];
            possibleSynStates_term[j + 1].insert(cur_state);
        }
    }

    for(int i = L * cc.c; i < cw_len + 1; i++)
        numStates[primer_len + i] = possibleSynStates_term[i % cc.c].size();

    // reverse primer
    for(int i = 0; i < primer_len; i++)
      numStates[primer_len + cw_len + i] = 1;

    // initialize yLen
    yLen.resize(M);

    for(int a = 0; a < M; a++) {
        yLen[a] = y[a].size();
        if((yLen[a] - cw_len - 2 * primer_len) > bp.D_max) bp.D_max = yLen[a] - cw_len - 2 * primer_len;
        else if((yLen[a] - cw_len - 2 * primer_len) < bp.D_min) bp.D_min = yLen[a] - cw_len - 2 * primer_len;
    }

    // initialize D_max, D_min, numDriftStates
    D_max.resize(cw_len + 2 * primer_len + 1);
    D_min.resize(cw_len + 2 * primer_len + 1);
    numDriftStates.resize(cw_len + 2 * primer_len + 1);

    int finalDrift = 0;

    for(int t = 0; t < cw_len + 2 * primer_len + 1; t++){
        D_max[t].resize(M);
        D_min[t].resize(M);

        numDriftStates[t] = 1;

        for(int a = 0; a < M; a++){

            finalDrift = yLen[a] - cw_len - 2 * primer_len;
            D_max[t][a] = mini(bp.rel_drift.second * t, bp.D_max, finalDrift - bp.rel_drift.first * (cw_len + 2 * primer_len - t));
            D_min[t][a] = maxi(bp.rel_drift.first * t, bp.D_min, finalDrift - bp.rel_drift.second * (cw_len + 2 * primer_len - t));

            numDriftStates[t] *= (D_max[t][a] - D_min[t][a] + 1);
        }
    }

    // resize space for AF
    AF.resize(M);

    for(int a = 0; a < M; a++) {

        AF[a].resize(bp.rel_drift.second - bp.rel_drift.first + 1);

        for(int i = 0; i <= bp.rel_drift.second - bp.rel_drift.first; i++) {

            AF[a][i].resize(ch.q); // for each possible codeword symbol

            for(int xt = 0; xt < ch.q; xt++)    AF[a][i][xt].resize(yLen[a] + 1);

        }

    }

    // initialize AF

    // temp variables
    bool xv = false;
    vector<int> yv;
    int minYLength = 1 + bp.rel_drift.first, maxYLength = 1 + bp.rel_drift.second;

    for(int a = 0; a < M; a++){

        for(int i = 0; i <= yLen[a]; i++){

            if(i + minYLength > yLen[a])
                continue;

            for(int x = 0; x < ch.q; x++){ // each codeword symbol

                if(i + maxYLength <= yLen[a])
                    yv.assign(y[a].begin() + i, y[a].begin() + i + maxYLength);
                else
                    yv.assign(y[a].begin() + i, y[a].end());

                int yv_p = 0, count = 0, base = (int) pow(ch.q, minYLength - 1);

                // collect the first "cc.c+sp.rel_drift.first" elements in yv_p
                while(base >= 1) {
                    yv_p += (yv[count++] * base);
                    base /= ch.q;
                }

                for(int p = minYLength; p < yv.size() + 1; p++){

                    AF[a][p - minYLength][x][i] = F1[p - minYLength][x][yv_p];

                    if(p != yv.size()) {
                        yv_p *= ch.q;
                        yv_p += yv[count++];
                    }

                }

            }

        }

    }

}

bool BCJR_syn_nb::drift_check(vector<int> &d, int t){

    // check, if every drift variable is within the correct range
    for (int j = 0; j < M; j++){
        if (d[j] < D_min[t][j] || d[j] > D_max[t][j])
            return false;
    }

    return true;
}

// convert drift states to decimal value
int BCJR_syn_nb::drift2dec(const vector<int> &d, int t) {

    int dec = 0, b = 1;

    for (int j = 0; j < M; j++){
        dec += (d[j] - D_min[t][j]) * b;
        b *= (D_max[t][j] - D_min[t][j] + 1);
    }

    return dec;
}
// convert decimal value to drift states
void BCJR_syn_nb::dec2drift(int dec, std::vector<int> &d, int t) {

    for (int j = 0; j < M; j++){
        int D = D_max[t][j] - D_min[t][j] + 1;
        d[j] = (dec % D) + D_min[t][j];
        dec /= D;
    }
}

// forward pass
void BCJR_syn_nb::forwardPass(vector<unordered_map<uint32_t, vector<double>>> &Al, vector<vector<double>> &LX){

    // temp variables
    double G = 0;
    uint32_t nextState;
    vector<int> o_dv(M, 0), n_dv(M, 0);

    vector<int> d_rd_first(M, bp.rel_drift.first), d_rd_second(M, bp.rel_drift.second);
    vector<int> del_max(M), ins_max(M);

    vector<int> temp1(M), temp2(M);
    set<uint32_t> syn_states;

    // forward recursion
    for (int t = 0; t < cw_len; t++){

        // go through every drift state
        for (int d = 0; d < numDriftStates[t]; d++) {

            // get drift vector
            dec2drift(d, o_dv, t);

            // check, if drift vector is applicable
            if (!drift_check(o_dv, t))  continue;

            // get i_max and d_max vectors as used in get_successors for the stack decoder
            sub_vec(temp1, D_min[t + 1], o_dv);
            maxi_1(del_max, d_rd_first, temp1);

            sub_vec(temp2, D_max[t + 1], o_dv);
            mini_1(ins_max, d_rd_second, temp2);

            int td = total_drift_states(del_max, ins_max), count1 = 0;
            vector<int> rd = del_max;

            // loop through each possible relative drift vector
            while(count1 < td){

                // Assuming rd is legitimate
                for(int a = 0; a < M; a++) n_dv[a] = o_dv[a] + rd[a];

                // get decimal value for drift vector rd
                int dd_ = drift2dec(n_dv, t + 1);

                // loop through all encoder states
                syn_states = (t < L * cc.c) ? cc.possibleSynStates[t % cc.c] : possibleSynStates_term[t - L * cc.c];

                for (uint32_t s : syn_states){

                    auto& allowed_inputs = (t < L * cc.c) ? cc.allowedEdges[t % cc.c][s] : cc.allowedEdges_term[t - L * cc.c][s];

                    for (int o : allowed_inputs){

                        nextState = cc.nextSynState[t % cc.c][(s << cc.ext) | o];

                        G = 0; //double g_t=0;
                        for (int a = 0; a < M; a++)
                            G += AF[a][rd[a] - bp.rel_drift.first][(o + off[t]) % ch.q][t + o_dv[a]];


                        Al[t+1][nextState][dd_] =  maxS.exact(Al[t+1][nextState][dd_], Al[t][s][d] + LX[t][o] + G);
                    }
                }

                // increment rd
                int dc = 0; rd[dc]++;
                while(rd[dc] > ins_max[dc]){
                    rd[dc] = del_max[dc];
                    if(dc == (M - 1)) break;
                    rd[++dc]++;
                }
                count1++;
            }
        }
    }

    // ---------------------- PRINT alphas ----------------------------
    /*for(int t = 0; t<= cw_len; t++){
        cout << "----------------- t =" << t << " -------------------" << endl;

        for (int d = 0; d < numDriftStates[t]; d++) {

            syn_states = (t < L * cc.c) ? cc.possibleSynStates[t % cc.c] : possibleSynStates_term[t - L * cc.c];

            for(uint32_t cs : syn_states) {
                if(Al[t][cs][d] > -INFINITY)
                    cout << "(" << cs << ", " << Al[t][cs][d] << ")" << endl;

            }

        }

    }*/
    // ---------------------------------------------------------------------

}

// forward pass
void BCJR_syn_nb::forwardPass(vector<unordered_map<uint32_t, vector<double>>> &Al, vector<vector<double>> &LX,
                              vector<uint8_t>& fwd_primer, vector<uint8_t>& bck_primer){

    // temp variables
    double G = 0;
    uint32_t nextState;
    vector<int> o_dv(M, 0), n_dv(M, 0);

    vector<int> d_rd_first(M, bp.rel_drift.first), d_rd_second(M, bp.rel_drift.second);
    vector<int> del_max(M), ins_max(M);

    vector<int> temp1(M), temp2(M);
    set<uint32_t> syn_states;

    // forward recursion
    for (int t = 0; t < cw_len + 2 * primer_len; t++){

        // go through every drift state
        for (int d = 0; d < numDriftStates[t]; d++) {

            // get drift vector
            dec2drift(d, o_dv, t);

            // check, if drift vector is applicable
            if (!drift_check(o_dv, t))  continue;

            // get i_max and d_max vectors as used in get_successors for the stack decoder
            sub_vec(temp1, D_min[t + 1], o_dv);
            maxi_1(del_max, d_rd_first, temp1);

            sub_vec(temp2, D_max[t + 1], o_dv);
            mini_1(ins_max, d_rd_second, temp2);

            int td = total_drift_states(del_max, ins_max), count1 = 0;
            vector<int> rd = del_max;

            // loop through each possible relative drift vector
            while(count1 < td){

                // Assuming rd is legitimate
                for(int a = 0; a < M; a++) n_dv[a] = o_dv[a] + rd[a];

                // get decimal value for drift vector rd
                int dd_ = drift2dec(n_dv, t + 1);

                if(t < primer_len){ // forward primer region

                  G = 0; //double g_t=0;
                  for (int a = 0; a < M; a++)
                      G += AF[a][rd[a] - bp.rel_drift.first][fwd_primer[t]][t + o_dv[a]];

                  Al[t+1][0][dd_] =  maxS.exact(Al[t+1][0][dd_], Al[t][0][d] + G);

                }
                else if(t >= cw_len + primer_len){ // backward primer region

                  G = 0; //double g_t=0;
                  for (int a = 0; a < M; a++)
                      G += AF[a][rd[a] - bp.rel_drift.first][bck_primer[t - cw_len - primer_len]][t + o_dv[a]];

                  Al[t+1][0][dd_] =  maxS.exact(Al[t+1][0][dd_], Al[t][0][d] + G);

                }
                else // loop through all encoder states
                {
                  syn_states = (t - primer_len < L * cc.c) ? cc.possibleSynStates[(t - primer_len) % cc.c] : possibleSynStates_term[t - L * cc.c - primer_len];

                  for (uint32_t s : syn_states){

                    auto& allowed_inputs = (t - primer_len < L * cc.c) ? cc.allowedEdges[(t - primer_len) % cc.c][s] : cc.allowedEdges_term[t - L * cc.c - primer_len][s];

                    for (int o : allowed_inputs){

                        nextState = cc.nextSynState[(t - primer_len) % cc.c][(s << cc.ext) | o];

                        G = 0; //double g_t=0;
                        for (int a = 0; a < M; a++)
                            G += AF[a][rd[a] - bp.rel_drift.first][(o + off[t - primer_len]) % ch.q][t + o_dv[a]];


                        Al[t+1][nextState][dd_] =  maxS.exact(Al[t+1][nextState][dd_], Al[t][s][d] + LX[t - primer_len][o] + G);
                    }
                  }
                }

                // increment rd
                int dc = 0; rd[dc]++;
                while(rd[dc] > ins_max[dc]){
                    rd[dc] = del_max[dc];
                    if(dc == (M - 1)) break;
                    rd[++dc]++;
                }
                count1++;
            }
        }
    }

    // ---------------------- PRINT alphas ----------------------------
    /*for(int t = 0; t<= cw_len; t++){
        cout << "----------------- t =" << t << " -------------------" << endl;

        for (int d = 0; d < numDriftStates[t]; d++) {

            syn_states = (t < L * cc.c) ? cc.possibleSynStates[t % cc.c] : possibleSynStates_term[t - L * cc.c];

            for(uint32_t cs : syn_states) {
                if(Al[t][cs][d] > -INFINITY)
                    cout << "(" << cs << ", " << Al[t][cs][d] << ")" << endl;

            }

        }

    }*/
    // ---------------------------------------------------------------------

}

// backward pass
void BCJR_syn_nb::backwardPass(vector<unordered_map<uint32_t, vector<double>>> &Be, vector<vector<double>> &LX){

    // temp variables
    double G = 0;
    vector<int> o_dv(M, 0), n_dv(M, 0);

    vector<int> d_rd_first(M, bp.rel_drift.first), d_rd_second(M, bp.rel_drift.second);
    vector<int> del_max(M), ins_max(M);

    vector<int> temp1(M), temp2(M);
    set<uint32_t> syn_states;

    uint32_t nextState;

    // backward recursion
    for (int t = cw_len - 1; t >= 0; t--){

        // go through every drift state
        for (int d = 0; d < numDriftStates[t]; d++){

            // get drift vector
            dec2drift(d, o_dv, t);

            // check, if drift vector is applicable
            if (!drift_check(o_dv, t))    continue;

            // get i_max and d_max vectors as used in get_successors for the stack decoder
            sub_vec(temp1, D_min[t + 1], o_dv);
            maxi_1(del_max, d_rd_first, temp1);

            sub_vec(temp2, D_max[t + 1], o_dv);
            mini_1(ins_max, d_rd_second, temp2);

            int td = total_drift_states(del_max, ins_max), count1 = 0;
            vector<int> rd = del_max;

            // loop through each possible relative drift vector
            while(count1 < td){

                // Assuming rd is valid
                for(int a = 0; a < M; a++) n_dv[a] = o_dv[a] + rd[a];

                // get decimal value for drift vector rd
                int dd_ = drift2dec(n_dv, t + 1);

                // loop through all encoder states
                syn_states = (t < L * cc.c) ? cc.possibleSynStates[t % cc.c] : possibleSynStates_term[t - L * cc.c];
                for (uint32_t s : syn_states){

                    auto& allowed_inputs = (t < L * cc.c) ? cc.allowedEdges[t % cc.c][s] : cc.allowedEdges_term[t - L * cc.c][s];

                    for (int o : allowed_inputs){

                        nextState = cc.nextSynState[t % cc.c][(s << cc.ext) | o];
                        G = 0;

                        for (int a=0; a<M; a++)
                            G += AF[a][rd[a] - bp.rel_drift.first][(o + off[t]) % cc.q][t + o_dv[a]];

                        Be[t][s][d] =  maxS.exact(Be[t][s][d], Be[t + 1][nextState][dd_] + LX[t][o] + G);
                    }

                }


                // increment rd
                int dc=0; rd[dc]++;
                while(rd[dc]>ins_max[dc]){

                    rd[dc]=del_max[dc];

                    if(dc==(M-1)) break;

                    rd[++dc]++;

                }
                count1++;

            }
        }
    }


    // ---------------------- PRINT betas ----------------------------

    /*cout << "----------------- BETAS -------------------" << endl;
    for(int t = cw_len; t >= 0; t--){

        cout << "----------------- t =" << t << " -------------------" << endl;
        for (int d = 0; d < numDriftStates[t]; d++) {

            syn_states = (t < L * cc.c) ? cc.possibleSynStates[t % cc.c] : possibleSynStates_term[t - L * cc.c];

            for(uint32_t cs : syn_states) {
                if(Be[t][cs][d] > -INFINITY)
                    cout << "(" << cs << ", " << Be[t][cs][d] << ")" << endl;
            }

        }
    }*/

    // ---------------------------------------------------------------------

}

// backward pass
void BCJR_syn_nb::backwardPass(vector<unordered_map<uint32_t, vector<double>>> &Be, vector<vector<double>> &LX,
                              vector<uint8_t>& fwd_primer, vector<uint8_t>& bck_primer){

    // temp variables
    double G = 0;
    vector<int> o_dv(M, 0), n_dv(M, 0);

    vector<int> d_rd_first(M, bp.rel_drift.first), d_rd_second(M, bp.rel_drift.second);
    vector<int> del_max(M), ins_max(M);

    vector<int> temp1(M), temp2(M);
    set<uint32_t> syn_states;

    uint32_t nextState;

    // backward recursion
    for (int t = cw_len + 2 * primer_len - 1; t >= 0; t--){

        // go through every drift state
        for (int d = 0; d < numDriftStates[t]; d++){

            // get drift vector
            dec2drift(d, o_dv, t);

            // check, if drift vector is applicable
            if (!drift_check(o_dv, t))    continue;

            // get i_max and d_max vectors as used in get_successors for the stack decoder
            sub_vec(temp1, D_min[t + 1], o_dv);
            maxi_1(del_max, d_rd_first, temp1);

            sub_vec(temp2, D_max[t + 1], o_dv);
            mini_1(ins_max, d_rd_second, temp2);

            int td = total_drift_states(del_max, ins_max), count1 = 0;
            vector<int> rd = del_max;

            // loop through each possible relative drift vector
            while(count1 < td){

                // Assuming rd is valid
                for(int a = 0; a < M; a++) n_dv[a] = o_dv[a] + rd[a];

                // get decimal value for drift vector rd
                int dd_ = drift2dec(n_dv, t + 1);
                if(t < primer_len){ // forward primer
                  G = 0;
                  for (int a=0; a<M; a++)
                      G += AF[a][rd[a] - bp.rel_drift.first][fwd_primer[t]][t + o_dv[a]];
                  Be[t][0][d] =  maxS.exact(Be[t][0][d], Be[t + 1][0][dd_] + G);
                }
                else if(t >= cw_len + primer_len){ // reverse primer
                  G = 0;
                  for (int a=0; a<M; a++)
                      G += AF[a][rd[a] - bp.rel_drift.first][bck_primer[t - cw_len - primer_len]][t + o_dv[a]];
                  Be[t][0][d] =  maxS.exact(Be[t][0][d], Be[t + 1][0][dd_] + G);
                }
                else
                {// loop through all encoder states
                  syn_states = (t - primer_len < L * cc.c) ? cc.possibleSynStates[(t - primer_len) % cc.c] : possibleSynStates_term[t - L * cc.c - primer_len];
                  for (uint32_t s : syn_states){

                    auto& allowed_inputs = (t - primer_len < L * cc.c) ? cc.allowedEdges[(t - primer_len) % cc.c][s] : cc.allowedEdges_term[t - L * cc.c - primer_len][s];

                    for (int o : allowed_inputs){

                        nextState = cc.nextSynState[(t - primer_len) % cc.c][(s << cc.ext) | o];
                        G = 0;

                        for (int a=0; a<M; a++)
                            G += AF[a][rd[a] - bp.rel_drift.first][(o + off[t - primer_len]) % cc.q][t + o_dv[a]];

                        Be[t][s][d] =  maxS.exact(Be[t][s][d], Be[t + 1][nextState][dd_] + LX[t - primer_len][o] + G);
                    }
                  }
              }


                // increment rd
                int dc=0; rd[dc]++;
                while(rd[dc]>ins_max[dc]){

                    rd[dc]=del_max[dc];

                    if(dc==(M-1)) break;

                    rd[++dc]++;

                }
                count1++;

            }
        }
    }


    // ---------------------- PRINT betas ----------------------------

    /*cout << "----------------- BETAS -------------------" << endl;
    for(int t = cw_len; t >= 0; t--){

        cout << "----------------- t =" << t << " -------------------" << endl;
        for (int d = 0; d < numDriftStates[t]; d++) {

            syn_states = (t < L * cc.c) ? cc.possibleSynStates[t % cc.c] : possibleSynStates_term[t - L * cc.c];

            for(uint32_t cs : syn_states) {
                if(Be[t][cs][d] > -INFINITY)
                    cout << "(" << cs << ", " << Be[t][cs][d] << ")" << endl;
            }

        }
    }*/

    // ---------------------------------------------------------------------

}


void BCJR_syn_nb::LLRPass(vector<vector<double>> &LE,
                         vector<unordered_map<uint32_t, vector<double>>> &Al,
                         vector<unordered_map<uint32_t, vector<double>>> &Be,
                         vector<vector<double>> &LX){

    // temp variables
    uint32_t nextState;
    double G = 0;
    vector<int> o_dv(M, 0), n_dv(M, 0);

    vector<int> d_rd_first(M, bp.rel_drift.first), d_rd_second(M, bp.rel_drift.second);
    vector<int> del_max(M), ins_max(M);

    vector<int> temp1(M), temp2(M);
    set<uint32_t> syn_states;

    for (int t = cw_len - 1; t >= 0; t--){

        // go through every drift state
        for (int d = 0; d < numDriftStates[t]; d++){

            // get drift vector
            dec2drift(d, o_dv, t);

            // check, if drift vector is applicable
            if (!drift_check(o_dv, t))  continue;

            // get i_max and d_max vectors as used in get_successors for the stack decoder
            sub_vec(temp1, D_min[t + 1], o_dv);
            maxi_1(del_max, d_rd_first, temp1);

            sub_vec(temp2, D_max[t + 1], o_dv);
            mini_1(ins_max, d_rd_second, temp2);

            int td = total_drift_states(del_max, ins_max), count1 = 0;
            vector<int> rd = del_max;

            // loop through each possible relative drift vector
            while(count1 < td){

                // Assuming rd is valid
                for(int a = 0; a < M; a++) n_dv[a] = o_dv[a] + rd[a];

                // get decimal value for drift vector rd
                int dd_ = drift2dec(n_dv, t+1);

                // loop through all states
                syn_states = (t < L * cc.c) ? cc.possibleSynStates[t % cc.c] : possibleSynStates_term[t - L * cc.c];
                for (uint32_t s : syn_states){

                    auto& allowed_inputs = (t < L * cc.c) ? cc.allowedEdges[t % cc.c][s] : cc.allowedEdges_term[t - L * cc.c][s];

                    for (int o: allowed_inputs){

                        nextState = cc.nextSynState[t % cc.c][(s << cc.ext) | o];
                        G = 0;
                        for (int a=0; a<M; a++)
                            G += AF[a][rd[a]-bp.rel_drift.first][(o + off[t]) % cc.q][t + o_dv[a]];

                        LE[t][o] = maxS.exact(LE[t][o], Al[t][s][d] + G + Be[t+1][nextState][dd_] + LX[t][o]);
                    }
                }


                // increment rd
                int dc=0; rd[dc]++;
                while(rd[dc]>ins_max[dc]){

                    rd[dc]=del_max[dc];

                    if(dc==(M-1)) break;

                    rd[++dc]++;

                }
                count1++;

            }
        }
    }
}


void BCJR_syn_nb::LLRPass(vector<vector<double>> &LE,
                         vector<unordered_map<uint32_t, vector<double>>> &Al,
                         vector<unordered_map<uint32_t, vector<double>>> &Be,
                         vector<vector<double>> &LX, vector<uint8_t>& fwd_primer, vector<uint8_t>& bck_primer){

    // temp variables
    uint32_t nextState;
    double G = 0;
    vector<int> o_dv(M, 0), n_dv(M, 0);

    vector<int> d_rd_first(M, bp.rel_drift.first), d_rd_second(M, bp.rel_drift.second);
    vector<int> del_max(M), ins_max(M);

    vector<int> temp1(M), temp2(M);
    set<uint32_t> syn_states;

    for (int t = cw_len + 2 * primer_len - 1; t >= 0; t--){

        // go through every drift state
        for (int d = 0; d < numDriftStates[t]; d++){

            // get drift vector
            dec2drift(d, o_dv, t);

            // check, if drift vector is applicable
            if (!drift_check(o_dv, t))  continue;

            // get i_max and d_max vectors as used in get_successors for the stack decoder
            sub_vec(temp1, D_min[t + 1], o_dv);
            maxi_1(del_max, d_rd_first, temp1);

            sub_vec(temp2, D_max[t + 1], o_dv);
            mini_1(ins_max, d_rd_second, temp2);

            int td = total_drift_states(del_max, ins_max), count1 = 0;
            vector<int> rd = del_max;

            // loop through each possible relative drift vector
            while(count1 < td){

                // Assuming rd is valid
                for(int a = 0; a < M; a++) n_dv[a] = o_dv[a] + rd[a];

                // get decimal value for drift vector rd
                int dd_ = drift2dec(n_dv, t+1);

                if(t < primer_len){
                  G = 0;
                  for (int a=0; a<M; a++)
                      G += AF[a][rd[a]-bp.rel_drift.first][fwd_primer[t]][t + o_dv[a]];

                  LE[t][fwd_primer[t]] = maxS.exact(LE[t][fwd_primer[t]], Al[t][0][d] + G + Be[t+1][0][dd_]);
                }
                else if(t >= primer_len + cw_len){
                  G = 0;
                  for (int a=0; a<M; a++)
                      G += AF[a][rd[a]-bp.rel_drift.first][bck_primer[t - primer_len - cw_len]][t + o_dv[a]];

                  LE[t][bck_primer[t - primer_len - cw_len]] = maxS.exact(LE[t][bck_primer[t - primer_len - cw_len]], Al[t][0][d] + G + Be[t+1][0][dd_]);
                }
                else{
                  // loop through all states
                  syn_states = (t - primer_len < L * cc.c) ? cc.possibleSynStates[(t - primer_len) % cc.c] : possibleSynStates_term[t - L * cc.c - primer_len];
                  for (uint32_t s : syn_states){

                    auto& allowed_inputs = (t - primer_len < L * cc.c) ? cc.allowedEdges[(t - primer_len) % cc.c][s] : cc.allowedEdges_term[t - L * cc.c - primer_len][s];

                    for (int o: allowed_inputs){

                        nextState = cc.nextSynState[(t - primer_len) % cc.c][(s << cc.ext) | o];
                        G = 0;
                        for (int a=0; a<M; a++)
                            G += AF[a][rd[a]-bp.rel_drift.first][(o + off[t - primer_len]) % cc.q][t + o_dv[a]];

                        LE[t][o] = maxS.exact(LE[t][o], Al[t][s][d] + G + Be[t+1][nextState][dd_] + LX[t - primer_len][o]);
                    }
                }
              }


                // increment rd
                int dc=0; rd[dc]++;
                while(rd[dc]>ins_max[dc]){

                    rd[dc]=del_max[dc];

                    if(dc==(M-1)) break;

                    rd[++dc]++;

                }
                count1++;

            }
        }
    }
}


vector<uint8_t> BCJR_syn_nb::decode(vector<vector<double>> &LX){

    int b = cc.b, dummy = 0;

    vector<vector<double>> LE = getLLRs(LX);

    // u_est by majority decision
    vector<uint8_t> cw(cw_len);
    for(int t = 0; t < cw_len; t++)
    {
        double maxLH = LE[t][0];
        cw[t] = 0;
        for(int sym = 1; sym < cc.q; sym++){
            if(maxLH < LE[t][sym]){ maxLH = LE[t][sym];  cw[t] = sym;}
        }
    }

    vector<uint8_t> info((cw_len - cc.num_term_code_symbols) * cc.b / cc.c,0);
    cc.get_info_vec(cw, info);

    return info;

}

vector<uint8_t> BCJR_syn_nb::decode(vector<vector<double>> &LX, vector<uint8_t>& fwd_primer, vector<uint8_t>& bck_primer){

    int b = cc.b, dummy = 0;

    vector<vector<double>> LE = getLLRs(LX, fwd_primer, bck_primer);

    // u_est by majority decision
    vector<uint8_t> cw(cw_len);
    for(int t = primer_len; t < cw_len + primer_len; t++)
    {
        double maxLH = LE[t][0];
        cw[t - primer_len] = 0;
        for(int sym = 1; sym < cc.q; sym++){
            if(maxLH < LE[t][sym]){ maxLH = LE[t][sym];  cw[t - primer_len] = sym;}
        }
    }


    vector<uint8_t> info((cw_len - cc.num_term_code_symbols) * cc.b / cc.c,0);
    cc.get_info_vec(cw, info);

    return info;

}

vector<vector<double>> BCJR_syn_nb::getLLRs(vector<vector<double>> &LX) {

    // forward pass
    vector<unordered_map<uint32_t, vector<double>>> alphas;
    alphas.resize(cw_len + 1);
    set<uint32_t> syn_states;

    for (int t = 0; t <= cw_len; t++) {
        syn_states = (t < L * cc.c) ? cc.possibleSynStates[t % cc.c] : possibleSynStates_term[t - L * cc.c];
        for (uint32_t s : syn_states)
            alphas[t][s] = vector<double>(numDriftStates[t], -INFINITY);
    }

    alphas[0][0][drift2dec(vector<int>(M, 0), 0)] = 0;
    forwardPass(alphas, LX);

    // backward pass
    vector<unordered_map<uint32_t, vector<double>>> betas;
    betas.resize(cw_len + 1);

    for (int t = 0; t <= cw_len; t++) {
        syn_states = (t < L * cc.c) ? cc.possibleSynStates[t % cc.c] : possibleSynStates_term[t - L * cc.c];
        for (uint32_t s : syn_states)
            betas[t][s] = vector<double>(numDriftStates[t], -INFINITY);
    }

    vector<int> final_dv(M);
    for (int j = 0; j < M; j++) final_dv[j] = yLen[j] - cw_len;
    betas[cw_len][0][drift2dec(final_dv, cw_len)] = 0;
    backwardPass(betas, LX);

    // compute extrinsic information
    vector<vector<double>> LE(cw_len);
    for (int t = 0; t < cw_len; t++) LE[t].resize(ch.q, -INFINITY);
    LLRPass(LE, alphas, betas, LX);

    return LE;
}

vector<vector<double>> BCJR_syn_nb::getLLRs(vector<vector<double>> &LX, vector<uint8_t>& fwd_primer, vector<uint8_t>& bck_primer) {

    // forward pass
    vector<unordered_map<uint32_t, vector<double>>> alphas;
    alphas.resize(cw_len + 2 * primer_len + 1);
    set<uint32_t> syn_states;

    for (int t = 0; t < primer_len; t++)
      alphas[t][0] = vector<double>(numDriftStates[t], -INFINITY);

    for (int t = 0; t <= cw_len; t++) {
        syn_states = (t < L * cc.c) ? cc.possibleSynStates[t % cc.c] : possibleSynStates_term[t - L * cc.c];
        for (uint32_t s : syn_states)
            alphas[t + primer_len][s] = vector<double>(numDriftStates[t + primer_len], -INFINITY);
    }

    for (int t = cw_len + primer_len + 1; t <= cw_len + 2 * primer_len; t++)
      alphas[t][0] = vector<double>(numDriftStates[t], -INFINITY);

    alphas[0][0][drift2dec(vector<int>(M, 0), 0)] = 0;
    forwardPass(alphas, LX, fwd_primer, bck_primer);

    // backward pass
    vector<unordered_map<uint32_t, vector<double>>> betas;
    betas.resize(cw_len + 2 * primer_len + 1);

    for (int t = 0; t < primer_len; t++)
      betas[t][0] = vector<double>(numDriftStates[t], -INFINITY);

    for (int t = 0; t <= cw_len; t++) {
        syn_states = (t < L * cc.c) ? cc.possibleSynStates[t % cc.c] : possibleSynStates_term[t - L * cc.c];
        for (uint32_t s : syn_states)
            betas[t + primer_len][s] = vector<double>(numDriftStates[t + primer_len], -INFINITY);
    }

    for (int t = cw_len + primer_len + 1; t <= cw_len + 2 * primer_len; t++)
      betas[t][0] = vector<double>(numDriftStates[t], -INFINITY);


    vector<int> final_dv(M);
    for (int j = 0; j < M; j++) final_dv[j] = yLen[j] - cw_len - 2 * primer_len;
    betas[cw_len + 2 * primer_len][0][drift2dec(final_dv, cw_len + 2 * primer_len)] = 0;
    backwardPass(betas, LX, fwd_primer, bck_primer);

    // compute extrinsic information
    vector<vector<double>> LE(cw_len + 2 * primer_len);
    for (int t = 0; t < cw_len + 2 * primer_len; t++) LE[t].resize(ch.q, -INFINITY);
    LLRPass(LE, alphas, betas, LX, fwd_primer, bck_primer);

    return LE;
}





#endif
