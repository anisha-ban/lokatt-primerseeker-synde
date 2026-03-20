

#ifndef STACK_SYN
#define STACK_SYN

#include "node.h"
#include "conv_code.h"
#include "auxiliary.h"
#include <map>
#include <fstream>
#include <string>
#include "algorithm"

struct stackParams{
    pair<int,int> rel_drift;
    int D_min, D_max;
    uint32_t maxSteps;
    int listSize;
};

vector<vector<vector<double>>> getProbChain(IDS_ch& ch, vector<vector<uint8_t>> &y, vector<vector<double>>& cLA, maxs& maxS)
{

    // assign px
    vector<vector<double>> px(cLA.size(), vector<double>(ch.q, 0.0));  // px = probability of codeword bits being 0.
    for(int ix = 0; ix < cLA.size(); ix++) for(int jx = 0; jx < ch.q; jx++) px[ix][jx] = exp(cLA[ix][jx]);

    vector<vector<vector<double>>> y_pr;
    double pI = ch.pI, pD = ch.pD, pT = 1 - pI - pD, pS = ch.pS;

    for(int mi = 0; mi < y.size(); mi++){

        int r = px.size() + 1, c = y[mi].size() + 1;
        y_pr.push_back(vector<vector<double>>(r, vector<double>(c,-INFINITY)));

        auto dummy_1 = vector<vector<double>>(r - 1,vector<double>(c - 1, -INFINITY));
        auto dummy_2 = vector<vector<double>>(r - 1,vector<double>(c, -INFINITY));

        // -------------------- dummy matrix 1 ------------------------------------------------------
        dummy_1[0][0] = 0;

        // row 0
        for (int i = 1; i < c - 1; i++) dummy_1[0][i] = dummy_1[0][i - 1] + log(pI / ch.q);

        // col 0
        for (int i = 1; i < r - 1; i++)   dummy_1[i][0] = dummy_1[i - 1][0] + log(pD);

        for (int i = 1; i < r - 1; i++)
            for (int j = 1; j < c - 1; j++){

                double diag = 0;

                diag = pS + px[r - i - 2][y[mi][c - j - 2]] * (1 - 2 * pS);

                dummy_1[i][j] = maxS.exact(dummy_1[i][j], log(pT * diag) + dummy_1[i-1][j - 1]); // substitutions

                dummy_1[i][j] = maxS.exact(dummy_1[i][j], log(pI / ch.q) + dummy_1[i][j - 1]); // insertions

                dummy_1[i][j] = maxS.exact(dummy_1[i][j], log(pD) + dummy_1[i - 1][j]);// deletions

            }

        // -------------------- dummy matrix 2 ------------------------------------------------------
        dummy_2[0][0] = 0;

        // row 0
        for (int i = 1; i < c; i++)
            dummy_2[0][i] = dummy_2[0][i - 1]+log(pI / ch.q);

        // col 0
        for (int i = 1; i < r-1; i++)
            dummy_2[i][0] = dummy_2[i - 1][0]+log(pD);

        for (int i = 1; i < r-1; i++)
            for (int j = 1; j < c; j++){

                double diag = 0;
                diag = pS + px[r - i - 2][y[mi][c - j - 2]] * (1 - 2 * pS);

                dummy_2[i][j] = maxS.exact(dummy_2[i][j], log(pT * diag) + dummy_2[i - 1][j - 1]); // substitutions

                dummy_2[i][j] = maxS.exact(dummy_2[i][j], log(pI / ch.q) + dummy_2[i][j - 1]); // insertions

                dummy_2[i][j] = maxS.exact(dummy_2[i][j], log(pD) +dummy_2[i-1][j]);// deletions

            }

        // ------------------------- assign y_prob -----------------------------------------------------------
        y_pr[mi][0][0] = 0.0;

        // row 0
        for (int i = 1; i < c; i++) y_pr[mi][0][i] = y_pr[mi][0][i - 1] + log(pI/ch.q);

        // col 0
        for (int i = 1; i < r; i++)  y_pr[mi][i][0] = y_pr[mi][i - 1][0] + log(pD);


        double diag = 0;
        diag = pS + px[r - 2][y[mi][c - 2]] * (1 - 2 * pS);

        for (int i = 1; i < r; i++)
            for (int j = 1; j < c; j++){
                // ----------------------------ADJUST HERE ----------------------------------------
                y_pr[mi][i][j] = -INFINITY;
                y_pr[mi][i][j] = maxS.exact(dummy_1[i - 1][j - 1] + log(pT * diag), dummy_2[i - 1][j] + log(pD));
            }
    }

    return  y_pr;

}

class StackSyn_NB{
public:
    cc_syn_nb cc;
    IDS_ch ch;
    stackParams sp;
    int q, L, M, cw_len;

    vector<vector<uint8_t>>& y;
    vector<uint8_t> off;

    vector<vector<vector<vector<double>>>> AF;
    vector<vector<vector<double>>> y_prob;
    vector<int> yLen, numDriftStates; // # drift states at time t, # outgoing drift edges per state at time t
    vector<vector<int32_t>> D_max, D_min; // # drift states at time t for sequence a
    vector<int32_t> rd, cd; // temporary variables for insert_successors
    vector<uint32_t> pr_in; // will only contain bits
    unordered_map<int, set<uint32_t>> fs_list, bs_list; // used for bidirectional

public:
    StackSyn_NB(cc_syn_nb& c1, IDS_ch ch1, int L1, stackParams &sp1, vector<vector<uint8_t>>& y, vector<uint8_t>& off1,
    vector<vector<vector<double>>> &F1, vector<vector<vector<double>>> &yp, bool use_offset);

    ~StackSyn_NB() = default;

    void insert_successors(std::set<uint32_t, CompareIndex>& stack, NodePool& nodePool, node& n,
                                    vector<int32_t> &del_max, vector<int32_t>& ins_max);

    node decode(node& root, stack_cond &sc, NodePool& nodePool);
};


StackSyn_NB::StackSyn_NB(cc_syn_nb &c1, IDS_ch ch1, int L1, stackParams &sp1, vector<vector<uint8_t>> &y,
                         vector<uint8_t> &off1, vector<vector<vector<double>>> &F1, vector<vector<vector<double>>> &yp,
                         bool use_offset): cc(c1), ch(ch1), sp(sp1), L(L1), y_prob(yp), y(y), off(off1) {

    q = cc.q;
    M = y.size(); // no. of received sequences
    cw_len = L * cc.c + cc.num_term_code_symbols;

    rd = vector<int32_t>(M);    cd = vector<int32_t>(M);

    pr_in.resize(cw_len); // temporary vector

    // initialize yLen
    yLen.resize(M);

    for(int a = 0; a < M; a++) {
        yLen[a] = y[a].size();
        if((yLen[a] - cw_len) > sp.D_max) sp.D_max = yLen[a] - cw_len;
        else if((yLen[a] - cw_len) < sp.D_min) sp.D_min = yLen[a] - cw_len;
    }

    // initialize D_max, D_min, numDriftStates
    D_max.resize(cw_len+ 1);
    D_min.resize(cw_len + 1);
    numDriftStates.resize(cw_len + 1);

    int finalDrift = 0;

    /// standard deviation
    double sig = round(3 * sqrt(c1.c * (1 - ch.pI) * (ch.pI + ch.pD)/((double)(1 - ch.pI) * (1 - ch.pI))));

    for(int t = 0; t <= cw_len; t++){
        D_max[t].resize(M);
        D_min[t].resize(M);

        numDriftStates[t] = 1;

        for(int a = 0; a < M; a++){

            finalDrift = yLen[a] - cw_len;

            D_max[t][a] = mini(sp.rel_drift.second * t, sp.D_max, finalDrift - sp.rel_drift.first * (cw_len - t));
            D_min[t][a] = maxi(sp.rel_drift.first * t, sp.D_min, finalDrift - sp.rel_drift.second * (cw_len - t));

            numDriftStates[t] *= (D_max[t][a] - D_min[t][a] + 1);
        }

    }

    // reserve space for AF
    AF.resize(M);
    for(int a = 0; a < M; a++) {
        AF[a].resize(sp.rel_drift.second - sp.rel_drift.first + 1);
        for(int i = 0; i <= sp.rel_drift.second - sp.rel_drift.first; i++) {
            AF[a][i].resize(q); // field size, i.e., #distinct codeword symbols
            for(int xt = 0; xt < q; xt++)
                AF[a][i][xt].resize(yLen[a] + 1);
        }
    }

    // ---------------------------- initialize AF -------------------------------------

    // temp variables
    bool xv = false;
    vector<int> yv;
    int minYLength = 1 + sp.rel_drift.first, maxYLength = 1 + sp.rel_drift.second;

    for(int a = 0; a < M; a++){
        for(int i = 0; i <= yLen[a]; i++){
            if(i + minYLength > yLen[a])
                continue;
            for(int x = 0; x < q; x++){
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
                        yv_p *= q;
                        yv_p += yv[count++];
                    }

                }

            }

        }

    }
}

void StackSyn_NB::insert_successors(set<uint32_t, CompareIndex> &stack, NodePool &nodePool, node &n,
                                    vector<int32_t> &del_max, vector<int32_t> &ins_max) {

    int td = total_drift_states(del_max, ins_max), count2 = 0;
    vector<uint8_t>& inputs = (n.t >= (L * cc.c)) ? cc.allowedEdges_term[n.t - (L * cc.c)][n.state] : cc.allowedEdges[n.t % cc.c][n.state];
    double bias = -log(inputs.size()), mu = 0;

    // temp variables
    uint32_t nextState;
    std::copy(n.past_inputs.begin(), n.past_inputs.begin() + n.t, pr_in.begin());

    for(auto ci: inputs){
        pr_in[n.t] = ci;

        // next state
        nextState = cc.nextSynState[n.t % cc.c][(n.state << cc.ext) | ci];

        count2 = 0;
        std::copy(del_max.begin(), del_max.end(), rd.begin());

        while(count2 < td){

            mu = n.mu + bias;

            // update metric by adding lattice likelihood metric and tail probability ratio for each input sequence
            for(int a = 0; a < M; a++){
                mu += AF[a][rd[a] - sp.rel_drift.first][ (ci + off[n.t]) % q][n.t + n.drift[a]];
                // tail probability ratio : handled for syndrome decoder
                mu += y_prob[a][cw_len - n.t - 1][yLen[a] - (n.t + 1 + n.drift[a] + rd[a])]
                      -y_prob[a][cw_len - n.t][yLen[a] - (n.t + n.drift[a])];
            }

            // add n_temp
            add_vec(n.drift, rd, cd);
            // if there's no empty index to use
            if(nodePool.unusedIndices.empty()){
                if(nodePool.pool[*stack.rbegin()].mu < mu) {
                    nodePool.releaseNode(nodePool.nodeToIndexMap[&nodePool.pool[*stack.rbegin()]]);
                    stack.erase(std::prev(stack.end()));
                }
                else {
                    // increment rd
                    int dc = 0; rd[dc]++;
                    while(rd[dc] > ins_max[dc]){
                        rd[dc] = del_max[dc];
                        if(dc == (M - 1)) break;
                        rd[++dc]++;
                    }
                    count2++;
                    continue;
                }
            }
            int newIndex = nodePool.acquireNode(stack);
            nodePool.pool[newIndex].copy_node(mu, n.t + 1, nextState, cd, pr_in);
            stack.insert(newIndex);
            // Update nodeToIndexMap
            nodePool.nodeToIndexMap[&nodePool.pool[newIndex]] = newIndex;

            // increment rd
            int dc = 0; rd[dc]++;
            while(rd[dc] > ins_max[dc]){
                rd[dc] = del_max[dc];
                if(dc == (M - 1)) break;
                rd[++dc]++;
            }
            count2++;
        }

    }

}

node StackSyn_NB::decode(node &root, stack_cond &sc, NodePool &nodePool) {

    // Create a CompareIndex object with the vector<node>
    CompareIndex compareIndex(nodePool.pool);

    // initialize descending_buckets of nodes
    std::set<uint32_t, CompareIndex> descending_nodes(compareIndex);

    vector<int32_t> d_rd_first(M, sp.rel_drift.first), d_rd_second(M, sp.rel_drift.second);
    vector<int32_t> del_max(M), ins_max(M), temp1(M), temp2(M);

    sub_vec(temp1, D_min[root.t + 1], root.drift);
    maxi_1(del_max, d_rd_first, temp1);

    sub_vec(temp2, D_max[root.t + 1],root.drift);
    mini_1(ins_max, d_rd_second, temp2);

    // expand root, get successors
    insert_successors(descending_nodes, nodePool, root, del_max, ins_max);
    node top = nodePool.pool[*descending_nodes.begin()];

    // start descending_buckets operations
    while(top.t < cw_len) {

        // get successors of top node in descending_buckets
        sub_vec(temp1, D_min[top.t + 1], top.drift);
        maxi_1(del_max, d_rd_first, temp1);

        sub_vec(temp2, D_max[top.t + 1],top.drift);
        mini_1(ins_max, d_rd_second, temp2);

        // remove top node
        nodePool.releaseNode(*descending_nodes.begin());
        descending_nodes.erase(descending_nodes.begin());

        // insert its successors into descending_buckets
        sc.steps += (top.t >= (L * cc.c)) ? 1 : cc.numEdges[top.t % cc.c];
        insert_successors(descending_nodes, nodePool, top, del_max, ins_max);
        top = nodePool.pool[*descending_nodes.begin()];

        // Terminate if too many fwd steps
        if(sc.steps > sp.maxSteps){ cout << "exceeded max steps" << endl; break; }
    }

    // releasing all used nodes
    for(auto& ind : descending_nodes)
        nodePool.releaseNode(ind);

    assert(nodePool.pool.size() == nodePool.unusedIndices.size());

    return top;
}

#endif
