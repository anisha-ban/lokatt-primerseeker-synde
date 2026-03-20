
#ifndef CONV_CODE_H
#define CONV_CODE_H

#include <nlohmann/json.hpp>
#include <fstream>
#include <cstdio>
#include <vector>
#include <random>
#include <iostream>
#include <ctime>
#include "limits.h"
#include <cassert>
#include "auxiliary.h"
#include "set"
#include <queue>

using namespace std;

class conv_code_syn {

public:
    int c, b, m, K, m_h, num_term_info_bits, num_term_code_bits, dfree;
    uint32_t num_states;

    vector<vector<uint8_t>> par_sub_trellis;
    vector<uint32_t> par_sub_trellis_dec; // par_sub_trellis in octal form

    // this is the binary H matrix from Sidorenko's paper
    vector<set<uint32_t>> possibleSynStates;
    vector<int> numInputs_bl; // number of inputs allowed at each level in a block
    vector<unordered_map<uint32_t,vector<bool>>> allowedBits_bl;
    vector<unordered_map<uint32_t, vector<bool>>> allowedBits_term;
    vector<unordered_map<uint32_t, uint32_t>> nextSynState;

    explicit conv_code_syn(string filename);
    conv_code_syn(conv_code_syn& cc_fwd, bool b);

    std::vector<bool> encode(std::vector<bool>& msg);
    std::vector<bool> get_info_vec(std::vector<bool>& cw);
    void get_info_vec(std::vector<bool>& cw, std::vector<bool>& u);
    vector<vector<double>> getPx(vector<vector<double>>& LAb);
    vector<bool> shortestPathToZero(uint32_t cs);
    vector<vector<bool>> findPathsOfLength(uint32_t cs, int term);
    bool shortestPathToEnd(vector<uint32_t>& par_sub_trellis_dec, uint32_t cs, int t);
    vector<bool> shortestPathToZero_Int(uint32_t cs, int lv);
    void get_apriori(vector<bool> u, double MI, vector<vector<double>>& LA_bits);
    bool validStateInput(uint32_t cs, int ti, vector<uint32_t>& par_sub_trellis_dec);
    uint32_t getNumBranchesTrellis(int L, pair<int, int> rel_drift, int Dmin, int Dmax);
};


class cc_syn_nb {
private:
    vector<int> numInputs_binary;
    vector<uint8_t> shortestPathToZero(uint32_t cs);

public:
    int q, ext, c, b, m, K, num_term_code_symbols, df;

    vector<set<uint32_t>> possibleSynStates;
    vector<int> numEdges; // number of inputs allowed at each level in a block
    vector<unordered_map<uint32_t,vector<uint8_t>>> allowedEdges;
    vector<unordered_map<uint32_t, vector<uint8_t>>> allowedEdges_term;
    vector<unordered_map<uint32_t, uint32_t>> nextSynState;

    cc_syn_nb(string filename, int q); // constructor loads code from binary file (.txt in CC_codes/syndrome)
    cc_syn_nb(string jsonFile); // constructor directly loads nonbinary code from JSON file

    void saveToFile(const std::string& filename, int k);
    vector<vector<double>> getPx(int L, maxs& maxS);
    std::vector<uint8_t> encode(std::vector<uint8_t>& msg);
    std::vector<uint8_t> get_info_vec(std::vector<uint8_t>& cw);
    void get_info_vec(std::vector<uint8_t>& cw, std::vector<uint8_t>& u);
    vector<pair<uint32_t, uint8_t>> findAllPaths(conv_code_syn& cc_bin, uint32_t cs, int t);
    int getFreeDistance();

};


void cc_syn_nb::saveToFile(const std::string& filename, int k) {
    nlohmann::json j;
    j["q"] = q;
    j["ext"] = ext;
    j["c"] = c;
    j["b"] = b;
    j["m"] = m;
    j["K"] = K;
    j["df"] = df;
    j["num_term_code_symbols"] = num_term_code_symbols;

    j["numEdges"] = numEdges;



    // Convert `possibleSynStates` to JSON
    for (const auto& set_elem : possibleSynStates) {
        j["possibleSynStates"].push_back(set_elem);  // Add as an array of arrays
    }

    // numInputs_binary
    for (const auto& set_elem : numInputs_binary) {
        j["numInputs_binary"].push_back(set_elem);  // Add as an array of arrays
    }

    // Convert allowedEdges to JSON format
    int t = 0;
    for (auto map_elem : allowedEdges) {
        nlohmann::json map_json;
        for (auto pair : map_elem) {
            std::vector<std::pair<uint8_t, uint32_t>> state_pairs;

            // sort pair.second before saving to file
            std::sort(pair.second.begin(), pair.second.end());

            for(const auto inp: pair.second){
                uint32_t ns = nextSynState[t][(pair.first << ext) | inp];
                state_pairs.push_back({inp, ns});
            }

            map_json[std::to_string(pair.first)] = state_pairs;
        }
        j["allowedEdges"].push_back(map_json);
        t++;
    }

    // Convert allowedEdges_term to JSON format
    t = 0;
    for (const auto& map_elem : allowedEdges_term) {
        nlohmann::json map_json;
        for (const auto& pair : map_elem) {
            std::vector<std::pair<uint8_t, uint32_t>> state_pairs;

            for(const auto& inp: pair.second){
                uint32_t ns = nextSynState[t % c][(pair.first << ext) | inp];
                state_pairs.push_back({inp, ns});
            }

            map_json[std::to_string(pair.first)] = state_pairs;
        }
        j["allowedEdges_term"].push_back(map_json);
        t++;
    }

    /*
    // Convert `nextSynState` to JSON
    for (const auto& map_elem : nextSynState) {
        nlohmann::json map_json;
        for (const auto& pair : map_elem) {
            map_json[std::to_string(pair.first)] = pair.second;
        }
        j["nextSynState"].push_back(map_json);
    }*/

    // Call `getInitialKMers(k)` and store the result in JSON
    /*auto initial_kmers = getInitialKMers(k);
    for (const auto& p : initial_kmers) {
        nlohmann::json kmers_json;
        kmers_json["state"] = p.first;
        kmers_json["symbols"] = p.second;
        j["initialKMers"].push_back(kmers_json);
    }*/

    // Write JSON to file
    std::ofstream ofs(filename);
    ofs << j.dump(4);  // Pretty-print with indentation of 4
}

cc_syn_nb::cc_syn_nb(string filename) {

    // load json file
    ifstream file(filename);
    if (!file.is_open())
        cerr << "Failed to open file!" << endl;

    nlohmann::json j;
    file >> j;

    // initialize q, ext, c, b, m, num_term_code_symbols
    q = j["q"];
    ext = j["ext"];
    c = j["c"];
    b = j["b"];
    m = j["m"];
    K = j["K"];
    num_term_code_symbols = j["num_term_code_symbols"];

    assert(q == (1 << ext));

    // initialize numInputs_binary
    for (auto& el : j["numInputs_binary"]) {
        numInputs_binary.push_back(el);
    }

    // initialize possibleSynStates
    for (auto& stateArray : j["possibleSynStates"]) {
        set<uint32_t> stateSet;
        for (auto& state : stateArray) {
            stateSet.insert(state.get<uint32_t>());
        }
        possibleSynStates.push_back(stateSet);
    }

    /*cout << "Printing possibleSynStates: \n";
    for(int i = 0; i < c; i++){
        for(auto& cs : possibleSynStates[i])
            cout << cs << " ";
        cout << endl;
    }*/

    // initialize numEdges
    numEdges = j["numEdges"].get<vector<int>>();

    // initialize allowedEdges
    int t = 0;
    nextSynState.resize(c);
    for (auto& level : j["allowedEdges"]) {
        unordered_map<uint32_t, vector<uint8_t>> edgeMap;
        for (auto it = level.begin(); it != level.end(); ++it) {
            uint32_t key = stoi(it.key()); // initial state
            vector<uint8_t> values;
            for (auto& pair : it.value()) {
                values.push_back(pair[0].get<uint8_t>());  // first element is input
                nextSynState[t][(key << ext) | pair[0].get<uint8_t>()] = pair[1].get<uint32_t>();
            }
            edgeMap[key] = values;
        }
        allowedEdges.push_back(edgeMap);
        t++;
    }

    // initialize allowedEdges_term
    for (const auto& level : j["allowedEdges_term"]) {
        unordered_map<uint32_t, vector<uint8_t>> termMap;
        for (auto it = level.begin(); it != level.end(); ++it) {
            uint32_t key = stoi(it.key());
            vector<uint8_t> values;
            for (const auto& pair : it.value()) {
                values.push_back(pair[0].get<uint8_t>());  // first element is input
            }
            termMap[key] = values;
        }
        allowedEdges_term.push_back(termMap);
    }

    /// print
    /*cout << endl << "input & nextSynState: ";
    for(int tt = 0; tt < c; tt++){
        cout << "t = " << tt << ":  " << endl;
        for(auto cs : possibleSynStates[tt])
            for(auto in : allowedEdges[tt][cs])
                cout << cs << " ->  " << ((int) in) << ": " << nextSynState[tt][(cs << ext) | in] << endl;
        cout << endl;
    }*/

}

std::vector<uint8_t> cc_syn_nb::encode(vector<uint8_t> &msg) {

    assert(msg.size() % b == 0);

    int num_codeword_symbols = (msg.size() * c / b) + num_term_code_symbols;
    vector<uint8_t> cw(num_codeword_symbols, 0);

    int c_bin = numInputs_binary.size();
    vector<bool> msg_bin(msg.size() * ext), dummy(ext);

    // assign msg_bin
    for(int t = 0; t < msg.size(); t++){
        std::fill_n(dummy.begin(), ext, 0);
        dec2bi(msg[t], ext, dummy);
        for(int ti = 0; ti < ext; ti++)
            msg_bin[t * ext + ti] = dummy[ti];
    }
    int msg_bin_track = 0, input = 0;

    uint32_t syn_cs = 0, tmp = 0;

    // information blocks
    for(int t = 0; t < num_codeword_symbols - num_term_code_symbols; t++){

        // every branch is a block of 'ext' bits
        // step 1: determine which indices in this block of 'ext' bits pertain to information levels
        vector<int> indices = {};
        for(int j = 0; j < ext; j++)
            if(numInputs_binary[(ext * t + j) % c_bin] == 2)
                indices.push_back(j);

        if(indices.empty())
            cw[t] = allowedEdges[t % c][syn_cs][0];
        else {
            // test which input matches information bits at information levels
            for (auto in: allowedEdges[t % c][syn_cs]){
                std::fill_n(dummy.begin(), ext, 0);
                dec2bi((int) in, ext, dummy);
                bool flag = true; int count = 0;

                for(int ip : indices){
                    if(dummy[indices[count]] != msg_bin[msg_bin_track + count]){
                        flag = false;   break;
                    }
                    count++;
                }

                if(flag)    {input = in; break;}

            }

            cw[t] = input;
            msg_bin_track += indices.size();
        }

        // ===================================================
        //cout << syn_cs << " ";

        // update syndrome state
        syn_cs = nextSynState[t % c][(syn_cs << ext) | cw[t]];

    }

    //cout << endl << "starting termination: " << syn_cs << " ";
    // for termination
    for(int j = num_codeword_symbols - num_term_code_symbols, i = 0; j < num_codeword_symbols; j++, i++){
        cw[j] = allowedEdges_term[i][syn_cs][0];
        tmp = (syn_cs << ext) | cw[j];

        syn_cs = nextSynState[j % c][(syn_cs << ext) | cw[j]];

        //cout << syn_cs << " ";
    }
    //cout << endl;
    return cw;
}

void cc_syn_nb::get_info_vec(std::vector<uint8_t> &cw, std::vector<uint8_t> &u) {

    int cw_len = cw.size(); // q-ary
    int num_blocks = (cw_len - num_term_code_symbols) / c; // q-ary

    vector<bool> cw_bin((cw_len - num_term_code_symbols) * ext, 0), dummy(ext);
    // every branch: 1 q-ary symbol = ext bits, where ext = log2(q)

    // assigning cw_bin, i.e., expanding the q-ary codeword to binary
    for(int t = 0; t < cw_len - num_term_code_symbols; t++){
        std::fill_n(dummy.begin(), ext, 0);

        dec2bi(cw[t], ext, dummy);

        for(int ti = 0; ti < ext; ti++)
            cw_bin[t * ext + ti] = dummy[ti];
    }

    // Deduce message in binary
    vector<bool> msg_bin(num_blocks * b * ext, 0);
    int c_bin = numInputs_binary.size();
    for(int i = 0, j = 0; i < cw_bin.size(); i++){
        if(numInputs_binary[i % c_bin] == 2)
            msg_bin[j++] = cw_bin[i];
    }


    // Convert message to q-ary
    for(int i = 0; i < num_blocks * b; i++)
        u[i] = bi2dec(msg_bin.begin() + i * ext, msg_bin.begin() + (i + 1) * ext);


}
vector<vector<double>> cc_syn_nb::getPx(int L, maxs& maxS) {
    // L is length of the message in q-ary symbols
    assert(L % b == 0);
    int cw_len = L * c / b + num_term_code_symbols;

    // probability of codeword bits
    vector<vector<double>> LPx(cw_len, vector<double>(q, -INFINITY));
    vector<set<uint32_t>> trellis_states(cw_len + 1);

    set<uint32_t> states;

    states.insert(0); trellis_states[0] = states;
    uint32_t ns = 0; double p = 0.0;

    // --------------------------------------------------------------------------------
    // ----------------------------- FWD PASS -----------------------------------------
    // --------------------------------------------------------------------------------

    vector<unordered_map<uint32_t, double>> fw_pass_states(cw_len + 1);
    fw_pass_states[0][0] = 0.0;

    for(int t = 0; t < cw_len - num_term_code_symbols; t++){

        for(uint32_t cur_state : states){

            for(uint8_t cb : allowedEdges[t % c][cur_state]){

                p = -log(numEdges[t % c]);

                ns = nextSynState[t % c][(cur_state << ext) | cb];
                auto it = fw_pass_states[t + 1].find(ns);
                if (fw_pass_states[t + 1].find(ns) == fw_pass_states[t + 1].end())
                    fw_pass_states[t + 1][ns] = p + fw_pass_states[t][cur_state];     // create new entry for ns, if it does not exist
                else
                    fw_pass_states[t + 1][ns] = maxS.exact(fw_pass_states[t + 1][ns], p + fw_pass_states[t][cur_state]);

                trellis_states[t + 1].insert(ns);
            }

        }

        // update states
        states = trellis_states[t + 1];
    }

    // ----------------------------- termination -------------------------------------
    for(int t = cw_len - num_term_code_symbols, j = 0; t < cw_len; t++, j++){

        for(uint32_t cur_state : states){

            uint8_t cb = allowedEdges_term[j][cur_state][0];
            ns = nextSynState[t % c][(cur_state << ext) | cb];

            auto it = fw_pass_states[t + 1].find(ns);
            if (fw_pass_states[t + 1].find(ns) == fw_pass_states[t + 1].end())
                fw_pass_states[t + 1][ns] = fw_pass_states[t][cur_state];
            else
                fw_pass_states[t + 1][ns] = maxS.exact(fw_pass_states[t + 1][ns], fw_pass_states[t][cur_state]);

            trellis_states[t + 1].insert(ns);

        }
        // update states
        states = trellis_states[t + 1];
    }

    // assign LPx
    vector<uint8_t> allowed_symbols;
    int num_inputs;

    for(int t = 0; t < cw_len; t++){

        for(uint32_t cur_state : trellis_states[t]){

            allowed_symbols = (t < (cw_len - num_term_code_symbols)) ? allowedEdges[t % c][cur_state] : allowedEdges_term[t - cw_len + num_term_code_symbols][cur_state];
            num_inputs = allowed_symbols.size();

            for(uint8_t cb : allowed_symbols)
                LPx[t][cb] = maxS.exact(LPx[t][cb], fw_pass_states[t][cur_state] - log(num_inputs));

        }

    }

    return LPx;
}

cc_syn_nb::cc_syn_nb(string filename, int q) : q(q){

    conv_code_syn cc_bin(filename);
    m = cc_bin.m_h;
    K = cc_bin.K;

    numInputs_binary.resize(cc_bin.c);
    numInputs_binary = cc_bin.numInputs_bl;

    // step 1: decide length
    int repeat = 1; ext = (int) log2(q);
    while((cc_bin.c * repeat) % ext != 0 || (cc_bin.b * repeat) % ext != 0) repeat++;

    this->c = (cc_bin.c * repeat) / ext;
    this->b = (cc_bin.b * repeat) / ext;
    this->num_term_code_symbols = ceil(cc_bin.num_term_code_bits / (double) ext);

    // step 2: assign possibleSynStates, numEdges
    possibleSynStates.resize(this->c);
    numEdges.resize(this->c);
    for(int t = 0, tb = 0; t < c; t++){

        this->possibleSynStates[t] = cc_bin.possibleSynStates[tb];

        this->numEdges[t] = 1;
        for(int ib = 0; ib < ext; ib++)
            this->numEdges[t] *= cc_bin.numInputs_bl[(tb + ib) % cc_bin.c];

        tb += ext;
        tb = tb % cc_bin.c;

    }

    /// PRINT numEdges
    /*
    cout << endl << "numEdges: ";
    for(int t = 0; t < c; t++)
        cout << numEdges[t] << " ";

    cout << endl << "possibleSynStates: ";
    for(int t = 0; t < c; t++){
        cout << "t = " << t << ":  ";
        for(auto cs : possibleSynStates[t])
            cout << cs << "  ";
        cout << endl;
    }*/


    // step 3: assign allowedEdges, nextSynState
    allowedEdges.resize(this->c);
    nextSynState.resize(this->c);
    for(int t = 0; t < c; t++){

        // iterate over all possibleSynStates at this level in the q-ary trellis
        for(auto& cs : this->possibleSynStates[t]){

            // find all states reachable from cs
            vector<pair<uint32_t, uint8_t>> allPaths_q = findAllPaths(cc_bin, cs, t);

            if(allPaths_q.size() == 0){
                cerr << "(" << this->c << ", " << this->b << ", " << this->K <<"): t=" << t << ", cs=" << cs << endl;
            }

            for(auto el : allPaths_q){

                nextSynState[t][(cs << ext) | el.second] = el.first;
                allowedEdges[t][cs].push_back(el.second);

            }
        }
    }

    /*cout << endl << "input & nextSynState: ";
    for(int t = 0; t < c; t++){
        cout << "t = " << t << ":  " << endl;
        for(auto cs : possibleSynStates[t])
            for(auto in : allowedEdges[t][cs])
                cout << cs << " ->  " << ((int) in) << ": " << nextSynState[t][(cs << ext) | in] << endl;
        cout << endl;
    }*/

    // step 4: assign allowedEdges_term
    allowedEdges_term.resize(this->num_term_code_symbols);

    unordered_map<uint32_t, vector<uint8_t>> term_code_symbols;

    // assigning allowedBits_term (for terminating part of trellis)
    for(uint32_t cs1 : possibleSynStates[0]){
        // run the shortest path to zero algorithm for each syndrome state
        term_code_symbols[cs1] =  shortestPathToZero(cs1);
        while(term_code_symbols[cs1].size() < num_term_code_symbols)
            term_code_symbols[cs1].push_back(0);

    }
    /*cout << endl << "Termination: ";
    for(uint32_t cs1 : possibleSynStates[0]){
        cout << "state " << cs1 << " -> ";// run the shortest path to zero algorithm for each syndrome state
        term_code_symbols[cs1] =  shortestPathToZero(cs1);
        while(term_code_symbols[cs1].size() < num_term_code_symbols)
            term_code_symbols[cs1].push_back(0);

        for(auto sym : term_code_symbols[cs1])
            cout << (int) sym << " ";
        cout << endl;
    }*/



    uint32_t cst = 0;

    // for every state, make sure that extra terminating codeword bits are inserted when necessary
    for(uint32_t cs1 : possibleSynStates[0]){

        cst = cs1;
        for(int ii = 0; ii < num_term_code_symbols; ii++) {

            allowedEdges_term[ii][ cst ] = vector<uint8_t>{term_code_symbols[cs1][ii]}; // verify if overwriting occurs?
            cst = nextSynState[ii % c][ (cst << ext) | term_code_symbols[cs1][ii]];

        }

    }

    // get free getFreeDistance
    this->df = getFreeDistance();

}



conv_code_syn::conv_code_syn(string filename) {
    /// -----------------------------------------------------------------------------------------------------------
    vector<vector<uint32_t>> par_, par2_;
    vector<int> mu_i;

    std::ifstream file(filename);
    char comma;

    vector<int> h;

    int nz_entries = 0, L = 0, mu_sum = 0;
    c = 0, b = 0, m_h = 0;

    if (file.is_open()) {
        file.ignore(1); // ignore the '(' character and the space after it
        file >> c >> comma >> b;

        mu_i.resize(c - b);

        if(c - b == 1){
            file >> comma >> m_h >> comma >> dfree;
            file.ignore(3); // ignore the ')' character and the space after it

            h.resize(c);
            for (int i = 0; i < c; i++) {
                file >> h[i];
                if (i != c - 1) // don't read a comma after the last element
                    file >> comma;
            }
            mu_sum = m_h;
            mu_i[0] = m_h;
            K = mu_sum;
        }
        else{
            file.ignore(2);

            m_h = 0;
            for (int i = 0; i < c - b; i++) {
                file.ignore(1);
                file >> mu_i[i];
                m_h = (mu_i[i] > m_h) ? mu_i[i] : m_h;
                mu_sum += mu_i[i];
            }
            K = mu_sum;
            // mu_i stores the memory corr. to each parity bit
            // m_h is the max. among these values
            // mu_sum stores the sum

            file.ignore(2);
            file >> dfree;
            file.ignore(2);

            h.resize(c);
            for (int i = 0; i < c; i++) {
                file >> comma;
                file >> h[i];
            }

        }
    }

    file.close();

    // the next c - b lines contain octal representation of the rows of the parity check matrix in polynomials
    // par2_ converts each column to a binary vector
    par2_ = vector<vector<uint32_t>>(c - b, vector<uint32_t>(c, 0));
    // initialize par2_
    int lenn = mu_sum + c - b;
    for(int ii = 0; ii < c; ii++) {

        vector<bool> bin_h(lenn, false);
        dec2bi(h[ii], lenn, bin_h); // might need reversing??
        reverse(bin_h.begin(), bin_h.end());

        vector<bool> bin_h_ext((c - b) * (m_h + 1), false);

        int m_count = 0;
        for(int jj = 0; jj < c - b; jj++){

            for(int kk = 0; kk <= mu_i[jj]; kk++)
                bin_h_ext[jj * (m_h + 1) + kk] = bin_h[m_count++];

            par2_[jj][ii] = bi2dec(bin_h_ext.begin() + jj * (m_h + 1), bin_h_ext.begin() + (jj + 1) * (m_h + 1));
        }

    }

    /// -----------------------------------------------------------------------------------------------------------
    par_sub_trellis = vector<vector<uint8_t>>(c, vector<uint8_t>((c - b) * (m_h + 1), 0));

    // now assign par_sub_trellis
    if(c - b > 0){ // use cp.par_
        // step 1. convert each octal number to a binary array of length m_h+1
        vector<vector<vector<uint8_t>>> temp_h (c - b, vector<vector<uint8_t>>(c, vector<uint8_t>(m_h + 1,0)));
        uint32_t h_el = 0;
        for(int ii = 0; ii < c - b; ii++) {
            for(int jj = 0; jj < c; jj++){
                h_el =  par2_[ii][jj]; //oct2dec(par_[ii][jj]);

                int count = 0;
                while(h_el > 0){

                    assert((m_h - count) < temp_h[ii][jj].size());

                    temp_h[ii][jj][m_h - count] = h_el & 1;
                    h_el >>=  1;    count++;

                }
            }
        }
        // step 2 : use this to assign par_sub_trellis
        for(int ii = 0; ii <= m_h ; ii++){
            for(int jj = 0; jj < c - b; jj++)
                for(int kk = 0; kk < c ; kk++)
                    par_sub_trellis[kk][(c - b) * ii + jj] = temp_h [jj][kk][ii];
        }
    }

    // initialize par_sub_trellis_dec
    par_sub_trellis_dec = vector<uint32_t>(c);
    uint32_t tmp = 0, gh = 0;
    gh = ((1 << (c - b)) - 1) << ((c - b) * m_h); // think of gh as a binary vector of length (c - b) * (m_h + 1).
    //gh <<= (c - b) * m_h; // leading c - b bits are 1s, followed by all zeros.

    for(int ii = 0; ii < c; ii++){

        tmp = 0;

        for(int jj = 0; jj < (c - b)*(m_h + 1); jj++){

            tmp = tmp << 1;
            tmp = tmp | par_sub_trellis[ii][jj];

        }

        par_sub_trellis_dec[ii] = tmp;
    }

    numInputs_bl.resize(c);
    numInputs_bl[0] = 2;

    allowedBits_bl.resize(c);

    // assigning allowedBits_bl, numEdges, nextSynState
    possibleSynStates.resize(c);
    nextSynState.resize(c);

    bool flag = true;
    uint32_t cs = 0, ns = 0, state_temp = 0;

    possibleSynStates[0].insert(cs);
    allowedBits_bl[0][cs] = {false, true};

    while(true) {

        flag = true;

        for (int t = 0; t < c; t++) {

            //cout << "----------------- t = " << t << " ------------------------------" << endl;

            for (const auto &cur_state: possibleSynStates[t]) {

                for (auto inp: allowedBits_bl[t][cur_state]) {

                    ns = inp ? (cur_state ^ par_sub_trellis_dec[t]) : cur_state;

                    //cout << cur_state << ", " << (inp ? "1" : "0") << " -> " << ns << endl;

                    if(t == c - 1) {

                        assert((ns & gh) == 0); // this simply ensures that the leading c - b bits in ns are 0.

                        ns <<= (c - b);   // adjust ns by shift in appropriate places

                        possibleSynStates[0].insert(ns);
                        nextSynState[t][(cur_state << 1) | inp] = ns;
                        assert(numInputs_bl[0] == 2);
                        allowedBits_bl[0][ns] = {false, true};

                        continue;
                    }

                    // insert ns into possibleSynStates[t + 1]
                    nextSynState[t][ (cur_state << 1) | inp ] = ns; // [(cur_state << 1) | inp] essentially combines the current state and input info into one number

                    // if ns is in possibleSynStates[t + 1] already, continue
                    if (possibleSynStates[((t + 1) == c) ? 0 : (t + 1) ].count(ns) > 0 )    continue;

                    flag = false;   // indicates that new state was discovered

                    possibleSynStates[t + 1].insert(ns);

                    int num_inp = 0;

                    allowedBits_bl[t + 1][ns] = {};

                    if(shortestPathToEnd(par_sub_trellis_dec, ns, t + 1)) // check if ns is a valid state at time t + 2
                    { allowedBits_bl[t + 1][ns].push_back(false); num_inp++;}

                    if(shortestPathToEnd(par_sub_trellis_dec, ns ^ par_sub_trellis_dec[t + 1], t + 1))
                    {  allowedBits_bl[t + 1][ns].push_back(true); num_inp++;}

                    numInputs_bl[t + 1] = num_inp;

                }
            }
        }

        if(flag)    break;  // loop is broken only when no new states were discovered in an entire run

    }

    num_term_code_bits = 0, num_term_info_bits = 0;
    unordered_map<uint32_t, vector<bool>> term_code_bits;
    // assigning allowedBits_term (for terminating part of trellis)
    for(uint32_t cs1 : possibleSynStates[0]){

        // run shortest path to zero algorithm for each syndrome state
        term_code_bits[cs1] =  shortestPathToZero(cs1);
        num_term_code_bits = (term_code_bits[cs1].size() > num_term_code_bits) ? term_code_bits[cs1].size() : num_term_code_bits;

        // print
        /*cout << "State: " << cs1 << ", term bits: ";
        for(bool bb : term_code_bits[cs1])
            cout << (bb ? "1 " : "0 ");
        cout << endl;*/

    }

    for(int jj = 0; jj < num_term_code_bits; jj++)
        if(numInputs_bl[jj % c] > 1)    num_term_info_bits++;

    uint32_t cst = 0;
    allowedBits_term.resize(num_term_code_bits);

    // for every state, make sure that extra terminating codeword bits are inserted when necessary
    for(uint32_t cs1 : possibleSynStates[0]){

        while(term_code_bits[cs1].size() < num_term_code_bits)
            term_code_bits[cs1].push_back(false);

        cst = cs1;
        for(int ii = 0; ii < num_term_code_bits; ii++) {

            allowedBits_term[ii][ cst ] = vector<bool>{term_code_bits[cs1][ii]}; // verify if overwriting occurs?
            cst = nextSynState[ii % c][ (cst << 1) | term_code_bits[cs1][ii]];

        }

    }

    /// ------------------------------------------- Print ----------------------------------------------------
    /*
    // possible states
    for(int t = 0; t < c; t++){
        cout << "----------- t = " << t << " --------------------" << endl;
        for(auto& state : possibleSynStates[t])
            cout << state << " ";
        cout << endl;
    }


    // possible states
    for(int t = 0; t < c; t++){
        cout << "----------- t = " << t << " --------------------" << endl;
        for (const auto& pair : allowedBits_bl[t]) {
            std::cout << "State: " << pair.first << ", {";// Value: " << pair.second << std::endl;
            for(int ii = 0; ii < pair.second.size(); ii++)
                cout << (pair.second[ii] ? "1" : "0") << "->" << nextSynState[t][(pair.first << 1) | pair.second[ii]] << "  ";
            cout << "}" << endl;
        }
        cout << endl;
    }

    cout << "----------- Termination bits --------------------" << endl;
    for(auto& state : possibleSynStates[0]){
        cout << state << "-> ";
        for(bool bb : term_code_bits[state])
            cout << (bb ? 1 : 0) << " ";
        cout << endl;

    }

    cout << endl;*/

    /// ------------------------------------------------------------------------------------------------------



}

bool conv_code_syn::shortestPathToEnd(vector<uint32_t>& par_sub_trellis_dec, uint32_t cs, int t) {

    uint32_t gh = ((1 << (c - b)) - 1) << ((c - b) * m_h);
    vector<bool> inputs = {false, true};

    queue<pair<uint32_t, vector<bool>>> q;
    q.push({cs, {}});

    while (!q.empty()) {
        auto [current, path] = q.front();
        q.pop();

        if(path.size() > c - t - 1)
            return false;

        if ((current & gh) == 0)
            return true;

        for (bool bb : inputs) {
            vector<bool> newPath = path;
            newPath.push_back(bb);
            q.push({bb ? (current ^ par_sub_trellis_dec[(t + 1 + path.size()) % c]) : current, newPath});
        }
    }

    // If no path is found
    return {};
}

vector<bool> conv_code_syn::shortestPathToZero(uint32_t cs) {

    queue<pair<uint32_t, vector<bool>>> q;
    q.push({cs, {}});

    while (!q.empty()) {
        auto [current, path] = q.front();
        q.pop();

        if (nextSynState[path.size() % c].count(current) && current == 0)
            return path;


        for (bool bb : allowedBits_bl[path.size() % c][current]) {
            vector<bool> newPath = path;
            newPath.push_back(bb);
            q.push({nextSynState[path.size() % c][(current << 1) | bb], newPath});
        }
    }

    // If no path is found
    return {};
}

vector<pair<uint32_t, uint8_t>> cc_syn_nb::findAllPaths(conv_code_syn& cc_bin, uint32_t cs, int t) {

    // allPaths should start at time t in the quaternary trellis, and syndrome state cs
    // time t in the quaternary trellis is equiv to time tb = (t * ext % cc_bin.c) in the binary trellis
    // For now, we seek to find all paths in the binary trellis, starting at time tb at state cs, of length ext.

    vector<pair<uint32_t, vector<bool>>> allPaths_binary = {};
    vector<pair<uint32_t, uint8_t>> allPaths_q = {};

    vector<bool> inputs = {false, true};

    queue<pair<uint32_t, vector<bool>>> dummy_queue;
    dummy_queue.push({cs, {}});

    while (!dummy_queue.empty()) {
        auto [current, path] = dummy_queue.front();
        dummy_queue.pop();

        if(path.size() > ext) continue;

        else if (path.size() == ext)    allPaths_binary.push_back({current, path});

        else {

            inputs = cc_bin.allowedBits_bl[(t * ext + path.size()) % cc_bin.c][current];

            for (bool bb: inputs) {

                vector<bool> newPath = path;
                newPath.push_back(bb);
                dummy_queue.push({cc_bin.nextSynState[(t * ext + path.size()) % cc_bin.c][(current<< 1) | bb], newPath});

            }
        }
    }

    // post-process paths to convert from binary to q-ary
    allPaths_q.resize(allPaths_binary.size());
    int i = 0;
    for(auto path : allPaths_binary){

        uint8_t output = 0;
        for(auto bb : path.second)
            output = (output << 1) + (bb ? 1 : 0);

        allPaths_q[i] = {path.first, output};
        i++;
    }

    return allPaths_q;
}


vector<uint8_t> cc_syn_nb::shortestPathToZero(uint32_t cs) {

    queue<pair<uint32_t, vector<uint8_t>>> qu;
    qu.push({cs, {}});

    while (!qu.empty()) {
        auto [current, path] = qu.front();
        qu.pop();

        if (nextSynState[path.size() % c].count(current) && current == 0)
            return path;


        for (uint8_t bb : allowedEdges[path.size() % c][current]) {
            vector<uint8_t> newPath = path;
            newPath.push_back(bb);
            qu.push({nextSynState[path.size() % c][(current << ext) | bb], newPath});
        }
    }

    // If no path is found
    return {};
}

int cc_syn_nb::getFreeDistance() {

    int df = INT_MAX;
    for(int t = 0; t < c; t++){

        uint32_t cs = 0; // starting state

        queue<pair<uint32_t, vector<uint8_t>>> qu;
        qu.push({cs, {}});

        while (!qu.empty()) {
            auto [current, path] = qu.front();
            qu.pop();

            if (path.size() > 0 && current == 0){
                df = mini(df, path.size());
                break;
            }

            for (uint8_t bb : allowedEdges[(path.size() + t) % c][current]) {

                if (bb == 0 && path.size() == 0) // don't allow 0 input in the beginning
                    continue;
                //cout << "start at t=" << t << ", path.size()=" << path.size() << ", inp=" << int(bb) << endl;
                vector<uint8_t> newPath = path;
                newPath.push_back(bb);
                qu.push({nextSynState[(path.size() + t) % c][(current << ext) | bb], newPath});
            }
        }
    }

    return df;
}


#endif
