
#ifndef NODE
#define NODE

#include <memory>
#include <stack>
#include <set>
#include "conv_code.h"

using namespace std;

static uint32_t numMaxNodes = 100000;
static uint32_t numMaxBuckets = 100000;
static uint32_t numMaxNodesPerBucket = 1;
static double thresh = 30;

class node {
public:

    double mu;
    int t;
    uint32_t state;    // current state
    vector<int32_t> drift; // current absolute drift
    vector<uint32_t> past_inputs;

    node(int M, int L) : mu(0), state(0), drift(vector<int32_t>(M, 0)), t(0), past_inputs(vector<uint32_t>(L, 0)){ };

    ~node() {    }

    void copy_node(double m, int t1, uint32_t st, vector<int32_t>& drift1, vector<uint32_t>& past_inputs1) {

        this->t = t1;
        this->mu = m;
        this->state = st;
        
        std::copy(drift1.begin(), drift1.end(), this->drift.begin());
        std::copy(past_inputs1.begin(), past_inputs1.begin() + t, this->past_inputs.begin());

    }
    void get_path(vector<uint8_t>& c_est, vector<uint8_t>& u_est, cc_syn_nb& cc);
    void get_path(vector<bool>& c_est, vector<bool>& u_est, conv_code_syn& cc);
    void get_path(vector<bool>& c_est, vector<bool>& u_est, conv_code_syn& cc, node& back);
};

void node::get_path(vector<uint8_t>& c_est, vector<uint8_t>& u_est, cc_syn_nb& cc){

    // update c_est
    std::copy(past_inputs.begin(), past_inputs.end(), c_est.begin());
    cc.get_info_vec(c_est, u_est);

}

class CompareIndex {
public:
    CompareIndex(const std::vector<node>& pool) : pool(pool) {}

    bool operator()(int index1, int index2) const {
        return pool[index1].mu >= pool[index2].mu;
    }


private:
    const std::vector<node>& pool;
};

class NodePool {
public:
    std::vector<node> pool;
    std::set<uint32_t> unusedIndices;
    std::map<node*, uint32_t> nodeToIndexMap;

    NodePool() {}

    NodePool(uint32_t poolSize, int M, int L) : pool(poolSize, node(M,L)), unusedIndices() {
        for (uint32_t i = 0; i < poolSize; i++) {
            unusedIndices.insert(i);
            nodeToIndexMap[&pool[i]] = i;
        }
    }

    int acquireNode(const std::set<int, CompareIndex>& stack) {

        //assert(!unusedIndices.empty());

        int index = *unusedIndices.begin();
        unusedIndices.erase(unusedIndices.begin());
        return index;
    }
    uint32_t acquireNode(const std::set<uint32_t, CompareIndex>& stack) {

        //assert(!unusedIndices.empty());

        uint32_t index = *unusedIndices.begin();
        unusedIndices.erase(unusedIndices.begin());
        return index;
    }
    void releaseNode(int releasedIndex) {
        // Check if releasedIndex is a valid index within the pool
        //assert(releasedIndex >= 0 && releasedIndex < pool.size());

        // Add the releasedIndex back to the unusedIndices set
        unusedIndices.insert(releasedIndex);

        auto it = nodeToIndexMap.find(&pool[releasedIndex]);
        if (it != nodeToIndexMap.end()) {
            nodeToIndexMap.erase(it);
        }

    }
    void releaseNode(uint32_t releasedIndex) {
        // Check if releasedIndex is a valid index within the pool
        //assert(releasedIndex >= 0 && releasedIndex < pool.size());

        // Add the releasedIndex back to the unusedIndices set
        unusedIndices.insert(releasedIndex);

        auto it = nodeToIndexMap.find(&pool[releasedIndex]);
        if (it != nodeToIndexMap.end()) {
            nodeToIndexMap.erase(it);
        }

    }
};

#endif
