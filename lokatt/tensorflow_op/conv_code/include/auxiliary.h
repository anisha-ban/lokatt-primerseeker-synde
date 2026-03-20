#ifndef AUX
#define AUX


#define MAXS_H_INTERVAL 0.00001
#define MAXS_H_NUMSAMPLES 50000


#include <vector>
#include <string>
#include <fstream>



using namespace std;

struct stack_cond{
    uint32_t steps = 0, max_stack_s = 0;
};

inline void dec2bi(int x, int& n, vector<bool>& arr)
{
    for (int i = n - 1; i >= 0 && x > 0; --i) {
        arr[i] = x & 1;
        x >>= 1;
    }
}

bool is_file_exist(const char *fileName)
{
    ifstream infile(fileName);
    return infile.good();
}

bool is_file_exist(const string fileName)
{
    char *cstr = new char[fileName.length() + 1];
    strcpy(cstr, fileName.c_str());
    ifstream infile(cstr);

    delete[] cstr;

    return infile.good();
}

inline int bi2dec(const vector<bool>::const_iterator& begin, const vector<bool>::const_iterator& end) {
    return std::accumulate(begin, end, 0, [](int sum, bool bit) {
        return (sum << 1) | bit;
    });
}


inline vector<int> dec2q(int q, int x, int n)
{
    vector<int> arr(n, 0);
    int i = n - 1;
    while(x > 0)
    {
        arr[i--]=x % q;
        x /= q;
    }
    return arr;
}

inline int q2dec(int q, vector<int> arr)
{
    int res=0;
    for(int i = arr.size()-1, base = 1; i>=0; i--, base *= q)
        res += arr[i] * base;

    return res;
}

inline int q2dec(int q, const vector<int>::const_iterator& begin, const vector<int>::const_iterator& end) {
    return std::accumulate(begin, end, 0, [q](int sum, int digit) {
        return sum * q + digit;
    });
}

class maxs
{
private:

    double jaclog_vals[MAXS_H_NUMSAMPLES];      // lookup table values for Jacobian logarithm
    double jacSub_vals[MAXS_H_NUMSAMPLES];      // lookup table values for Jacobian logarithm
    static double jacLog(double d);             // Jacobian logarithm function
    static double jacSub(double d);

public:

    maxs();
    ~maxs();

    static double exact(double x, double y);    // compute maxs exactly
    double LU(double x, double y);       // compute maxs via LUT
    double LS(double x, double y);      // subtract exponents of x & y
};

maxs::maxs(){

    // fill lookup table
    for (int i=0; i<MAXS_H_NUMSAMPLES; i++){
        jaclog_vals[i] = jacLog(i*MAXS_H_INTERVAL);
        jacSub_vals[i] = jacSub(i*MAXS_H_INTERVAL);
    }

}

// destructor
maxs::~maxs(){
}

// Jacobian logarithm function
double maxs::jacLog(double d){
    return log(1+exp(-d));
}
double maxs::jacSub(double d){
    return log(1-exp(-d));
}

// compute maxs exactly
double maxs::exact(double x, double y){
    if (x == -INFINITY || y == -INFINITY)
        return (x > y ? x : y);
    return (x > y ? x : y) + jacLog(abs(x-y));
}

// compute maxs via LUT
double maxs::LU(double x, double y){

    int i = round(abs(x-y)/MAXS_H_INTERVAL);

    if (i>= MAXS_H_NUMSAMPLES || x == -INFINITY || y == -INFINITY)
        return (x > y ? x : y);
    else
        return (x > y ? x : y) + jaclog_vals[i];
}

// compute maxs via LUT
double maxs::LS(double x, double y){

    if( y == -INFINITY ) return x;
    if (x < y) assert("cannot have negative arg"); // x < y is unacceptable
    if (x == y) return -INFINITY;


    int i = round((x - y)/MAXS_H_INTERVAL);

    if (i>= MAXS_H_NUMSAMPLES)
        return (x > y ? x : y);
    else
        return x  + jacSub_vals[i];

}
inline void add_vec(vector<int>& a, vector<int>& b, vector<int>& c)
{
    assert(a.size() == b.size() && a.size() == c.size());
    for(int i=0; i<a.size(); i++)
        c[i]=a[i] + b[i];
}
inline void sub_vec(vector<int> &c, vector<int> &a, vector<int> &b)
{
    for(int i=0; i<a.size(); i++)
        c[i]= a[i] - b[i];
}

inline int mini(int x, int y) {
    return x > y ? y : x;
}
inline int mini(int x, int y, int z) {
    return mini(mini(x,y), z);
}
inline int maxi(int x, int y) {
    return x > y ? x : y;
}
inline int maxi(int x, int y, int z) {
    return maxi(maxi(x,y),z);
}

void maxi_1(vector<int> &a, vector<int> &x, vector<int> &y) {
    for(int i=0; i<x.size(); i++)
        a[i]=maxi(x[i],y[i]);
}

void mini_1(vector<int> &a, vector<int> &x, vector<int> &y) {
    for(int i=0; i<x.size(); i++)
        a[i]=mini(x[i],y[i]);
}

int total_drift_states(vector<int> &d_min, vector<int> &d_max){
    int prod=1;
    for(int i=0; i<d_min.size(); i++)
        prod*=(d_max[i]-d_min[i]+1);
    return prod;
}
#endif
