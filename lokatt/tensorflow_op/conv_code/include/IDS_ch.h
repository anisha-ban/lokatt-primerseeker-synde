
#ifndef IDS_CH
#define IDS_CH

#include <cstdio>
#include <vector>
#include <random>

using namespace std;

class IDS_ch{
public:
    double pI, pD, pS;
    int q;
    //vector<int> transmit(vector<int> in) const;

    //Constructor
    IDS_ch(int q, double p_ins, double p_del, double p_sub) : q(q), pI(p_ins), pD(p_del), pS(p_sub)
    {    }
};


vector<double> lattice_metric(vector<int> y_arr, vector<int> x_arr, pair<int, int> d, IDS_ch& ch)
{
    double pI = ch.pI, pD = ch.pD;
    int xlen = x_arr.size(), ylen = y_arr.size(), q = ch.q;
    double P_correct = (1 - pI - pD) * (1 - ch.pS);
    double P_incorrect = (1 - pI - pD) * ch.pS / (q - 1);

    vector<vector<double>> lattice(xlen + 1, vector<double>(ylen + 1));

    lattice[0][0] = 1;

    //evaluate first row
    for (int i = 1; i <= ylen; i++)
        lattice[0][i] = lattice[0][i - 1] * pI / q; //insertions along rows

    //evaluate first column
    for (int i = 1; i <= xlen; i++)
        lattice[i][0] = lattice[i - 1][0] * pD; //deletions along columns

    for (int i = 1; i < xlen; i++)
        for (int j = 1; j <= ylen; j++)
        {
            lattice[i][j] = pI * lattice[i][j - 1] / q +
                            ((y_arr[j - 1] == x_arr[i - 1]) ? P_correct : P_incorrect)*lattice[i - 1][j - 1] +
                            pD * lattice[i - 1][j];
        }
    for (int j = 1; j <= ylen; j++)
    {
        lattice[xlen][j] = ((y_arr[j - 1] == x_arr[xlen - 1]) ? P_correct : P_incorrect) * lattice[xlen - 1][j - 1] +
                           pD * lattice[xlen - 1][j];
    }

    vector <double> res(d.second - d.first + 1);
    for (int j = xlen + d.second, i = d.second - d.first; j >= xlen + d.first; j--, i--)    res[i] = lattice[xlen][j];

    return res; // returns exact value
}


void compute_probYX(vector<vector<vector<double>>>& F, IDS_ch& ch, int c, pair<int,int>& rel_drift)
{
    int q = ch.q;
    for(int i = 0; i < pow(q, c); i++)
    {
        vector<int> x_arr = dec2q(q, i, c);

        for(int j = 0; j < pow(q, (c + rel_drift.second)); j++)
        {
            vector<int> y_arr = dec2q(q, j, c + rel_drift.second);
            vector<double> lat = lattice_metric(y_arr, x_arr, rel_drift, ch);

            for(int k = 0; k < rel_drift.second - rel_drift.first + 1; k++) {
                int j_ind = q2dec(q, vector<int> (y_arr.begin(), y_arr.begin() + c + k + rel_drift.first));
                F[k][i][j_ind] = log(lat[k]);
            }

        }
    }
}

#endif
