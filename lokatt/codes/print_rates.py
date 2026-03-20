import math
import numpy as np

if __name__ == "__main__":
    PATH_TO_WRITE = 'chandak_codes/'

    # encoding done from left to right! I.e., leftmost bit corresponds to current input etc.
    #  m = 2: test matrix
    #G0 = [7, 5]
    #  m = 3: test matrix
    G0 = [17, 13]
    #  m = 6: G = [171, 133]
    G1 = [171, 133]
    #  m = 8: G = [515, 677]
    G2 = [515, 677]
    #  m = 11: G = [5537, 6131]
    G3 = [5537, 6131]
    #  m = 14: G = [75063, 56711]
    G4 = [75063, 56711]

    m_arr = [3, 6, 8, 11, 14]

    # puncturing patterns
    # for rate 1/2
    punc_1 = np.matrix([[1],
                        [1]])
    # for rate 2/3
    punc_2 = np.matrix([[1, 1, 0, 1],
                        [1, 0, 1, 1]])
    # for rate 3/4
    punc_3 = np.matrix([[1, 0, 1],
                        [1, 1, 0]])
    # for rate 4/5
    punc_4 = np.matrix([[1, 0, 0, 1, 1, 0, 0, 1],
                        [1, 1, 1, 1, 0, 1, 1, 0]])
    # for rate 5/6
    punc_5 = np.matrix([[1, 0, 1, 1, 0],
                        [1, 1, 0, 0, 1]])
    # for rate 7/8
    punc_6 = np.matrix([[1, 0, 0, 0, 1, 0, 1],
                        [1, 1, 1, 1, 0, 1, 0]])

    # table 1 Chandak supp. material
    code_list = [(2,1,8), (4,3,8), (6,5,8), (2,1,11), (4,3,11), (6,5,11), (2,1,14), (4,3,14), (6,5,14)]
    punc_patterns = [punc_1, punc_3, punc_5, punc_1, punc_3, punc_5, punc_1, punc_3, punc_5]
    input_lengths = [100, 164, 180, 100, 164, 180, 100, 164, 181] # in bits
    oligo_lengths = [108, 111, 114, 115, 117, 119, 113, 115, 117] # in nts
    est_oligo_lengths = [0] * len(oligo_lengths)


    print(f"(c,b,m) \t inp. length \toligo length \tcalc. oligo length")
    for i in range(len(code_list)):
        input_length = input_lengths[i]
        punc = punc_patterns[i]
        c,b,m = code_list[i]
        if c == 6 and b == 5 and m == 14:
            input_length += 1

        (cp, bp) = punc.shape
        punc = np.asarray(punc).flatten('F')
        new_rate = bp / sum(punc[:])

        code_length_est = ((input_length + m) * 2)  * sum(punc[:])  / (bp * 2)
        est_oligo_lengths[i] = code_length_est / 2
        print(f"{code_list[i]}\t{input_length}\t\t{oligo_lengths[i]}\t\t{est_oligo_lengths[i]}")
