import os
import math
import json
import numpy as np
import random as rm
from sage.all import *

PATH_CPP_EXEC = 'convert'

# converts an octal number to a binary array
def oct_to_bin(n, m):
    ln = []
    while n > 0:
        ln.append(n % 10)
        n = n // 10
    # calculate the required length
    required_length = math.ceil((m+1)/3)
    ln = ln[::-1]
    # if the length of ln is less than the required length, pre-pad with zeros
    if len(ln) < required_length:
        ln = [0]*(required_length - len(ln)) + ln
    bin_array = []# Matrix(GF(2), [0 for j in range(len(ln)*3)])
    for i in range(len(ln)):
        block = [0,0,0]
        block[0] = ln[i] // 4
        block[1] = (ln[i] % 4) // 2
        block[2] = ln[i] % 2
        bin_array = bin_array + block
    bin_array = bin_array[-(m+1):]
    bin_array = Matrix(GF(2), bin_array)
    return bin_array

# converts any elem (octal representation) to a polynomial of degree at most m
def octal_to_polynomial(el, m):
    R = PolynomialRing(GF(2), 'D')
    D = R.gen()
    term = 0

    if el > 0:
        bin_arr = oct_to_bin(el, m)
        for k in range(m + 1):
            if bin_arr[0, k]==1:
                term = term + D ** k

    return term



# converts generator polynomial matrix to parity-check polynomial matrix
def get_H_poly(G_poly):

    b, c = G_poly.dimensions()
    R = PolynomialRing(GF(2), 'D')
    D = R.gen()

    if c > 1:
        B = G_poly[:, 0 : b]
        H = B.inverse() * G_poly
        # now extract (n-k) rightmost columns in C
        H = H[:, -(c - b):].transpose()
        denominators = [f.denominator() for f in H.list()]
        lcm_poly = lcm(denominators)
        H = H.augment(identity_matrix(c - b))
        H = lcm_poly * H
    else:
        tmp = c
        c = b
        b = tmp
        if G_poly[0, 0] != 0:
            H = G_poly[1:]
            H=H.augment(Matrix(R, [G_poly[0, 0]]))
        else:
            # Handle special case when the first element is zero
            H = matrix(GF(2), b, c, 1)
    return H

def poly_to_coeffs(poly_):
# given a polynomial in a polynomial ring, extract its coefficients
    if hasattr(poly_, 'coefficients'):
        coeffs = poly_.coefficients(sparse=False)
    else:
        #if poly_.denominator() == 1:
        coeffs = poly_.numerator().coefficients(sparse=False)

    return coeffs

def poly_to_dec(poly_):
# given a polynomial in a polynomial ring, extract its coefficients
#as a binary array and return its decimal representation
    coeffs = poly_to_coeffs(poly_)
    coeffs_str = ''.join([str(el) for el in coeffs])
    return int(coeffs_str[::-1], 2)

def bin_to_dec(coeffs):
# given a binary array, return its decimal representation
    coeffs_str = ''.join([str(int(el)) for el in coeffs])
    return int(coeffs_str[::-1], 2)

def convert_gen_matrix(G, cp, m):
    # G: [2,1] generator matrix
    # cp: number of rows in the expanded generator matrix
    # m: memory of the [2,1] code

    b, c = G.dimensions()
    assert c == 2, 'gen matrix must be for a [2,1] code'

    # step 1: convert to a binary matrix
    G_bin = np.zeros([(m + 1), 2], dtype=int)
    for kk in range(2):
        coeffs = poly_to_coeffs(G[0, kk])
        for deg, coeff in enumerate(coeffs):
            G_bin[deg, kk] = int(coeff)

    # step 2: assign polynomial matrix
    R = PolynomialRing(GF(2), 'D')
    D = R.gen()
    G_exp = Matrix(R, np.zeros((cp, 2*cp)))
    for j in range(2*cp):
        col_in_gbin = j % 2
        start = (j - col_in_gbin) // 2
        coeffs_all = np.asarray(G_bin[:, col_in_gbin])
        for i in range(cp):
            coeffs = coeffs_all[start::cp]
            start = (start - 1) % cp
            g_poly = sum([el * (D ** k) for k, el in enumerate(coeffs)])

            if i > math.floor(j / 2):
                g_poly = g_poly * D

            G_exp[i, j] = g_poly
    return G_exp

def get_H_poly(G_poly):
    b,c = G_poly.dimensions()
    R = PolynomialRing(GF(2), 'D')
    D = R.gen()
    if c>1:
        B = G_poly[:, 0:b]
        H = B.inverse() * G_poly
        # now extract (n-k) rightmost columns in C
        H = H[:, -(c - b):].transpose()
        denominators = [f.denominator() for f in H.list()]
        lcm_poly = lcm(denominators)
        H = H.augment(identity_matrix(c - b))
        H = lcm_poly * H
    else:
        tmp = c
        c=b
        b=tmp
        if G_poly[0, 0] != 0:
            H = G_poly[1:]
            print(H)
            H=H.augment(Matrix(R, [G_poly[0, 0]]))
        else:
            print('uh oh')
            # Handle special case when the first element is zero
            H = matrix(GF(2), b, c, 1)
    return H


def bin_matrix_to_decimal(H_bin):
    m, n = H_bin.shape
    H_dec = [bin_to_dec(H_bin[:,i]) for i in range(n)]
    return H_dec

def mat_bin_to_oct(H_bin):
    b, c = H_bin.shape
    H_oct = np.zeros([1, c])
    for i in range(c):
        coeffs = list(np.asarray(H_bin[:, i]).flatten())
        if (b % 3) != 0:
            coeffs = (3 - (b % 3))*[0] + coeffs
        len_c = len(coeffs)
        oct_el = 0
        for k in range(len_c // 3):
            block = [int(bit) for bit in coeffs[max(len_c - 3 * (k + 1), 0): len_c - 3 * k]]
            block = block[::-1]
            oct_el = oct_el + (block[0] * 1 + block[1] * 2 + block[2] * 4)*(10 ** ( k ))

        H_oct[0, i] = oct_el

    return H_oct

def mat_poly_to_oct(mat_poly):
    b, c = mat_poly.dimensions()
    H_oct = np.zeros([b, c])
    for i in range(b):
        for j in range(c):
            coeffs = poly_to_coeffs(mat_poly[i, j])
            lc = len(coeffs)
            if (lc % 3) != 0:
                coeffs = (3 - (lc % 3))*[0] + coeffs
            lc = len(coeffs)
            oct_el = 0
            for k in range(lc // 3):
                block = [int(bit) for bit in coeffs[max(lc - 3 * (k + 1), 0): lc - 3 * k]]
                block = block[::-1]
                oct_el = oct_el + (block[0] * 1 + block[1] * 2 + block[2] * 4)*(10 ** ( k ))

            H_oct[i, j] = oct_el
    return H_oct


def verify_punctured_matrix(G_poly, G_punctured, punc, m, R, num_tests=5):
    """
    Verify if the punctured generator matrix was generated correctly.

    Parameters:
    - G_poly: Original generator matrix with polynomial entries
    - G_punctured: Punctured generator matrix
    - punc: Puncturing pattern (flattened)
    - m: Memory length
    - R: Polynomial ring
    - num_tests: Number of random tests to perform

    Returns:
    - True if verification passes, False otherwise
    """

    D = R.gen()

    # Get dimensions
    num_inputs = len(punc) // 2
    num_outputs = sum(punc)
    #(bp, cp) = (2, )  # Assuming rate 1/2 base code expanded to rate cp/bp format

    num_blocks = 2 + m
    punc_expanded = np.array(list(punc.flatten()) * num_blocks)
    transmitted_indices = list(np.where(punc_expanded != 0)[0].flatten())

    #print(punc)
    #print(punc_expanded)
    #print(transmitted_indices)

    #print(f"Verifying punctured matrix with:")
    #print(f"- Original rate: 1/2, Punctured rate: {num_inputs}/{num_outputs}")
    #print(f"- Memory length m: {m}")
    #print(f"- Transmitted indices: {transmitted_indices}")
    #print(f"- Number of tests: {num_tests}")
    #print(f"G_punctured: {G_punctured}")
    #print()

    verification_passed = True

    for test_num in range(num_tests):
        #print(f"Test {test_num + 1}:")

        # Generate random binary vector of length cp (r in your notation)
        u_vector = [randint(0, 1) for _ in range((num_blocks - m) * num_inputs)]
        #print(f"Random input vector u: {u_vector}")

        # Convert to polynomial u(D) = u_0 + u_1*D + u_2*D^2 + ...
        u_poly = sum(u_vector[i] * D**i for i in range(len(u_vector)))
        #print(f"Input polynomial u(D): {u_poly}")

        # Method 1: Multiply u(D) with original G_poly, then puncture
        # Multiply u(D) with each row of G_poly
        c_polys = []
        for col_idx in range(G_poly.ncols()):
            c_poly = u_poly * G_poly[0, col_idx]  # Assuming single column in original G_poly
            c_polys.append(c_poly)

        #print(f"Output polynomials from G_poly multiplication: {c_polys}")

        # Convert polynomials to vectors and interleave
        # For a polynomial c_0 + c_1*D + c_2*D^2 + ..., extract coefficients
        max_degree = max(c_poly.degree() if c_poly != 0 else 0 for c_poly in c_polys)

        # Create the full vector by interleaving coefficients
        full_output_vector = []
        for time_idx in range(max_degree + 1):
            for output_idx in range(len(c_polys)):
                if c_polys[output_idx] != 0 and time_idx <= c_polys[output_idx].degree():
                    coeff = c_polys[output_idx][time_idx]  # Coefficient of D^time_idx
                else:
                    coeff = 0
                full_output_vector.append(int(coeff))

        # Puncture by removing indices where punc is 0
        method1_result = [full_output_vector[i] for i in transmitted_indices if i < len(full_output_vector)]
        #print(f"Method 1 result (after puncturing): {method1_result}")

        # Method 2: Convert u(D) to vector of polynomials, multiply with G_punctured
        # Create vector of polynomials:
        # First entry: g_0 + g_r*D + g_{2r}*D^2 + ...
        # Second entry: g_1 + g_{r+1}*D + g_{2r+1}*D^2 + ...
        # etc.

        # First, we need to expand u(D) into a vector format
        # The length of this vector should match the number of columns in G_punctured
        u_expanded_polys = []

        # For each column position in the punctured matrix
        for idx in range(num_inputs):
            u_poly_entry = sum([el * D**j for j, el in enumerate(u_vector[idx::num_inputs])])
            u_expanded_polys.append(u_poly_entry)

        #print(f"Expanded input polynomial vector: {u_expanded_polys}")

        # Multiply with G_punctured
        out_polynomials = []
        m_out = 0
        method2_result = []
        for col_idx in range(G_punctured.ncols()):
            result_poly = sum(u_expanded_polys[row_idx] * G_punctured[row_idx, col_idx]
                            for row_idx in range(G_punctured.nrows()))
            out_polynomials.append(result_poly)
            m_out = max(m_out, result_poly.degree())

        cw_out_matrix = np.zeros((m_out + 1, len(out_polynomials)), dtype=int)
        for i, poly_ in enumerate(out_polynomials):
            coeffs = poly_to_coeffs(poly_)
            if len(coeffs) != (m_out + 1):
                coeffs = coeffs + [0] * (m_out + 1 - len(coeffs))

            cw_out_matrix[:,i] = coeffs

        method2_result = list(np.asarray(cw_out_matrix.flatten(), dtype=int))

        #print(f"Method 2 result: {method2_result}")

        # Compare results (truncate to same length for comparison)
        min_len = min(len(method1_result), len(method2_result))
        method1_truncated = method1_result[:min_len]
        method2_truncated = method2_result[:min_len]

        test_passed = method1_truncated == method2_truncated
        #print(f"Test {test_num + 1} passed: {test_passed}")

        if not test_passed:
            print(f"Mismatch found!")
            #print(f"Method 1: {method1_truncated}")
            #print(f"Method 2: {method2_truncated}")
            verification_passed = False
        #print("-" * 50)
        if verification_passed is False:
            break
    return verification_passed

def write_to_file(filename, pp, cc, bb, memory_h, H_dec_str, H_oct):
    with open(filename, 'w') as f:
        if pp == 1:
            f.write(f"({cc}, {bb}, {memory_h[0]}, 0) ({H_dec_str})\n")
            #print(f"wrote to file ({cc}, {bb}, {memory_h[0]}, 0) ({H_dec_str})\n")
        else:
            m_str = ', '.join([str(el) for el in memory_h])
            f.write(f"({cc}, {bb}, ({m_str}), 0) ({H_dec_str})\n")
            #print(f"wrote to file ({cc}, {bb}, ({m_str}), 0) ({H_dec_str})\n")
        for ki in range(cc - bb):
            H_oct_str = ' '.join([str(int(h_el)) for h_el in list(H_oct[ki, :])])
            f.write(f"{H_oct_str}\n")
            #print(f"{H_oct_str}\n")

def find_high_rate_high_mem_codes(G, m, target_rate, target_df):
# Given a rate-1/2 generator matrix of memory m, tries to find a puncturing pattern to produce a
# generator matrix of a conv code of target rate, so that the resulting code has a decent free distance

    ncols = 14
    num_ones = round(ncols * 2 * target_rate)

    print(f"target_rate = {target_rate} = {num_ones / (2 * ncols)}")

    R = PolynomialRing(GF(2), 'D')
    D = R.gen()

    while True:
        set_zeros = rm.sample(range(2*ncols), int(2*ncols - num_ones))
        punc = [0 if i in set_zeros else 1 for i in range(2*ncols)]
        punc = np.matrix(punc).reshape(2, ncols)

        punc = np.matrix([[1, 0, 0, 0, 1, 0, 1, 0],
                        [1, 1, 1, 1, 0, 1, 0, 1]])
        ncols = 8

        print('-'*20)
        print(f"punc: {punc}")

        (bp, cp) = punc.shape
        punc = np.asarray(punc).flatten('F')
        transmitted_indices = list(np.where(punc !=0)[0].flatten())
        new_rate = cp / sum(punc[:])

        row_data = [octal_to_polynomial(el, m) for el in G]
        G_poly = Matrix(R, row_data)
        # step 1: convert generator matrix of a [2,1] code to that of a [2*cp, cp] code
        G_expanded = convert_gen_matrix(G_poly, cp, m)

        # step 2: puncture this matrix
        G_punctured = G_expanded[:, transmitted_indices]

        # step 3: get corresponding parity-check matrix and its binary representation
        H_poly = get_H_poly(G_punctured)

        prod = G_punctured * H_poly.transpose()
        prod = np.asarray(prod).flatten()
        assert np.all(prod == 0), 'GH^T does not evaluate to the 0 matrix'

        pp, cc = H_poly.dimensions()
        bb = cc - pp
        memory_h = [0] * pp
        for ii in range(pp):
            polynomials = list(np.asarray(H_poly[ii,:]).flatten())
            memory_h[ii] = max([el.numerator().degree() for el in polynomials])

        H_bin = np.zeros([sum(memory_h) + pp, cc], dtype=int)

        for jj in range(cc):
            for ii in range(pp):
                start = 0
                if ii > 0:
                    start += memory_h[ii - 1] + 1
                coeffs = poly_to_coeffs(H_poly[ii, jj])
                for deg, coeff in enumerate(coeffs):
                    H_bin[start + deg, jj] = int(coeff)

        #c, b, H_bin = get_parity_check_matrix_bin(punc, m, G)
        H_dec = bin_matrix_to_decimal(H_bin)
        H_oct = mat_poly_to_oct(H_poly)
        H_dec_str = ', '.join([str(h_el) for h_el in H_dec])

        #print(f'G_poly:\n{G_poly}')
        #print(f'H_poly:\n{H_poly}')
        #print(f'H_dec:{H_dec}')
        #print(f'H_oct:\n{H_oct}')

        result = verify_punctured_matrix(G_poly, G_punctured, punc, m, R, num_tests=10)

        filename = 'temp.txt'
        write_to_file(filename, pp, cc, bb, memory_h, H_dec_str, H_oct)
        print(f"Wrote to {filename}")

        json_fname = 'temp.json'

        cpp_cmd = f"./{PATH_CPP_EXEC} -q 4 -binary {filename} -fname {json_fname}"
        os.system(cpp_cmd)

        with open(json_fname, "r") as f:
            data = json.load(f)
        df = data["df"]

        if df >= target_df:
            print(f"df = {target_df}. Quitting....")
            return
        else:
            print(f"df = {df}. Continuing....")
            #continue


def test_punc_pattern(G, m, punc, basename):
    R = PolynomialRing(GF(2), 'D')
    D = R.gen()

    (bp, cp) = punc.shape
    punc = np.asarray(punc).flatten('F')
    transmitted_indices = list(np.where(punc !=0)[0].flatten())
    new_rate = cp / sum(punc[:])

    row_data = [octal_to_polynomial(el, m) for el in G]
    G_poly = Matrix(R, row_data)
    # step 1: convert generator matrix of a [2,1] code to that of a [2*cp, cp] code
    G_expanded = convert_gen_matrix(G_poly, cp, m)

    # step 2: puncture this matrix
    G_punctured = G_expanded[:, transmitted_indices]

    # step 3: get corresponding parity-check matrix and its binary representation
    H_poly = get_H_poly(G_punctured)

    prod = G_punctured * H_poly.transpose()
    prod = np.asarray(prod).flatten()
    assert np.all(prod == 0), 'GH^T does not evaluate to the 0 matrix'

    pp, cc = H_poly.dimensions()
    bb = cc - pp
    memory_h = [0] * pp
    for ii in range(pp):
        polynomials = list(np.asarray(H_poly[ii,:]).flatten())
        memory_h[ii] = max([el.numerator().degree() for el in polynomials])

    H_bin = np.zeros([sum(memory_h) + pp, cc], dtype=int)

    for jj in range(cc):
        for ii in range(pp):
            start = 0
            if ii > 0:
                start += memory_h[ii - 1] + 1
            coeffs = poly_to_coeffs(H_poly[ii, jj])
            for deg, coeff in enumerate(coeffs):
                H_bin[start + deg, jj] = int(coeff)

    #c, b, H_bin = get_parity_check_matrix_bin(punc, m, G)
    H_dec = bin_matrix_to_decimal(H_bin)
    H_oct = mat_poly_to_oct(H_poly)
    H_dec_str = ', '.join([str(h_el) for h_el in H_dec])

    #print(f'G_poly:\n{G_poly}')
    #print(f'H_poly:\n{H_poly}')
    #print(f'H_dec:{H_dec}')
    #print(f'H_oct:\n{H_oct}')

    result = verify_punctured_matrix(G_poly, G_punctured, punc, m, R, num_tests=10)
    
    
    filename = f'{basename}.txt'

    write_to_file(filename, pp, cc, bb, memory_h, H_dec_str, H_oct)

    print(f"Wrote to {filename}")

    json_fname = f'{basename}.json'

    cpp_cmd = f"./{PATH_CPP_EXEC} -q 4 -binary {filename} -fname {json_fname}"
    os.system(cpp_cmd)

    with open(json_fname, "r") as f:
        data = json.load(f)
    df = data["df"]

    return df


def convert_stanford_codes():
    PATH_TO_WRITE = 'chandak_codes/'

    # encoding done from left to right! I.e., leftmost bit corresponds to current input etc.
    #  m = 2: test matrix
    #G0 = [7, 5]
    #  m = 3: test matrix
    G0 = [17, 13]
    #  m = 4: from Johannesson's book
    G00 = [27, 31]
    #  m = 6: G = [171, 133]
    G1 = [171, 133]
    #  m = 8: G = [515, 677]
    G2 = [515, 677]
    #  m = 11: G = [5537, 6131]
    G3 = [5537, 6131]
    #  m = 14: G = [75063, 56711]
    G4 = [75063, 56711]

    m_arr = [3, 4, 6, 8, 11, 14]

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
    # for rate 8/9 (our test code)
    punc_7 = np.matrix([[1, 0, 0, 0, 1, 0, 1, 0],
                        [1, 1, 1, 1, 0, 1, 0, 1]])
    R = PolynomialRing(GF(2), 'D')
    D = R.gen()


    #for punc in [punc_1, punc_2, punc_3, punc_4, punc_5, punc_6, punc_7]:
    for punc in [punc_3]:
        (bp, cp) = punc.shape
        punc = np.asarray(punc).flatten('F')
        transmitted_indices = list(np.where(punc !=0)[0].flatten())
        new_rate = cp / sum(punc[:])

        for j, G in enumerate([G0, G00, G1, G2, G3]): #, G4
            m = m_arr[j]
            row_data = [octal_to_polynomial(el, m) for el in G]
            G_poly = Matrix(R, row_data)
            # step 1: convert generator matrix of a [2,1] code to that of a [2*cp, cp] code
            G_expanded = convert_gen_matrix(G_poly, cp, m)

            # step 2: puncture this matrix
            G_punctured = G_expanded[:, transmitted_indices]

            # step 3: get corresponding parity-check matrix and its binary representation
            H_poly = get_H_poly(G_punctured)

            prod = G_punctured * H_poly.transpose()
            prod = np.asarray(prod).flatten()
            assert np.all(prod == 0), 'GH^T does not evaluate to the 0 matrix'

            pp, cc = H_poly.dimensions()
            bb = cc - pp
            memory_h = [0] * pp
            for ii in range(pp):
                polynomials = list(np.asarray(H_poly[ii,:]).flatten())
                memory_h[ii] = max([el.numerator().degree() for el in polynomials])

            H_bin = np.zeros([sum(memory_h) + pp, cc], dtype=int)

            for jj in range(cc):
                for ii in range(pp):
                    start = 0
                    if ii > 0:
                        start += memory_h[ii - 1] + 1
                    coeffs = poly_to_coeffs(H_poly[ii, jj])
                    for deg, coeff in enumerate(coeffs):
                        H_bin[start + deg, jj] = int(coeff)

            #c, b, H_bin = get_parity_check_matrix_bin(punc, m, G)
            H_dec = bin_matrix_to_decimal(H_bin)
            H_oct = mat_poly_to_oct(H_poly)
            H_dec_str = ', '.join([str(h_el) for h_el in H_dec])

            print(f'G_poly:\n{G_poly}')
            #print(f'H_poly:\n{H_poly}')
            #print(f'H_dec:{H_dec}')
            #print(f'H_oct:\n{H_oct}')

            result = verify_punctured_matrix(G_poly, G_punctured, punc, m, R, num_tests=10)
            #if result is False:
            #    break

            # WRITE TO FILE
            filename = os.path.join(PATH_TO_WRITE, f'cc_{cc}_{bb}_{sum(memory_h)}.txt')
            with open(filename, 'w') as f:
                if pp == 1:
                    f.write(f"({cc}, {bb}, {memory_h[0]}, 0) ({H_dec_str})\n")
                    print(f"wrote to file ({cc}, {bb}, {memory_h[0]}, 0) ({H_dec_str})\n")
                else:
                    m_str = ', '.join([str(el) for el in memory_h])
                    f.write(f"({cc}, {bb}, ({m_str}), 0) ({H_dec_str})\n")
                    print(f"wrote to file ({cc}, {bb}, ({m_str}), 0) ({H_dec_str})\n")
                for ki in range(cc - bb):
                    H_oct_str = ' '.join([str(int(h_el)) for h_el in list(H_oct[ki, :])])
                    f.write(f"{H_oct_str}\n")
                    print(f"{H_oct_str}\n")
            print(f"Wrote to {filename}")
            print('-'*20)


if __name__ == "__main__":
    convert_stanford_codes()

    r"""
    # careful about taking codes
    G14 = [75063, 56711]#[65231, 43677]
    G17 = [745705, 546153]
    G20 = [7375407, 4313045]

    G_arr = [G14, G17, G20]
    m_arr = [14, 17, 20]

    punc = np.matrix([[1, 0, 1, 1, 0],
                        [1, 1, 0, 0, 1]])

    target_rate = 0.9
    target_df = 10
    #find_high_rate_high_mem_codes(G, m, target_rate, target_df)
    for i, G in enumerate(G_arr):
        m = m_arr[i]
        print(m, G)
        df = test_punc_pattern(G, m, punc, f"temp_{m}")
        print(m, df)
    """
