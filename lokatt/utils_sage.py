import subprocess
import json

def sage_compute(sage_code):
    # execute sage code and return result
    process = subprocess.Popen(['/root/containers/SageMath/sage', '-c', sage_code], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    stdout, stderr = process.communicate()
    if process.returncode != 0:
        raise RuntimeError(f"Sage error: {stderr}")
    return stdout.strip()

def get_random_bch_codeword(q, n, d, repeats=1):
    gf4_to_int = {'0':0, '1':1, 'a':2, 'a + 1':3}
    cw_complete = []
    for i in range(repeats):
        result = sage_compute(f"F = GF({q}, 'a'); a=F.gen(); C = codes.BCHCode(F, {n}, {d}, offset=1); print(C.random_element())")
        result_str = result.strip('()')
        cw = [gf4_to_int[el.strip()] for el in result_str.split(',')]
        cw_complete = cw_complete + cw
    return cw_complete

def bch_decode(rec, q, n, d, repeats=1):
    assert len(rec) == repeats * n
    int_to_gf4 = {0:'0', 1:'1', 2:'a', 3:'a + 1'}
    gf4_to_int = {'0':0, '1':1, 'a':2, 'a + 1':3}
    
    dec_complete = []
    for i in range(repeats):
        rec_part = rec[i * n : (i + 1) * n]
        gf4_elements = [int_to_gf4[val] for val in rec_part]
        rec_sage = f"rec = vector(F, [{', '.join(gf4_elements)}]);"
        try:
            result = sage_compute(f"F = GF({q}, 'a'); a=F.gen(); C = codes.BCHCode(F, {n}, {d}, offset=1); {rec_sage} decoded = C.decode_to_code(rec); print(decoded)")
        except Exception as e:
            return [0] * repeats * n
        result_str = result.strip('()')
        dec = [gf4_to_int[el.strip()] for el in result_str.split(',')]
        dec_complete = dec_complete + dec
    return dec_complete


if __name__ == "__main__":
    cw = get_random_bch_codeword(4, 31, 3, 2)
    dec = bch_decode(cw, 4, 31, 3, 2)
    print(cw)
    print(dec)
