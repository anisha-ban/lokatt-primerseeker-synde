import random
import os



def main():
    base_dict = {'A': 0, 'C': 1, 'G': 2, 'T': 3, 'a': 0, 'c': 1, 'g': 2, 't': 3}
    int_dict = {0: 'A', 1: 'C', 2 : 'G', 3 : 'T'}

    payload = 'TGCTCTGCGTTATTTCCCTTACGAAGATTGAAGTGGGCTTTGCGGTAGATAAAGACGGTATCACCATTACGGTGGACGACGA'
    #payload = payload[]

    payload_int = [base_dict[o] for o in payload]

    cw_len = len(payload)
    inf_len = (cw_len - 3) // 2

    rand_inf = [random.randint(0, 4 - 1) for i in range(inf_len)]

    msg = " ".join(map(str, rand_inf))

    output = os.popen(f"./encode -file syndrome_JSON/cc_2_1_3.json -msg {msg}").read().strip()
    cw =  list(map(int, output.split()))

    assert len(cw) == len(payload)

    offset_int = [(-cw[i] + payload_int[i]) % 4 for i in range(cw_len)]
    offset = ''
    for i in offset_int:
        offset += int_dict[i]

    print(f"msg: {[int_dict[o] for o in rand_inf]}")
    print(f"payload: {payload}")
    print(f"offset: {offset}")

if __name__ == "__main__":
    main()
