import json
import math
import sys
import os
import random
import numpy as np
import tensorflow as tf

#sys.path.append(os.path.dirname(os.path.abspath(__file__)))
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def list_to_string(target_list):
    list_str = ''
    for i in target_list:
        list_str += str(i)
    return list_str

#  --------------------------- marker codes --------------------------------
class MarkerCode:
    def __init__(self, marker, k_marker):
        self.marker = marker
        self.marker_interval = k_marker

    def get_random_marker_codeword(self, n_block_marker, marker_int, payload_len):
        codeblock_length = n_block_marker + len(marker_int)
        cw =  [random.randint(0, 3) if ((i % codeblock_length) < n_block_marker) else marker_int[(i % codeblock_length) - n_block_marker] for i in range(payload_len)]
        return cw

    def insert_markers(self, cw, num_marker_insertions, payload_length, offset=0):
        est_codeword = cw[:self.marker_interval] + self.marker
        for jj in range(1, num_marker_insertions):
            start = jj * self.marker_interval
            est_codeword = est_codeword + cw[start : start + self.marker_interval] + self.marker
        if len(est_codeword) < payload_length:
            est_codeword = est_codeword + cw[num_marker_insertions * self.marker_interval:]
        assert len(est_codeword) == payload_length
        return est_codeword

    def remove_markers(self, cw, offset=0):
        marker_len = len(self.marker)
        cw_len = len(cw)
        cw = list(cw)
        temp_codeword = []
        for i in range(math.ceil(cw_len / (self.marker_interval + marker_len))):
            temp_codeword = temp_codeword + cw[i * (self.marker_interval + marker_len) : min(cw_len, i * (self.marker_interval + marker_len) + self.marker_interval)]
        return temp_codeword

    def validate_markers(self, cw):
        marker_len = len(self.marker)
        cw_len = len(cw)
        num_marker_appearances = math.ceil(cw_len / (self.marker_interval + marker_len))
        cw = list(cw)
        for i in range(num_marker_appearances):
            substring = cw[i * (self.marker_interval + marker_len) + self.marker_interval: min(cw_len, (i + 1) * (self.marker_interval + marker_len))]
            if substring != self.marker[:len(substring)]:
                return False
        return True

# ---------------------------- convolutional codes -------------------------
class ConvCode:
    def __init__(self, json_file):
        with open(json_file, "r") as f:
            data = json.load(f)
        self.cc_file = json_file
        self.states = data["possibleSynStates"]
        self.numEdgesBin = data["numInputs_binary"]
        self.allowedEdges = data["allowedEdges"]
        self.allowedEdges_term = data["allowedEdges_term"]
        self.c, self.b, self.K, self.num_term_symbols = data["c"], data["b"], data["K"], data["num_term_code_symbols"]
        self.c_bin = len(self.numEdgesBin)

    def is_codeword(self, codeword):
        cur_state = 0
        is_codeword = True
        num_non_term_symbols = len(codeword) - self.num_term_symbols
        for t in range(len(codeword)):
            sym = codeword[t]
            sym_found = False
            if t < num_non_term_symbols:
                allowed_edges = self.allowedEdges[t % self.c][str(cur_state)]
            else:
                allowed_edges = self.allowedEdges_term[t - num_non_term_symbols][str(cur_state)]

            for el in allowed_edges:
                if sym == el[0]:
                    sym_found = True
                    cur_state = el[1]
                    break
            if sym_found is False:
                return False
        return True

    def is_partial_codeword(self, codeword):
        cur_state = 0
        is_codeword = True

        syn_states = [cur_state]

        for t in range(len(codeword)):
            sym = codeword[t]
            sym_found = False
            allowed_edges = self.allowedEdges[t % self.c][str(cur_state)]

            for el in allowed_edges:
                if sym == el[0]:
                    sym_found = True
                    cur_state = el[1]
                    syn_states.append(cur_state)
                    break
            if sym_found is False:
                return None
        return syn_states

    def encode(self, msg):

        msg_len = len(msg)
        num_codeword_symbols = (msg_len * self.c // self.b) + self.num_term_symbols

        cw = [0] * num_codeword_symbols
        ext = 2

        # Convert message symbols to binary
        dec_map = {0: '00', 1: '01', 2:'10', 3:'11'}
        msg_bin = ''.join([dec_map[el] for el in msg])
        msg_bin = [1 if ch == '1' else 0 for ch in msg_bin]
        msg_bin_track = 0
        syn_cs = 0  # syndrome state

        # Encode information blocks
        for t in range(num_codeword_symbols - self.num_term_symbols):
            # Determine which bit positions are information levels
            indices = []
            for j in range(ext):
                ## Check if this position has 2 allowed inputs (i.e., is an information level)
                if self.numEdgesBin[(ext * t + j) % self.c_bin] == 2:
                    indices.append(j)

            if not indices:
                # No information bits at this level, use first allowed edge
                cw[t] = self.allowedEdges[t % self.c][str(syn_cs)][0]
            else:
                # Find which input matches the information bits
                for in_val in self.allowedEdges[t % self.c][str(syn_cs)]:
                    ns = in_val[1]
                    in_val = in_val[0]

                    dummy = [int(ch) for ch in dec_map[in_val]]
                    flag = True

                    for count, ip in enumerate(indices):
                        if dummy[ip] != msg_bin[msg_bin_track + count]:
                            flag = False
                            break
                    if flag:
                        input_val = in_val
                        next_state = ns
                        break

                cw[t] = input_val
                syn_cs = next_state # Update syndrome state
                msg_bin_track += len(indices)

        # Termination
        for j in range(num_codeword_symbols - self.num_term_symbols, num_codeword_symbols):
            i = j - (num_codeword_symbols - self.num_term_symbols)
            entry = self.allowedEdges_term[i][str(syn_cs)][0]
            cw[j] = entry[0]
            syn_cs = entry[1]

        return cw

    def get_random_cc_codeword(self, cw_len):
        assert (cw_len - self.num_term_symbols) % self.c == 0, f'incompatible codeword length. {self.num_term_symbols} terminating symbols'
        msg_len = ((cw_len - self.num_term_symbols) // self.c) * self.b

        symbols = ['0', '1', '2', '3']
        msg = ''.join(random.choices(symbols, k=msg_len))

        #cmd = f"lokatt/tensorflow_op/conv_code/encode -file {self.cc_file} -msg {msg}"
        #output = os.popen(cmd).read().strip()
        #cw =  list(map(int, output.split()))

        cw = self.encode([int(ch) for ch in msg])
        #assert len(cw) == cw_len

        return msg, cw

    def get_info_vec(self, codeword):
        cw_str = ''.join(map(str,codeword))
        CPP_EXEC = "lokatt/tensorflow_op/conv_code/get_info"
        #CPP_EXEC = os.path.join(BASE_DIR, "lokatt/tensorflow_op/conv_code/get_info")
        cmd = f"{CPP_EXEC} -file {self.cc_file} -cw {cw_str}"
        output = os.popen(cmd).read().strip()
        info_vec = [int(digit) for digit in output]
        return info_vec

    def process_conv_json(self):
        # Collect all unique syndrome state values
        unique_cs = set()
        for i in range(self.c):
            unique_cs.update(self.allowedEdges[i].keys())

        unique_cs = sorted(unique_cs, key=lambda x: int(x))
        total_states = len(unique_cs)

        # map all states to contiguous indices
        cs_to_index = {int(cs): idx for idx, cs in enumerate(unique_cs)}

        allowed_edges_flat = np.zeros((self.c, total_states, 4, 2), dtype=np.uint32)
        numInputs = np.zeros(self.c, dtype=np.int32)

        # allowed_edges_flat is the flattened version of (the original from the JSON file) allowedEdges.
        # At start, it has the shape = (time steps, states, input symbols = 4, 2)
        # The last dimension [2] is: [0]: flag = 1 if this transition exists, and [1]: the next state index.

        for i in range(self.c):
            for cs, edges in self.allowedEdges[i].items():
                idx = cs_to_index[int(cs)]
                numInputs[i] = len(edges)

                #For each (inp, next_state) pair: Mark transition as valid (=1). Store the mapped index of next_state.
                for inp, next_state in edges:
                    allowed_edges_flat[i, idx, int(inp), 0] = 1
                    allowed_edges_flat[i, idx, int(inp), 1] = cs_to_index[int(next_state)]

        allowed_edges_flat = allowed_edges_flat.flatten()
        # how this data structure works: say you want to know if there exists an edge from state 'cs' at level 'ti' with input 'inp'
        # There exists an edge if allowed_edges_flat[ti * total_states * 8 + cs * 8 + inp * 2] = 1.
        # If this is 1, next state is allowed_edges_flat[ti * total_states * 8 + cs * 8 + inp * 2 + 1]

        allowed_edges_term_array = []
        term_offsets = [0]
        count = 0
        for i in range(self.num_term_symbols):
            entries = []
            for cs, edges in self.allowedEdges_term[i].items():
                inp, next_state = edges[0]
                entries.append((cs_to_index[int(cs)], inp, cs_to_index[int(next_state)]))

            # Sort entries by cs and flatten into separate arrays
            entries_sorted = sorted(entries, key=lambda x: x[0])

            cs_list = np.array([x[0] for x in entries_sorted], dtype=np.uint32)
            inp_list = np.array([x[1] for x in entries_sorted], dtype=np.uint8)
            next_state_list = np.array([x[2] for x in entries_sorted], dtype=np.uint32)

            term_offsets.append(term_offsets[i] + len(cs_list))
            allowed_edges_term_array.append((cs_list, inp_list, next_state_list))

        term_cs = np.concatenate([entry[0] for entry in allowed_edges_term_array])
        term_inp = np.concatenate([entry[1] for entry in allowed_edges_term_array])
        term_ns = np.concatenate([entry[2] for entry in allowed_edges_term_array])

        # how these variables work: Consider as an example that
        # term_cs:      [0  1  4   5   8  9 10 11  0  1  6  7  0  5]
        # term_inp:     [0  0  3   3   1  1  2  2  0  3  1  2  0  3]
        # term_ns:      [0  1  1   0   7  6  6  7  0  0  5  5  0  0]
        # term_offsets: [0  8  12  14]
        # number of terminating symbols

        # The array term_offsets should have length = num_term_code_symbols + 1
        # This means that the first term_offsets[1] - term_offsets[0] = 8 entries indicate level 0
        # The next term_offsets[2] - term_offsets[1] = entries indicate level 1
        # The next term_offsets[3] - term_offsets[2] = entries indicate level 2
        # In general, for level i (where i ranges from 0 to num_term_code_symbols - 1), the edges in the terminating trellis
        # are given by the entries in term_cs, term_inp & term_ns indexed by (term_offsets[i], term_offsets[i]+1, ...., term_offsets[i+1]-1)
        # For instance, if j = term_offsets[i], then this means that at level i, there exists an edge in the
        # terminating trellis from state term_cs[j] to term_ns[j] via the input = term_inp[j]

        #convert all to tensors
        numInputs = tf.convert_to_tensor(numInputs, dtype=tf.int32)
        allowed_edges_flat_tf = tf.convert_to_tensor(allowed_edges_flat, dtype=tf.uint32)
        term_cs_tf = tf.convert_to_tensor(term_cs, dtype=tf.uint32)
        term_inp_tf = tf.convert_to_tensor(term_inp, dtype=tf.uint8)
        term_ns_tf = tf.convert_to_tensor(term_ns, dtype=tf.uint32)
        term_offsets_tf = tf.convert_to_tensor(term_offsets, dtype=tf.int32)

        return total_states, numInputs, allowed_edges_flat_tf, term_cs_tf, term_inp_tf, term_ns_tf, term_offsets_tf

    def process_conv_json_debug(self):
        # Collect all unique syndrome state values
        unique_cs = set()
        for i in range(self.c):
            unique_cs.update(self.allowedEdges[i].keys())

        unique_cs = sorted(unique_cs, key=lambda x: int(x))
        total_states = len(unique_cs)

        # map all states to contiguous indices
        cs_to_index = {int(cs): idx for idx, cs in enumerate(unique_cs)}

        allowed_edges_flat = np.zeros((self.c, total_states, 4, 2), dtype=np.uint32)
        numInputs = np.zeros(self.c, dtype=np.int32)

        # allowed_edges_flat is the flattened version of (the original from the JSON file) allowedEdges.
        # At start, it has the shape = (time steps, states, input symbols = 4, 2)
        # The last dimension [2] is: [0]: flag = 1 if this transition exists, and [1]: the next state index.

        for i in range(self.c):
            for cs, edges in self.allowedEdges[i].items():
                idx = cs_to_index[int(cs)]
                numInputs[i] = len(edges)

                #For each (inp, next_state) pair: Mark transition as valid (=1). Store the mapped index of next_state.
                for inp, next_state in edges:
                    allowed_edges_flat[i, idx, int(inp), 0] = 1
                    allowed_edges_flat[i, idx, int(inp), 1] = cs_to_index[int(next_state)]

        allowed_edges_flat = allowed_edges_flat.flatten()
        # how this data structure works: say you want to know if there exists an edge from state 'cs' at level 'ti' with input 'inp'
        # There exists an edge if allowed_edges_flat[ti * total_states * 8 + cs * 8 + inp * 2] = 1.
        # If this is 1, next state is allowed_edges_flat[ti * total_states * 8 + cs * 8 + inp * 2 + 1]

        allowed_edges_term_array = []
        term_offsets = [0]
        count = 0
        for i in range(self.num_term_symbols):
            entries = []
            for cs, edges in self.allowedEdges_term[i].items():
                inp, next_state = edges[0]
                entries.append((cs_to_index[int(cs)], inp, cs_to_index[int(next_state)]))

            # Sort entries by cs and flatten into separate arrays
            entries_sorted = sorted(entries, key=lambda x: x[0])

            cs_list = np.array([x[0] for x in entries_sorted], dtype=np.uint32)
            inp_list = np.array([x[1] for x in entries_sorted], dtype=np.uint8)
            next_state_list = np.array([x[2] for x in entries_sorted], dtype=np.uint32)

            term_offsets.append(term_offsets[i] + len(cs_list))
            allowed_edges_term_array.append((cs_list, inp_list, next_state_list))

        term_cs = np.concatenate([entry[0] for entry in allowed_edges_term_array])
        term_inp = np.concatenate([entry[1] for entry in allowed_edges_term_array])
        term_ns = np.concatenate([entry[2] for entry in allowed_edges_term_array])

        # how these variables work: Consider as an example that
        # term_cs:      [0  1  4   5   8  9 10 11  0  1  6  7  0  5]
        # term_inp:     [0  0  3   3   1  1  2  2  0  3  1  2  0  3]
        # term_ns:      [0  1  1   0   7  6  6  7  0  0  5  5  0  0]
        # term_offsets: [0  8  12  14]
        # number of terminating symbols

        # The array term_offsets should have length = num_term_code_symbols + 1
        # This means that the first term_offsets[1] - term_offsets[0] = 8 entries indicate level 0
        # The next term_offsets[2] - term_offsets[1] = entries indicate level 1
        # The next term_offsets[3] - term_offsets[2] = entries indicate level 2
        # In general, for level i (where i ranges from 0 to num_term_code_symbols - 1), the edges in the terminating trellis
        # are given by the entries in term_cs, term_inp & term_ns indexed by (term_offsets[i], term_offsets[i]+1, ...., term_offsets[i+1]-1)
        # For instance, if j = term_offsets[i], then this means that at level i, there exists an edge in the
        # terminating trellis from state term_cs[j] to term_ns[j] via the input = term_inp[j]

        #convert all to tensors
        numInputs = tf.convert_to_tensor(numInputs, dtype=tf.int32)
        allowed_edges_flat_tf = tf.convert_to_tensor(allowed_edges_flat, dtype=tf.uint32)
        term_cs_tf = tf.convert_to_tensor(term_cs, dtype=tf.uint32)
        term_inp_tf = tf.convert_to_tensor(term_inp, dtype=tf.uint8)
        term_ns_tf = tf.convert_to_tensor(term_ns, dtype=tf.uint32)
        term_offsets_tf = tf.convert_to_tensor(term_offsets, dtype=tf.int32)

        return cs_to_index, total_states, numInputs, allowed_edges_flat_tf, term_cs_tf, term_inp_tf, term_ns_tf, term_offsets_tf

def get_bcjr_estimate(received, cc_file, offset, fwd_primer, rev_primer):

    pi, pd, ps = 0.018, 0.045, 0.025

    # received vector includes payload & both primers
    offset_str = list_to_string(offset)
    received_str = list_to_string(received)
    fwd_primer_str = list_to_string(fwd_primer)
    rev_primer_str = list_to_string(rev_primer)
    cc_folder = os.path.dirname(cc_file)
    last_slash = cc_folder.rfind('/')
    cc_folder = cc_folder[:last_slash]

    cmd = f"{cc_folder}/decode_prim -pi {pi} -pd {pd} -ps {ps} -dmax 10 -dmin -10 -file {cc_file} -offset {offset_str} -rec {received_str} -fprim {fwd_primer_str} -bprim {rev_primer_str}"

    with os.popen(cmd) as process:
        output = process.read()

    data = {}

    for line in output.splitlines():
        parts = line.split(":")
        if len(parts) == 2:
            key = parts[0].strip()
            values = list(map(int, parts[1].split()))
            data[key] = values

    #u_est = data.get("u_est", [])
    c_est = data.get("c_est", [])

    return c_est

def get_bcjr_estimate_no_prim(received, cc_file, offset):

    pi, pd, ps = 0.018, 0.045, 0.025

    # received vector includes payload & both primers
    offset_str = list_to_string(offset)
    received_str = list_to_string(received)
    cc_folder = os.path.dirname(cc_file)
    last_slash = cc_folder.rfind('/')
    cc_folder = cc_folder[:last_slash]

    cmd = f"{cc_folder}/decode -pi {pi} -pd {pd} -ps {ps} -dmax 10 -dmin -10 -file {cc_file} -offset {offset_str} -rec {received_str}"

    with os.popen(cmd) as process:
        output = process.read()

    data = {}

    for line in output.splitlines():
        parts = line.split(":")
        if len(parts) == 2:
            key = parts[0].strip()
            values = list(map(int, parts[1].split()))
            data[key] = values

    #u_est = data.get("u_est", [])
    c_est = data.get("c_est", [])

    return c_est

def levenshteinIterative(ar1, ar2):
    r"""
        Returns the Levenshtein distance between ar1 & ar2.
    """
    m = len(ar1)
    n = len(ar2)

    # Create a 2D array (m+1) x (n+1)
    dp = [[0] * (n + 1) for _ in range(m + 1)]

    # Initialize the first row and first column
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j

    # Fill the rest of the dp array
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if ar1[i - 1] == ar2[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                dp[i][j] = 1 + min(dp[i - 1][j],    # Remove
                                   dp[i][j - 1]#,    # Insert
                                   #dp[i - 1][j - 1] # Replace
                                  )

    # The last element of the array is the Levenshtein distance
    return dp[m][n]
