# pip install ont-fast5-api
from ont_fast5_api.fast5_interface import get_fast5_file
import numpy as np
import sys
import matplotlib.pyplot as plt
from local_aligner import local_aligner, align_top
from map_moves import extract_raw_current_fragment

def read_positions_file(positions_fname):
    """
    Parse a file containing sequence records in the format:
    read_id stride offset
    sequence
    positions
    <blank line>

    Returns:
        list of dicts, each containing:
            - read_id (str)
            - stride (int)
            - offset (int)
            - seq (str)
            - positions (numpy array of int)
    """
    records = {}

    with open(positions_fname) as f:
        while True:
            # Read header line
            header = f.readline().strip()
            if not header:  # End of file
                break

            # Parse header
            read_id, stride, offset = header.split()
            
            stride = int(stride)
            offset = int(offset)
            
            # Read sequence and positions
            seq = f.readline().strip()
            positions = np.array([int(x) for x in f.readline().strip()[1:-1].split(', ')])

            # Skip blank line
            f.readline()

            # Store record
            records[read_id] = {
                'read_id': read_id,
                'stride': stride,
                'offset': offset,
                'seq': seq,
                'positions': positions
            }

    return records


# 1. Generate the bam file with the *move table* in it:

# > ~/Downloads/ont-guppy-cpu/bin/guppy_basecaller -c ~/Downloads/ont-guppy-cpu/data/dna_r9.4.1_450bps_fast.cfg -i fast5_dataset/ --moves_out --bam_out --save_path guppy_output/

# guppy_basecaller -i fast5_dataset/ --flowcell FLO-MIN106 --kit SQK-LSK109 --moves_out --bam_out --save_path output/basecall/guppy/

# guppy_basecaller -i fast5_dataset/ -c /opt/ont/guppy/data/dna_r9.4.1_450bps_fast.cfg --moves_out --bam_out --save_path output/basecall/guppy/

# 2. Generate the positions file using generate_positions.py:
# > python generate_positions.py /Users/romanso/workspace/dna/code/DNA-Concat/Test/guppy_output/pass/bam_runid_97d55db5b11685d0d0225c21d671e51584727b05_0_0.bam > ../Test/seq_raw_mapping/resquiggled_positions.dat

# > python generate_positions.py ../output/basecall/guppy/pass/bam_runid_97d55db5b11685d0d0225c21d671e51584727b05_0_0.bam > resquiggled_positions_pass.dat

# > python generate_positions.py ../output/basecall/guppy/fail/bam_runid_97d55db5b11685d0d0225c21d671e51584727b05_0_0.bam > resquiggled_positions_fail.dat

# 3. Use the generated positions file to extract segments of raw reads that correspond to arbitrary basecalled sequences.
# See extract_segment.py for an example.


r"""
def main_verbose(read_id, primer, positions_fname):

    #with get_fast5_file(raw_fname, mode="r") as f5:
    #    raw_read = f5.get_read(read_id)
    #    raw_data = raw_read.get_raw_data()

    positions_records = read_positions_file(positions_fname)

    read_record = positions_records[read_id]
    #print(read_record)
    #primer_seq_start = read_record['seq'].find(primer)

    aligner = local_aligner()
    al = align_top(primer, read_record['seq'], aligner=aligner)
    score, aligned_seq1, pattern, aligned_seq2, _alignment = al
    search_pattern = ''
    for t in aligned_seq2:
        if t != '-':
            search_pattern += t#.append(t)
    primer_seq_start = read_record['seq'].find(search_pattern)

    primer_seq_end = primer_seq_start + len(primer)

    read_positions = read_record['positions']
    raw_primer_start = read_positions[primer_seq_start]
    raw_primer_end = read_positions[primer_seq_end]

    #current_fragment = extract_raw_current_fragment(raw_data, read_positions, primer_seq_start, primer_seq_end)

    base_positions = read_positions[primer_seq_start : primer_seq_end + 1]
    #print(f"base_positions: [{','.join(map(str, base_positions))}]")

    return score, aligned_seq1, pattern, aligned_seq2, base_positions
"""

def main():
    raw_fname = sys.argv[1]
    read_id = sys.argv[2]
    primer = sys.argv[3] #'TGCGGTAGATAAAGACGGTA'#"CTGGAAAACATTGTTCGTAA"
    positions_fname = sys.argv[4]#"resquiggled_positions_fail.dat"#"../Test/seq_raw_mapping/resquiggled_positions.dat"
    #raw_fname = "../Test/example_fast5/FAR64318_97d55db5_97.fast5"

    with get_fast5_file(raw_fname, mode="r") as f5:
        raw_read = f5.get_read(read_id)
        raw_data = raw_read.get_raw_data()

    positions_records = read_positions_file(positions_fname)

    read_record = positions_records[read_id]
    #print(read_record)
    #primer_seq_start = read_record['seq'].find(primer)

    aligner = local_aligner()
    al = align_top(primer, read_record['seq'], aligner=aligner)
    score, aligned_seq1, pattern, aligned_seq2, _alignment = al
    search_pattern = ''
    for t in aligned_seq2:
        if t != '-':
            search_pattern += t #.append(t)
    primer_seq_start = read_record['seq'].find(search_pattern)

    primer_seq_end = primer_seq_start + len(primer)

    read_positions = read_record['positions']
    raw_primer_start = read_positions[primer_seq_start]
    raw_primer_end = read_positions[primer_seq_end]

    current_fragment = extract_raw_current_fragment(raw_data, read_positions, primer_seq_start, primer_seq_end)

    base_positions = read_positions[primer_seq_start : primer_seq_end + 1]
    #print(f"base_positions: [{','.join(map(str, base_positions))}]")
    print(score)
    print(aligned_seq1)
    print(pattern)
    print(aligned_seq2)
    print(f"[{','.join(map(str, base_positions))}]")
    #print(f"base-dwell-times: {base_positions[1:] - base_positions[:-1]}")

def main_explicit(raw_fname, read_id, primer, positions_fname):

    with get_fast5_file(raw_fname, mode="r") as f5:
        raw_read = f5.get_read(read_id)
        raw_data = raw_read.get_raw_data()

    positions_records = read_positions_file(positions_fname)

    read_record = positions_records[read_id]

    aligner = local_aligner()
    al = align_top(primer, read_record['seq'], aligner=aligner)
    score, aligned_seq1, pattern, aligned_seq2, _alignment = al
    search_pattern = ''
    for t in aligned_seq2:
        if t != '-':
            search_pattern += t#.append(t)
    primer_seq_start = read_record['seq'].find(search_pattern)

    primer_seq_end = primer_seq_start + len(primer)

    read_positions = read_record['positions']
    raw_primer_start = read_positions[primer_seq_start]
    raw_primer_end = read_positions[primer_seq_end]

    current_fragment = extract_raw_current_fragment(raw_data, read_positions, primer_seq_start, primer_seq_end)

    base_positions = read_positions[primer_seq_start : primer_seq_end + 1]
    return score, aligned_seq1, pattern, aligned_seq2, base_positions


if __name__ == '__main__':
    main()
