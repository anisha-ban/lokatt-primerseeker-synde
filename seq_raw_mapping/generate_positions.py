from map_moves import map_moves_to_positions
import sys
import pysam
import tqdm

# 1. Generate the bam file with the move table in it:
# > ~/Downloads/ont-guppy-cpu/bin/guppy_basecaller -c ~/Downloads/ont-guppy-cpu/data/dna_r9.4.1_450bps_fast.cfg -i example_fast5/ --moves_out --bam_out --save_path guppy_output/
# 2. Generate the positions file using generate_positions.py:
# > python generate_positions.py /Users/romanso/workspace/dna/code/DNA-Concat/Test/guppy_output/pass/bam_runid_97d55db5b11685d0d0225c21d671e51584727b05_0_0.bam > ../Test/seq_raw_mapping/resquiggled_positions.dat
# 3. Use the generated positions file to extract segments of raw reads that correspond to arbitrary basecalled sequences.
# See extract_segment.py for an example.
if __name__ == '__main__':
    bam_fname = sys.argv[1]
    #bam_fname = '/Users/romanso/workspace/dna/code/DNA-Concat/Test/guppy_output/pass/bam_runid_97d55db5b11685d0d0225c21d671e51584727b05_0_0.bam'

    with pysam.AlignmentFile(bam_fname, "rb", check_sq=False) as bam:
        for sam_record in tqdm.tqdm(bam):
            read_id = sam_record.query_name
            seq = sam_record.get_forward_sequence()
            currents_len = int(sam_record.get_tag("ns"))
            offset = int(sam_record.get_tag("ts"))
            mv = sam_record.get_tag("mv")
            stride = int(mv[0])
            moves = mv[1:]

            # Each '1' in the moves corresponds to a base in the basecalled seq.
            assert(sum(moves) == len(seq))

            positions = map_moves_to_positions(stride, offset, moves)

            # The last one counts until the end of the zeros in the moves
            # to reflect where the samples belonging to the last nucleotide end.
            assert(len(positions) == len(seq) + 1)

            print(read_id, stride, offset)
            print(seq)
            print(positions)
            print()