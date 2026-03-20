import numpy as np

"""
Converts the move table that's emitted by the basecaller into positions
of each base. Each '1' in the moves list indicates a transition to
a new base. Conversely, a '0' indicates that no transition happened.
Each element in the moves list corresponds to a minimum a step of 'stride'
consequtive positions in the current samples list.
The moves start from the initial 'offset'.
The moves table is described in more detail here:
https://github.com/hiruna72/squigualiser/blob/main/docs/move_table.md
"""
def map_moves_to_positions(stride, offset, moves):
    positions = [offset] # the first nucleotide starts at 'offset'
    acc_pos = offset
    assert(moves[0] == 1) # the first nucleotide should correspond to the first move
    for m in moves[1:]:
        acc_pos += stride
        if m == 1:
            positions.append(acc_pos)
    positions.append(acc_pos) # to show where the last one ends
    # This is more compact but less readable way to do it.
    # Plus, it doesn't add the final number that shows where the last one ends.
    #scaled_moves =  np.arange(len(moves)) * stride
    #return scaled_moves[np.where(np.array(moves) == 1)] + offset
    return positions

"""
Extracts the fragment of the raw 'currents' list that corresponds to
the region from 'start'-th to 'end'-th basecalled nucleotide [start, end].
The positions must be generated from the move table with the method
'#map_moves_to_positions' above.
The current samples are returned from the beginning of the 'start'-th
nucleotide to the end of the 'end'-th nucleotide.
For example, to get the current samples corresponding to the first
nucleotide, use 'extract_raw_current_fragment(currents, positions, 0, 0)'
"""
def extract_raw_current_fragment(currents, positions, start, end):
    return currents[positions[start]:positions[end]]


if __name__ == '__main__':
    stride = 5
    offset = 10
    moves = [1,0,1,1,0,0,0,1,0,0]
    positions = map_moves_to_positions(stride, offset, moves)

    currents = np.arange(100)
    fragment_1 = extract_raw_current_fragment(currents, positions, 0, 0)
    fragment_2_3 = extract_raw_current_fragment(currents, positions, 2, 3)
    print("Stride:   ", stride)
    print("Offset:   ", offset)
    print("Moves:    ", moves)
    print("Positions:", positions)
    print()
    print()
    print("Fragment[0,0]:", fragment_1)
    print("Fragment[2,3]:", fragment_2_3) # last two nucleotides
