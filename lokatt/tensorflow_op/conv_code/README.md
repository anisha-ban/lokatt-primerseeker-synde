# Folder `syndrome`

- contains txt files, each describing a specific convolutional code.
- Line 1: (c, b, m) (h_1, ...., h_c) OR (c, b, (m_1, .. , m_{c-b})) (h_1, ...., h_c)
  - c, b, m -> parameters of conv. code
  - h_1, ...., h_c -> each column in H(D) represented in decimal form

# Executable `convert`

- Converts a binary convolutional code (from among those in the folder syndrome) to quaternary
- To compile: `g++ -o convert generate_nonbin_json.cpp -I include/`
- Example usage: `./convert -q 4 -k 3 -binary syndrome/cc4_2_3.txt`
- Designed to run in current folder.
- Prints name of the generated JSON file.
- Results saved in the folder **syndrome_JSON**.

# Executable `encode`

- Encodes a message vector (quaternary) into a codeword, given a specified conv code (its JSON file in syndrome_JSON)
- Message length must be a multiple of code dimension
- To compile: `g++ -o encode encode.cpp -I include/`
- Example usage: `./encode -file syndrome_JSON/cc_3_2_4.json -msg 120301`
- Prints name of the generated JSON file.

# Executable `bcjr_decode`

- Is given as inputs:
  - an offset
  - a filename in syndrome_JSON
  - a received sequence (everything is assumed to be quaternary)
  - channel parameters: pi, pd and ps (insertion, deletion and substitution probabilties)
  - max & min drifts
- Returns the original codeword and information vector
- To compile: `g++ bcjr_decode.cpp -o bcjr_decode -I include/`
- Example usage:
  - `./bcjr_decode -file syndrome_JSON/cc_2_1_3.json -pi 0.01 -pd 0.01 -ps 0.025 -offset 0103211 -rec 3320201 -dmax 10 -dmin -10`
  - `./bcjr_decode -file syndrome_JSON/cc_2_1_3.json -pi 0.01 -pd 0.01 -ps 0.025 -offset 00000 -rec 32223 -dmax 10 -dmin -10`

# Executable `stack_decode`

- Is given as inputs:
  - an offset
  - a filename in syndrome_JSON
  - a received sequence (everything is assumed to be quaternary)
  - channel parameters: pi, pd and ps (insertion, deletion and substitution probabilties)
  - max & min drifts
- Returns the original codeword and information vector
- To compile: `g++ stack_decode.cpp -o stack_decode -I include/`
- Example usage:
  - `./stack_decode -file syndrome_JSON/cc_2_1_3.json -pi 0.01 -pd 0.01 -ps 0.025 -offset 0103211 -rec 3320201 -dmax 10 -dmin -10`
  - `./stack_decode -file syndrome_JSON/cc_2_1_3.json -pi 0.01 -pd 0.01 -ps 0.025 -offset 00000 -rec 32223 -dmax 10 -dmin -10`

# Executable `batch_decode`

- Is given as inputs:
  - an input file
    - every pair of consecutive lines:
      - first line is an offset vector, next being the received sequence (both in quaternary)
  - an output file to write to
      - corresponding decoded codewords written here
  - a filename in folder syndrome_JSON containing specifics of the convolutional code to be used
  - string specifying which decoder to use
  - channel parameters: pi, pd and ps (insertion, deletion and substitution probabilties)
  - max & min drifts
- observe the default parameters of stack decoder!
- To compile: `g++ batch_decode.cpp -o batch_decode -I include/`
- Example usage:
  - `./batch_decode -input temp.txt -output batch_dec.txt -cc syndrome_JSON/cc_2_1_3.json -dec stack -pi 0.01 -pd 0.01 -ps 0.025 -dmax 10 -dmin -10`

# Executable `decode_prim`

- Is given as inputs:
  - an offset
  - a filename in syndrome_JSON
  - a received sequence (everything is assumed to be quaternary)
  - channel parameters: pi, pd and ps (insertion, deletion and substitution probabilties)
  - max & min drifts
- Returns the decoded (with BCJR) codeword and information vector
- To compile: `g++ bcjr_decode_primers.cpp -o decode_prim -I include/`
- Example usage:
  - `./decode_prim -file syndrome_JSON/cc_2_1_3.json -pi 0.01 -pd 0.01 -ps 0.025 -offset 0103211 -rec 3320201 -dmax 10 -dmin -10 -fprim 0112303 -bprim 1320301`
  - `./decode_prim -file syndrome_JSON/cc_2_1_3.json -pi 0.01 -pd 0.01 -ps 0.025 -offset 00000 -rec 01132223132 -dmax 10 -dmin -10 -fprim 011 -bprim 132`


# Executable `get_info`

- Is given as inputs:
  - a codeword
  - a filename in syndrome_JSON
- Returns the corresponding information vector
- To compile: `g++ get_info_vec.cpp -o get_info -I include/`
- Example usage: `./get_info -file syndrome_JSON/cc_2_1_3.json -cw 0330012201113`
