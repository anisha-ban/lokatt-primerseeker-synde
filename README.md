# Lokatt: PrimerSeeker and Synde

- Forked from [lokatt](https://github.com/chunxxc/lokatt) by Xu et al. based on [1]
- Presents the Lokatt-based implementations of two new algorithms based on the work `SynDe: Syndrome--guided Decoding of Raw Nanopore Reads` [Arxiv version](https://arxiv.org/abs/2604.01054)
- The `my-extension` branch of this repository includes these our novel algorithms PrimerSeeker and Synde.
    - PrimerSeeker: a dedicated algorithm that locates the start of a primer in the raw read
    - Synde: a solution for basecaller-decoder integration that performs convolutional decoding by performing a constrained beam search -  one that exploits the syndrome trellis representation of the concerned convolutional code. Its main advantage is that its complexity is independent of the memory of the convolutional code.
- Thanks to [Roman Sokolovskii](https://github.com/rsokolovskii) for contributing to this project!!

## Download and installation

Tested in NGC container: "nvcr.io/nvidia/tensorflow:22.07-tf2-py3"
```bash
git clone --recursive -b my-extension https://github.com/anisha-ban/lokatt-primerseeker-synde
cd lokatt-primerseeker-synde/
./install_lokatt.sh
pip install ./
cd ..
```


Also run the following commands to compile the cpp files for convolutional encoding & decoding operations: (needed to run the Lokatt decoder)
```bash
export FOLDER_PATH=lokatt/tensorflow_op/conv_code
g++ -o $FOLDER_PATH/encode $FOLDER_PATH/encode.cpp -I $FOLDER_PATH/include/
g++ $FOLDER_PATH/bcjr_decode.cpp -o $FOLDER_PATH/decode -I $FOLDER_PATH/include/
g++ $FOLDER_PATH/bcjr_decode_primers.cpp -o $FOLDER_PATH/decode_prim -I $FOLDER_PATH/include/
g++ $FOLDER_PATH/get_info_vec.cpp -o $FOLDER_PATH/get_info -I $FOLDER_PATH/include/
```

## Usage

- The original functionality (basecaller) are preserved and the information on the use of these functions can be found in `old-readme.md`.
- Instructions on the usage of PrimerSeeker and SynDe are given below.

### PrimerSeeker

To set up primer search, we need
- a fast5 file containing the raw reads we wish to scan
- a JSON file that specifies in the respective (read id, primer) pairs.

While searching for the primer, the module processes every raw read in overlapping segments of length `seg_length`. Use `-batch` to specify how many reads must be processed in parallel.

Example usage:
```bash
  lokatt primer_search -fast5 example_files/raw_data/FAR64318_97d55db5_97.fast5 \
                       -json example_files/sim_targets/FAR64318_97d55db5_97.json \
                       -output output/primer_analysis \
                       -batch 50 -seg_length 4000
```

Note that we use `primer_search_fak` when we feed as input, the HDF5 files created in [Chandak et al.'s repository](https://github.com/shubhamchandak94/nanopore_dna_storage).

### Synde

We implement CUDA kernels for decoding convolutional codes & marker codes. These kernels can be invoked with Lokatt modules that accept the following inputs:
  - `-fast5`: a fast5 file
  - `-bam`: corresponding bam file
  - `-batch`: batch size
  - `-name`: where simulation results must be stored
  - `-payload_length`: specify the target payload length
  - `-code`: to specify if you
    - just want to basecall the payload `base`
    - run a marker code: `marker`
      - additionally specify `-n_marker` and `-marker`: marker interval and marker symbols
    - run a convolutional code: `conv`
      - additionally specify `-conv_json_file` to indicate where the file containing details about the parity check matrix is stored
    - run a convolutional code + marker code: `conv+marker`
      - additionally specify `-conv_json_file`, `-n_marker` and `-marker`
      - to run the decoder for the convolutional code separately, use `conv+marker-sep`, specify `-conv_json_file`, `-n_marker` and `-marker` as before, and also add either `-dec bcjr` or `-dec stack` to indicate which decoder must be used


Example usage:
```bash
  lokatt decoder -code base -fast5 example_files/raw_data/FAR64318_97d55db5_97.fast5 -bam example_files/alignments/FAR64318_97d55db5_97.sorted.bam -sim_list_json output/primer_analysis/FAR64318_97d55db5_97.json -batch 1 -name test_sim.json
```

```bash
  lokatt decoder -code base -fast5 example_files/raw_data/FAR64318_97d55db5_97.fast5 -bam example_files/alignments/FAR64318_97d55db5_97.sorted.bam -sim_list_json output/primer_analysis/FAR64318_97d55db5_97.json -batch 1 -name test_sim.json
```

```bash
  lokatt decoder -code marker -n_marker 6 -marker AAC -fast5 fast5_dataset/FAR64318_97d55db5_97.fast5 -bam output/alignments/FAR64318_97d55db5_97.sorted.bam -sim_list_json output/primer_analysis/FAR64318_97d55db5_97.json -batch 1 -name test_sim.json
```

Note that we use `decoder_fak` when we feed as input, the HDF5 files created in [Chandak et al.'s repository](https://github.com/shubhamchandak94/nanopore_dna_storage).

# References
[1] X. Xu, N. Bhalla, P. Ståhl, and J. Jaldén, “Lokatt: a hybrid DNA nanopore basecaller with an explicit duration hidden Markov model and a residual LSTM network,” BMC Bioinformatics, vol. 24, no. 1, p. 461, Dec. 2023, doi: 10.1186/s12859-023-05580-x.
