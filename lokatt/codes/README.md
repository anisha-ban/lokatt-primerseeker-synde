# Executable `convert`

- Converts a binary convolutional code (from among those in the folder syndrome) to quaternary
- To compile: `g++ -o convert convert_to_json.cpp -I /home/ge73wor/dss/lokatt/lokatt/tensorflow_op/conv_code/include/`
- Example usage: `./convert -q 4 -k 3 -binary syndrome/cc4_2_3.txt`
- Designed to run in current folder.
- Prints name of the generated JSON file.
