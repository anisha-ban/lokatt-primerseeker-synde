import os
import subprocess

# This file converts all binary convolutional codes in the txt files in the folder `CC_codes/syndrome`, converts them to quaternary codes and stores these representations in JSON files in the folder `syndrome_JSON`

def process_txt_files(subfolder: str):
    # Get the absolute path of the subfolder
    subfolder_path = os.path.abspath(subfolder)

    # Look for all txt files in the subfolder
    txt_files = [f for f in os.listdir(subfolder_path) if f.endswith(".txt")]

    for txt_file in txt_files:
        os.system(f"./convert -q 4 -binary {os.path.join(subfolder, txt_file)}")

if __name__ == "__main__":
    #subfolder = "syndrome"
    #process_txt_files(subfolder)
    subfolder = "syndrome/chandak_codes"
    process_txt_files(subfolder)
