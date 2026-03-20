import subprocess

def run_encoder(file_name, message):
    cmd = ["./encode", "-file", file_name, "-msg"] + list(map(str, message))

    try:
        result = subprocess.run(cmd, text=True, capture_output=True, check=True)
        output = result.stdout.strip()
        return output.split()

    except subprocess.CalledProcessError as e:
        print("Error executing the command:", e)
        print("stderr:", e.stderr)
        return None

if __name__ == '__main__':
    file_name = "cc_3_2_2.json"
    message = [1, 0, 2, 3, 1, 0]
    encoded_output = run_encoder(file_name, message)

    # If needed, convert output to integers
    if encoded_output:
        codeword = list(map(int, encoded_output))
        print(codeword)

