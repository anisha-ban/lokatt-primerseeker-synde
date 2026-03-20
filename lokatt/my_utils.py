import numpy as np
import pysam

#

def diffs(x):
  x = np.array(x)
  diff = list()
  for i in range(len(x)-1):
    diff.append(np.abs(x[i+1]-x[i]))
  diff = np.array(diff)
  return diff

def estimate_mu(signals,window_size=4,diff_thre=0.4):
  signals = signals.reshape(-1)
  sig_means = means_windowing(signals, window_size)#median
  differences = diffs(sig_means)
  duration = len(signals)/np.sum(differences > diff_thre)
  if duration > 20:
    duration = 20
  mu = 0.0927*duration+1.1454
  return mu

def means_windowing(x,size=4):
  x = np.array(x)
  x_ = np.zeros((x.size-size+1,size))
  for i in range(size-1):
    x_[:,i] = x[i:-size+i+1]
  x_[:,-1] = x[size-1:]
  means = np.median(x_,axis=1)
  return means

# reference extraction
def get_reference_alignment(bam_file, read_id):
  with pysam.AlignmentFile(bam_file, "rb") as bam:
    for read in bam.fetch():
      if read.query_name == read_id:
        return {
                    "reference_name": read.reference_name,
                    "reference_start": read.reference_start,
                    "reference_end": read.reference_end,
                    "cigar_string": read.cigarstring,
                    "mapping_quality": read.mapping_quality,
                    "is_reverse": read.is_reverse,
                        }
  return None

def med_mad(x, factor=1.4826):
    """
    Calculate signal median and median absolute deviation
    """
    med = np.median(x)
    mad = np.median(np.absolute(x - med)) * factor
    return med, mad

def trim(signal, window_size=40, threshold_factor=3.0, min_elements=3):

    med, mad = med_mad(signal[-(window_size*25):])
    threshold = med + mad * threshold_factor
    num_windows = len(signal) // window_size

    for pos in range(num_windows):

        start = pos * window_size
        end = start + window_size

        window = signal[start:end]

        if len(window[window > threshold]) > min_elements:
            if window[-1] > threshold:
                continue
            return end, len(signal)

    return 0, len(signal)

def preprocess_raw(x, min_samples=1000):
    start, end = trim(x)
    # REVISIT: we can potentially trim all the signal if this goes wrong
    if end - start < min_samples:
        start = 0
        end = len(x)
        #sys.stderr.write("badly trimmed read\n")

    med, mad = med_mad(x[start:end])
    norm_signal = (x[start:end] - med) / mad
    return norm_signal


def get_fast5_raw_signal_from_hdf5_data(raw_data):
    raw_data = np.array(raw_data)
    # create fast5 (from https://nanoporetech.github.io/fast5_research/examples.html)
    # example of how to digitize data
    start, stop = int(min(raw_data - 1)), int(max(raw_data + 1))
    rng = stop - start
    digitisation = 8192.0
    bins = np.arange(start, stop, rng / digitisation)
    # np.int16 is required, the library will refuse to write anything other
    if raw_data.dtype == np.int16:
        raw_data_binned = raw_data
    else:
        raw_data_binned = np.digitize(raw_data, bins).astype(np.int16)

    scaling = rng / digitisation
    offset = int(0)
    scaled = np.array(scaling * (raw_data_binned + offset), dtype=np.float32)
    return preprocess_raw(scaled)

def find_primer_start(bam_file, read_id, reference, primer_sequence):
  # Get read alignment details
  alignment = get_reference_alignment(bam_file, read_id)
  if not alignment:
    return None  # Read not found

  # Extract reference sequence in the read-aligned region
  ref_seq = reference.fetch(alignment["reference_name"],
                            alignment["reference_start"],
                            alignment["reference_end"])

  # Find primer in this sequence
  primer_index = ref_seq.find(primer_sequence)
  if primer_index == -1:
    return None  # Primer not found in this region

  primer_start = alignment["reference_start"] + primer_index
  return primer_start
