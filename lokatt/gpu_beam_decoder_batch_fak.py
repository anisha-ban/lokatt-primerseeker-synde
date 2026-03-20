from __future__ import absolute_import
import math
from random import randint, shuffle
import numpy as np
import pysam
import tensorflow as tf
import argparse
from argparse import ArgumentDefaultsHelpFormatter, ArgumentParser
import os, json
import time
import datetime
import sys
import h5py
import threading
from tqdm import tqdm
from tensorflow.python.platform import resource_loader

from .model_2RES2BI512_resoriginal import Model_RESBi
from ont_fast5_api.fast5_interface import get_fast5_file
from .local_aligner import local_aligner, align_top
#import ..segmentator.extract_reads
from .my_utils import get_reference_alignment, find_primer_start, get_fast5_raw_signal_from_hdf5_data
from .utils_dna import prepro_signal,base2num,seg_assembler, estimate_duration
from .utils_code import *
from .tensorflow_op.dnaseq_beam_im import dnaseq_beam_decoder_base, dnaseq_beam_decoder_conv, dnaseq_beam_decoder_marker, dnaseq_beam_decoder_conv_marker


sys.path.append("conv_code")

PATH_TEMP_FILE = "lokatt/tensorflow_op/conv_code/temp_in.txt"
PATH_TEMP_FILE2 = "temp_in.txt"
PATH_DECODED_FILE = "lokatt/tensorflow_op/conv_code/temp_out.txt"
PATH_DECODED_FILE2 = "temp_out.txt"
CPP_EXEC_FILE = "lokatt/tensorflow_op/conv_code/batch_decode"

# parse keyboard inputs
def str2bool(v):
  if v.lower() in ('yes', 'True','true', 't', 'y', '1'):
    return True
  elif v.lower() in ('no','Flase', 'false', 'f', 'n', '0'):
    return False
  else:
    raise ArgumentTypeError('Boolean value expected.')

def argparser():
  parser = ArgumentParser(formatter_class=ArgumentDefaultsHelpFormatter,add_help=False)

  # where to write results (folder)
  parser.add_argument('-results_file', '--results_file', default='output/decode/',type=str,help='where to save decoding sim results')

  # model inputs
  parser.add_argument('-tf_weights','--tf_weights_path',default='lokatt/model/default/my_checkpoint',type=str,help='TF weights path default using lokatt/model/default/my_checkpoint')
  parser.add_argument('-kmer','--K',type = int,default = 5, help=argparse.SUPPRESS)
  parser.add_argument('-hdf5','--hdf5_file',default='',type=str,help='input file to be examined')
  parser.add_argument('-sim_list_json','--json_file',default='',type=str,
                      help='JSON file from which simulation entries must be read. each entry must contain the raw signal ID, forward primers (and reverse primer?) and the estimated starting position of the primer in the raw signal')
  parser.add_argument('-ll',type=str2bool,default=True,help=argparse.SUPPRESS)
  parser.add_argument('-norm_sig',type=str2bool,default=True,help=argparse.SUPPRESS)

  # files for extracting reference sequence
  parser.add_argument('-oligos_file',type=str, help="Ground truth sequence")
  parser.add_argument('-reads_ref_json',type=str, default='', help="minimap alignments")

  # sim params
  parser.add_argument('-batch',type=int,default=100,help='batch size, default 100')
  parser.add_argument('-seg_length',type = int,default = 4096, help='length of signals used for one viterbi,default 4096')
  parser.add_argument('-payload_length',type = int,default = 100, help='number of bases in payload')
  parser.add_argument('-primer_length',type = int,default = 100, help='number of bases in primer')
  parser.add_argument('-beam',type=int,default=512,help='number of beams, default 512')
  parser.add_argument('-primer_search', default='lokatt', type=str, help='starting position of primer as given by Lokatt/Guppy?')
  parser.add_argument('-code', type=str, help='which inner code to use: marker/conv/base')
  parser.add_argument('-cw_thresh', type=float, default=float(-math.inf), help='decoded codewords with score less than this threshold will be discarded and thus will not contribute to FER figures')
  parser.add_argument('-marker_interval', type=int, default=5, help='marker inserted after so many symbols')
  parser.add_argument('-marker', type=str, default="AAC", help='marker sequence')
  parser.add_argument('-conv_json_file', type=str, default="lokatt/tensorflow_op/conv_code/syndrome_JSON/cc_2_1_5.json", help='convolutional code to be used: give full path to JSON file')

  return parser

def parse_arguments(sys_input):
  parser = argparser()
  return parser.parse_args(sys_input)

def get_params(args):
  PARAMS = parse_arguments(args)
  return PARAMS

def means_windowing(x,size=4):
  x = np.array(x)
  x_ = np.zeros((x.size-size+1,size))
  for i in range(size-1):
    x_[:,i] = x[i:-size+i+1]
  x_[:,-1] = x[size-1:]
  means = np.median(x_,axis=1)
  return means

def diffs(x):
  x = np.array(x)
  diff = list()
  for i in range(len(x)-1):
    diff.append(np.abs(x[i+1]-x[i]))
  diff = np.array(diff)
  return diff

def estimate_mu(signals,window_size=4,diff_thre=0.4):
  signals = signals.reshape(-1)
  sig_means = means_windowing(signals,window_size)#median
  differences = diffs(sig_means)
  duration = len(signals)/np.sum(differences>diff_thre)
  if duration > 20:
    duration = 20
  mu = 0.0927*duration+1.1454
  return mu

def get_kmer_seq(seq):
  global base_dict
  global PARAMS
  seq_int = [base_dict[base] for base in seq]

  kmer_seq = []
  kmer = sum([seq_int[i] * (4 ** i) for i in range(PARAMS.K)])

  kmer_seq.append(kmer)
  for i in range(PARAMS.K, len(seq_int)):
    kmer = ((kmer - seq_int[i - PARAMS.K]) // 4) + (seq_int[i] * (4 ** (PARAMS.K - 1)))
    kmer_seq.append(kmer)

  return kmer_seq


def get_decoded_output(kmer_seq):
  global base_dict
  global PARAMS

  kmer_seq = [o for o in kmer_seq if o>=0]
  bases = base2num(kmer_seq, PARAMS.K, 1, 1)
  temp_base = bases[0]

  for j in range(1,len(bases)):
    temp_base += bases[j][-1]

  return temp_base


def read_fasta_to_dict(fa_file):
#Returns dictionary with sequence IDs as keys and sequences as values

    sequences = {}
    current_id = None
    current_sequence = []

    with open(fa_file, 'r') as f:
        for line in f:
            line = line.strip()

            if line.startswith('>'):
                # If we have a previous sequence, store it
                if current_id is not None:
                    sequences[current_id] = ''.join(current_sequence)

                current_id = line[1:]  # Remove '>'
                current_sequence = []

            elif line:  # Non-empty line (sequence data)
                current_sequence.append(line)

    # last sequence
    if current_id is not None:
        sequences[current_id] = ''.join(current_sequence)

    return sequences


def main(args):
  global base_dict
  global PARAMS

  base_dict = {'A': 0, 'C': 1, 'G': 2, 'T': 3, 'a': 0, 'c': 1, 'g': 2, 't': 3}
  int_dict = {0:'A', 1:'C', 2:'G', 3:'T'}

  # PARAMS
  PARAMS = args
  f5_file = PARAMS.hdf5_file
  json_file_in = PARAMS.json_file

  transition_probability = np.load(resource_loader.get_path_to_datafile('transition_5mer_ecoli.npy')).astype(np.float32)
  seg_length = np.int32(PARAMS.seg_length)
  batch_size = PARAMS.batch
  init_payload_length = np.int32(PARAMS.payload_length)
  payload_length = init_payload_length
  primer_length = PARAMS.primer_length
  primer_offset = 0

  cw_thresh = float(PARAMS.cw_thresh)
  code_params = ""

  if PARAMS.code == 'marker':
    marker_int = [base_dict[base] for base in PARAMS.marker]
    mark_code = MarkerCode(marker_int,PARAMS.marker_interval)
    code_params = f"{PARAMS.marker_interval}_{PARAMS.marker}"
    num_marker_symbols = math.floor(payload_length / PARAMS.marker_interval) * len(PARAMS.marker)
    rate = PARAMS.marker_interval / (PARAMS.marker_interval + len(PARAMS.marker))
  elif PARAMS.code == 'conv':
    if os.path.exists(PARAMS.conv_json_file):
      cc_code = ConvCode(PARAMS.conv_json_file)
      total_states, numInputs, allowed_edges, term_cs, term_inp, term_ns, term_offsets = cc_code.process_conv_json()
    else:
      raise Exception(f'{PARAMS.conv_json_file} NOT FOUND!!')
    code_params = f"{cc_code.c}_{cc_code.b}_{cc_code.K}"
    if (payload_length - cc_code.num_term_symbols) % cc_code.c != 0:
      payload_length += cc_code.c - ((payload_length - cc_code.num_term_symbols) %  cc_code.c)
    assert (payload_length - cc_code.num_term_symbols) % cc_code.c == 0
    conv_codeword_length = payload_length
    rate = ((payload_length - cc_code.num_term_symbols) * cc_code.b // cc_code.c) / payload_length
    print(f"Payload_length = cw length = {payload_length}, rate={rate}")
  elif PARAMS.code == 'conv+marker' or PARAMS.code == 'conv+marker-sep':
    # conv code
    if os.path.exists(PARAMS.conv_json_file):
      cc_code = ConvCode(PARAMS.conv_json_file)
      total_states, numInputs, allowed_edges, term_cs, term_inp, term_ns, term_offsets = cc_code.process_conv_json()
    else:
      raise Exception(f'{PARAMS.conv_json_file} NOT FOUND!!')
    # marker code
    marker_int = [base_dict[base] for base in PARAMS.marker]
    mark_code = MarkerCode(marker_int,PARAMS.marker_interval)
    code_params = f"cc:{cc_code.c}_{cc_code.b}_{cc_code.K}_marker:{PARAMS.marker_interval}_{PARAMS.marker}"
    if PARAMS.code == 'conv+marker-sep':
        code_params = f"{code_params}-sep"
    # determine payload length
    marker_block_length = PARAMS.marker_interval + len(PARAMS.marker)
    conv_codeword_length = math.floor(payload_length * PARAMS.marker_interval / marker_block_length)
    if (conv_codeword_length - cc_code.num_term_symbols) % cc_code.c != 0:
      conv_codeword_length += cc_code.c - ((conv_codeword_length - cc_code.num_term_symbols) %  cc_code.c)
    assert (conv_codeword_length - cc_code.num_term_symbols) % cc_code.c == 0
    num_marker_symbols = math.floor(conv_codeword_length / PARAMS.marker_interval) * len(PARAMS.marker)
    payload_length =  conv_codeword_length + num_marker_symbols
    rate = ((conv_codeword_length - cc_code.num_term_symbols) * cc_code.b // cc_code.c) / payload_length
    print(f"code_params: {code_params}")
    print(f"payload_length={payload_length}. rate={rate}, cw length={conv_codeword_length}, markers: {num_marker_symbols}")
  elif PARAMS.code == 'base':
    rate = 1

  payload_length = int(payload_length)
  debug_file = os.path.join(PARAMS.results_file, f'{PARAMS.code}_{code_params}.dat')
  assert seg_length > payload_length * 10 * 1.7, f"seg_length must be larger: not enough to accommodate 10 samples for each of {payload_length} bases."

  if 'unet' in PARAMS.tf_weights_path:
    myNN = Model_UNET(kmer=PARAMS.K)
  else:
    myNN = Model_RESBi(kmer=PARAMS.K)

  test = myNN(np.random.rand(1,4096,1).astype(np.float32))
  myNN.load_weights(PARAMS.tf_weights_path)
  tf_trans = tf.constant(transition_probability)

  duration = np.zeros([batch_size, 16], dtype=np.float32)
  tail_factor = np.zeros([batch_size], dtype=np.float32)
  l_duration = np.zeros((16), dtype=np.float32)
  l_tail = 0.8

  # load data from json_file_in
  with open(json_file_in, 'r') as f:
    sim_entries = json.load(f)
    
  entry1 = sim_entries[0]
  lokatt_pos = entry1.get("lokatt_position")
  if isinstance(lokatt_pos, dict):
    primer_offset = next(iter(lokatt_pos))
    for entry in sim_entries[1:]:
        lokatt_pos = entry.get("lokatt_position")
        primer_offset_ = next(iter(lokatt_pos))
        assert int(primer_offset) == int(primer_offset_), "inconsistent primer offset"
    primer_offset = int(primer_offset)
    primer_length -= primer_offset
    
  batch_duration = np.zeros((batch_size, 16)).astype(np.float32)
  batch_tail = np.zeros(batch_size).astype(np.float32)
  batch_input = np.zeros((batch_size, PARAMS.seg_length, 1)).astype(np.float32) - 100
  batch_fwd_primers = np.zeros((batch_size, primer_length)).astype(np.int32)
  batch_back_primers = np.zeros((batch_size, primer_length)).astype(np.int32)
  batch_offsets = np.zeros((batch_size, payload_length)).astype(np.int32)
  batch_codewords = np.zeros((batch_size, payload_length)).astype(np.int32)
  read_id_list = [''] * batch_size
    
  # file to store simulation results
  json_file_out = PARAMS.results_file

  if os.path.exists(json_file_out):
    with open(json_file_out, 'r') as f:
      data_out = json.load(f)
  else:
    data_out = []
  if PARAMS.code == 'base' or PARAMS.code == 'conv':
    sim_results = {
                    "numIterations" : 0,
                    "num_incomplete_paths": 0,
                    "frameErrors" : 0,
                    "symbolErrors" : 0,
                    "FER" : 0.0,
                    "SER":0.0,
                    "avg_computations":0.0,
                    "datetime" : str(datetime.datetime.now()),
                    "f5_file": str(f5_file),
                    "primer_search": str(PARAMS.primer_search),
                    "primer_offset" : primer_offset,
                    "num_beams": int(PARAMS.beam),
                    "code" : PARAMS.code,
                    "code_params" : code_params,
                    "rate" : rate,
                    "payload_length" : payload_length,
                    "cw_thresh" : cw_thresh,
                    "correct_decoding_scores" : [],
                    "misdecoding_scores" : [],
                    "hamming_distance" :  [],
                    "lev_distance" :  []
                  }
  elif PARAMS.code == 'marker':
    sim_results = {
                    "numIterations" : 0,
                    "num_incomplete_paths": 0,
                    "frameErrors" : 0,
                    "symbolErrors" : 0,
                    "FER" : 0.0,
                    "SER":0.0,
                    "avg_computations":0.0,
                    "datetime" : str(datetime.datetime.now()),
                    "f5_file": str(f5_file),
                    "primer_search": str(PARAMS.primer_search),
                    "primer_offset" : primer_offset,
                    "num_beams": int(PARAMS.beam),
                    "code" : PARAMS.code,
                    "code_params" : code_params,
                    "rate" : rate,
                    "payload_length" : payload_length,
                    "num_markers" : num_marker_symbols,
                    "cw_thresh" : cw_thresh,
                    "correct_decoding_scores" : [],
                    "misdecoding_scores" : [],
                    "hamming_distance" :  [],
                    "lev_distance" :  []
                  }
  elif PARAMS.code == 'conv+marker':
    sim_results = {
                    "numIterations" : 0,
                    "num_incomplete_paths": 0,
                    "frameErrors" : 0,
                    "symbolErrors" : 0,
                    "FER" : 0.0,
                    "SER":0.0,
                    "avg_computations":0.0,
                    "datetime" : str(datetime.datetime.now()),
                    "f5_file": str(f5_file),
                    "primer_search": str(PARAMS.primer_search),
                    "primer_offset" : primer_offset,
                    "num_beams": int(PARAMS.beam),
                    "code" : PARAMS.code,
                    "code_params" : code_params,
                    "rate" : rate,
                    "payload_length" : payload_length,
                    "num_markers" : num_marker_symbols,
                    "conv_codeword_length" : conv_codeword_length,
                    "cw_thresh" : cw_thresh,
                    "correct_decoding_scores" : [],
                    "misdecoding_scores" : [],
                    "hamming_distance" :  [],
                    "lev_distance" :  []
                  }
  data_out.append(sim_results)
  entry_ind = len(data_out) - 1

  # ==== for alignment ===========
  aligner = local_aligner()
  aligner.mode = 'global'
  # ===========================

  fasta_dict = read_fasta_to_dict(PARAMS.oligos_file)
  if PARAMS.reads_ref_json != '':
    with open(PARAMS.reads_ref_json, 'r') as f:
      reads_ref_data = json.load(f)

  shuffle(sim_entries)
  f5 = h5py.File(f5_file,'r')

  batch_id = 0
  for sim_idx, sim_entry in enumerate(tqdm(sim_entries)):
    if isinstance(sim_entry, dict) == False:
      continue
    target_read_id = sim_entry.get("read_id")
    target_fwd_primer = sim_entry.get("fwd_primer")
    target_fwd_primer = target_fwd_primer[primer_offset:]

    rev_compl = sim_entry.get("rev_compl")
    if rev_compl is not None and rev_compl == True:
      continue

    if PARAMS.primer_search == 'lokatt':
      start_pos = sim_entry.get("lokatt_position")
      if start_pos is None:
        start_pos = sim_entry.get('lokatt_estimate_primer_start')
      if isinstance(start_pos, dict):
        start_pos = start_pos[str(primer_offset)]
    elif PARAMS.primer_search == 'guppy':
      guppy_positions = sim_entry.get("guppy_position")
      if guppy_positions is not None:
        start_pos = guppy_positions[4+primer_offset]
    else:
        printf('primer search option unavailable')
        quit()
    assert start_pos is not None, f"Error! Primer search result of {PARAMS.primer_search} not found!"

    # extract reference sequence to determine rev primer acc. to given payload_length
    if PARAMS.reads_ref_json == '':
      ref_id = f5[target_read_id].attrs['ref'].decode("utf-8")
    else:
      if target_read_id[5:] in reads_ref_data:
        print(f"Found read {target_read_id}")
        entry = reads_ref_data[target_read_id[5:]]
        ref_id = entry["reference"]
        is_reverse = entry["reverse_compl"]
      else:
          print(f"Did not find read {target_read_id}")
          continue
      if is_reverse == True:
        continue

    extracted_ref_sequence = fasta_dict[ref_id]
    if primer_offset >= 1:
      extracted_ref_sequence = extracted_ref_sequence[primer_offset:-primer_offset]
    assert len(extracted_ref_sequence) >= (payload_length + 2 * primer_length), 'ref sequence too short'

    if extracted_ref_sequence[:primer_length] != target_fwd_primer:
      continue  

    payload = extracted_ref_sequence[primer_length : payload_length + primer_length]
    target_back_primer = extracted_ref_sequence[payload_length + primer_length : payload_length + 2 * primer_length]

    payload_int = [base_dict[o] for o in payload]
    fwd_primer_int = [base_dict[o] for o in target_fwd_primer]
    back_primer_int = [base_dict[o] for o in target_back_primer]

    assert len(payload) == payload_length
    if len(target_back_primer) != primer_length:
      continue

    # get random codeword of length = payload_length
    if PARAMS.code == 'marker':
      cw = mark_code.get_random_marker_codeword(PARAMS.marker_interval, marker_int, payload_length)
      assert mark_code.validate_markers(cw), f'{cw} is not a marker codeword'
    elif PARAMS.code == 'conv':
      msg, cw = cc_code.get_random_cc_codeword(conv_codeword_length)
      assert cc_code.is_codeword(cw), f'{cw} not conv codeword'
    elif PARAMS.code == 'conv+marker' or PARAMS.code == 'conv+marker-sep':
      msg, cw_no_marker = cc_code.get_random_cc_codeword(conv_codeword_length)
      assert cc_code.is_codeword(cw_no_marker), 'not conv codeword'
      # now insert the marker PARAMS.marker' after each n_marker symbols of cw
      num_marker_insertions = math.floor(conv_codeword_length / PARAMS.marker_interval)
      cw = mark_code.insert_markers(cw_no_marker, num_marker_insertions, payload_length)
      assert mark_code.validate_markers(cw)
    elif PARAMS.code == 'base':
      cw = payload_int

    assert len(cw) == payload_length
    offset_int = [(- cw[i] + payload_int[i]) % 4 for i in range(payload_length)]

    raw_data = f5[target_read_id]['raw_signal']
    # convert from hdf5 format
    raw_data = get_fast5_raw_signal_from_hdf5_data(raw_data)
    norm_signals = prepro_signal(raw_data) # no quantized signal#prepro_signal(node['Raw']

    # if raw signal is too short, don't try decoding, ignore because failed primer removals were also neglected in Chandak et al.
    if len(raw_data) < 5 * (payload_length + 2 * primer_length):
      continue

    ll_prob = estimate_duration(norm_signals)
    l_duration[:15] = ll_prob[:15]
    l_tail = ll_prob[16]/ll_prob[15]
    l_duration[-1] = ll_prob[15]/(1-l_tail)

    # cropping after or before dwell-time distribution estimation
    norm_signals = norm_signals[start_pos: min(start_pos + seg_length, len(norm_signals))]

    # assign inputs for batches
    batch_duration[batch_id,:] = l_duration[:]
    batch_tail[batch_id] = l_tail
    batch_input[batch_id, :len(norm_signals), 0] = norm_signals
    batch_fwd_primers[batch_id, :] = fwd_primer_int
    batch_back_primers[batch_id, :] = back_primer_int
    batch_offsets[batch_id, :] = offset_int
    batch_codewords[batch_id, :] = cw
    read_id_list[batch_id] = target_read_id

    batch_id += 1

    if batch_id == batch_size or sim_idx == len(sim_entries) - 1:
      Px = myNN(batch_input) # observation likelihoods
      try:
        if PARAMS.code == 'marker' or PARAMS.code == 'conv+marker-sep':
          output = dnaseq_beam_decoder_marker(Px+1e-5, tf.Variable(batch_duration), tf.Variable(batch_tail), tf_trans,
                                  tf.Variable(batch_fwd_primers), tf.Variable(batch_back_primers), tf.Variable(batch_offsets),
                                  mark_code.marker_interval, mark_code.marker, number_of_beams=PARAMS.beam)
        elif PARAMS.code == 'conv':
          output = dnaseq_beam_decoder_conv(Px+1e-5, tf.Variable(batch_duration), tf.Variable(batch_tail), tf_trans,
                                  tf.Variable(batch_fwd_primers), tf.Variable(batch_back_primers), tf.Variable(batch_offsets),
                                  [cc_code.c, total_states, cc_code.num_term_symbols], numInputs, allowed_edges, term_cs, term_inp, term_ns, term_offsets,
                                  number_of_beams=PARAMS.beam)
        elif PARAMS.code == 'base':
          output = dnaseq_beam_decoder_base(Px+1e-5, tf.Variable(batch_duration), tf.Variable(batch_tail), tf_trans,
                                  tf.Variable(batch_fwd_primers), tf.Variable(batch_back_primers), tf.Variable(batch_offsets),
                                  number_of_beams=PARAMS.beam)
        elif PARAMS.code == 'conv+marker':
          output = dnaseq_beam_decoder_conv_marker(Px+1e-5, tf.Variable(batch_duration), tf.Variable(batch_tail), tf_trans,
                                  tf.Variable(batch_fwd_primers), tf.Variable(batch_back_primers), tf.Variable(batch_offsets),
                                  [cc_code.c, total_states, cc_code.num_term_symbols], numInputs, allowed_edges, term_cs, term_inp, term_ns, term_offsets,
                                  mark_code.marker_interval, mark_code.marker, number_of_beams=PARAMS.beam)

        scores = output.score
        scores = scores.numpy()
        est_payloads = output.sequence
        est_payloads = est_payloads.numpy()
        num_computations = output.total_score_computations
        num_computations = num_computations.numpy()
      except Exception as e:
        print(f"\n!!! ERROR DURING KERNEL CALL: {str(e)}")

      accepted_batch_ids = []
      for idx in range(batch_size):
        if all(est_payloads[idx,:] == -1):
          continue
        else:
          accepted_batch_ids.append(idx)
      data_out[entry_ind]["num_incomplete_paths"] += sum([1 for idx in range(batch_size) if all(est_payloads[idx,:] == -1) == False])
      
      # =========== processing Lokatt decoding results ================
      if PARAMS.code == 'conv+marker-sep':
        with open(PATH_TEMP_FILE, 'w') as f:
          # create temp file where payloads and offsets (without marker indices) are stores
          for idx in accepted_batch_ids:
            est_payload_str = get_decoded_output(est_payloads[idx, :])
            est_payload = [base_dict[o] for o in est_payload_str]
            est_payload = est_payload[primer_length : -primer_length]
            assert len(est_payload) == payload_length
            cw_est = [ (est_payload[j] - batch_offsets[idx, j]) % 4 for j in range(payload_length)]
            assert mark_code.validate_markers(cw_est), f'{list_to_string(cw_est)} is not a marker codeword'

            # remove markers
            trimmed_payload = mark_code.remove_markers(est_payload)
            trimmed_offset = mark_code.remove_markers(batch_offsets[idx,:])
            f.write(f'{list_to_string(trimmed_offset)}\n')
            f.write(f'{list_to_string(trimmed_payload)}\n')
        # feed temp file to CPP executable for BCJR decoding. Results stored in PATH_DECODED_FILE
        cmd = f"{CPP_EXEC_FILE} -input {PATH_TEMP_FILE} -output {PATH_DECODED_FILE} -cc {PARAMS.conv_json_file} -dec stack -pi 0.01 -pd 0.01 -ps 0.025 -dmax 20 -dmin -20"
        os.system(cmd)
        # Load decoding results from PATH_DECODED_FILE
        with open(PATH_DECODED_FILE, 'r') as file:
          decoded_codewords_temp = [list(map(int, line.strip())) for line in file]
        decoded_codewords = [mark_code.insert_markers(cw, num_marker_insertions, payload_length) for cw in decoded_codewords_temp]
      else:
        decoded_codewords = []
        for idx in accepted_batch_ids:
          est_payload_str =  get_decoded_output(est_payloads[idx, :])
          est_payload = [base_dict[o] for o in est_payload_str]
          assert len(est_payload) >= primer_length + payload_length, 'payload length less than target'
          assert est_payload[:primer_length] == batch_fwd_primers[idx,:].tolist(), f'first {primer_length} bases do not match primer!!'
          assert est_payload[-primer_length:] == batch_back_primers[idx,:].tolist(), f'last {primer_length} bases do not match primer!!'

          # remove primers
          est_payload = est_payload[primer_length : primer_length + payload_length]
          est_codeword = [ (est_payload[j] - batch_offsets[idx, j]) % 4 for j in range(payload_length)]
          decoded_codewords.append(est_codeword)

          # ---------------- assert decoded results are codewords -------------
          if PARAMS.code == 'conv':
            assert cc_code.is_codeword(est_codeword)
          elif PARAMS.code == 'conv+marker':
            cc_cw_est = mark_code.remove_markers(est_codeword)
            assert mark_code.validate_markers(est_codeword), f'{list_to_string(est_codeword)} is not a marker codeword'
            assert cc_code.is_codeword(cc_cw_est), f'{list_to_string(cc_cw_est)} is not a conv codeword'
      # ==============================================================

      # ============ update frame error results ======================
      for x, idx in enumerate(accepted_batch_ids):
        if scores[idx] > cw_thresh:
          data_out[entry_ind]["numIterations"] += 1

          if decoded_codewords[x] != batch_codewords[idx, :].tolist():
            data_out[entry_ind]["frameErrors"] += 1
            data_out[entry_ind]["symbolErrors"] += sum([1 for j in range(payload_length) if decoded_codewords[x][j] != batch_codewords[idx, j]])
            r"""
            # ========== check alignment ===================
            compare = [str(1) if batch_codewords[idx, j] != decoded_codewords[x][j] else str(0) for j in range(payload_length)]
            payload_ref = ''.join([int_dict[(batch_codewords[idx, j] + batch_offsets[idx, j]) % 4] for j in range(payload_length)])
            fprimer_str = ''.join([int_dict[o] for o in list(batch_fwd_primers[idx,:])])
            bprimer_str = ''.join([int_dict[o] for o in list(batch_back_primers[idx,:])])
            complete_payload_ref = fprimer_str + payload_ref +  bprimer_str
            est_payload_str =  get_decoded_output(est_payloads[idx, :])
            #al0 = align_top(payload_ref, est_payload_str[primer_length:-primer_length], aligner=aligner)
            al0 = align_top(complete_payload_ref, est_payload_str, aligner=aligner)
            score0, aligned_seq00, pattern0, aligned_seq01, _alignment0 = al0

            if PARAMS.code == 'conv+marker':
              c11 = mark_code.remove_markers(batch_codewords[idx, :].tolist())
              c12 = mark_code.remove_markers(decoded_codewords[x])
              cws = ''.join([int_dict[o] for o in batch_codewords[idx, :].tolist()])
              dec_cws = ''.join([int_dict[o] for o in decoded_codewords[x]])

              al1 = align_top(cws, dec_cws, aligner=aligner)
              score1, aligned_seq10, pattern1, aligned_seq11, _alignment1 = al1
              #print(f"{aligned_seq10}\n{pattern1}\n{aligned_seq11}\n==============================================\n\n\n")
              cws = ''.join([int_dict[o] for o in c11])
              dec_cws = ''.join([int_dict[o] for o in c12])
              al1 = align_top(cws, dec_cws, aligner=aligner)
              score1, aligned_seq10, pattern1, aligned_seq11, _alignment1 = al1
              assert mark_code.validate_markers(decoded_codewords[x]), 'line 569 not marker codeword'
              assert cc_code.is_codeword(c11), 'line 578 not conv codeword'
              assert cc_code.is_codeword(c12), 'line 579 not conv codeword'
            elif PARAMS.code == 'base' or PARAMS.code == 'marker' or PARAMS.code == 'conv':
              pass
          # ==============================================
          """
          data_out[entry_ind]["FER"] = data_out[entry_ind]["frameErrors"] / data_out[entry_ind]["numIterations"]
          data_out[entry_ind]["SER"] = data_out[entry_ind]["symbolErrors"] / (data_out[entry_ind]["numIterations"] * payload_length)

          # save scores.
          if decoded_codewords[x] == list(batch_codewords[idx, :]):
            data_out[entry_ind]["correct_decoding_scores"].append(float(scores[idx]))
          else:
            data_out[entry_ind]["misdecoding_scores"].append(float(scores[idx]))
            if PARAMS.code == 'base':
              ham_dist = sum([1 for j in range(payload_length) if decoded_codewords[x][j] != batch_codewords[idx, j]])
            elif PARAMS.code == 'marker':
              c1 = mark_code.remove_markers(batch_codewords[idx, :].tolist())
              c2 = mark_code.remove_markers(decoded_codewords[x])
              ham_dist = sum([1 for j in range(len(c1)) if c1[j] != c2[j]])
            elif PARAMS.code == 'conv':
              m1 = cc_code.get_info_vec(batch_codewords[idx, :].tolist())
              m2 = cc_code.get_info_vec(decoded_codewords[x])
              ham_dist = sum([1 for j in range(len(m1)) if m1[j] != m2[j]])
            elif PARAMS.code == 'conv+marker':
              c1 = mark_code.remove_markers(batch_codewords[idx, :].tolist())
              c2 = mark_code.remove_markers(decoded_codewords[x])
              m1 = cc_code.get_info_vec(c1)
              m2 = cc_code.get_info_vec(c2)
              ham_dist = sum([1 for j in range(len(m1)) if m1[j] != m2[j]])
            lev_dist = levenshteinIterative(decoded_codewords[x], batch_codewords[idx, :].tolist())
            data_out[entry_ind]["hamming_distance"].append(ham_dist)
            data_out[entry_ind]["lev_distance"].append(lev_dist)

          # Update average computations
          current_avg = data_out[entry_ind]["avg_computations"]
          current_count = data_out[entry_ind]["numIterations"] - 1
          new_computation = float(num_computations[idx])
          data_out[entry_ind]["avg_computations"] = (current_avg * current_count + new_computation) / data_out[entry_ind]["numIterations"]
        # write results to file
        with open(json_file_out, 'w') as f:
          json.dump(data_out, f, indent=4)

      batch_id = 0
      batch_input[:] = -100
      read_id_list = [''] * batch_size

  total_iter = data_out[entry_ind]["numIterations"]
  FER = data_out[entry_ind]["FER"]
  print(f"\ncode {code_params}, rate:{rate}, primer search: {PARAMS.primer_search}, num_beams: {PARAMS.beam}")
  print(f"Finished. numIterations: {total_iter}, FER: {FER}\n")
