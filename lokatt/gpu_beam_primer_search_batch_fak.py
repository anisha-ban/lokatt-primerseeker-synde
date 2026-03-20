from __future__ import absolute_import
import os
import math
import json
import numpy as np
import tensorflow as tf
import argparse
from argparse import ArgumentDefaultsHelpFormatter, ArgumentParser
import sys
import h5py
import time
import threading
from tqdm import tqdm
from tensorflow.python.platform import resource_loader

from .my_utils import get_fast5_raw_signal_from_hdf5_data
from .utils_dna import prepro_signal,base2num,seg_assembler, estimate_duration, reverse_complement
from .tensorflow_op.dnaseq_beam_im import dnaseq_beam_primer_search, dnaseq_beam_primer_search_brute
from .model_2RES2BI512_resoriginal import Model_RESBi

from ont_fast5_api.fast5_interface import get_fast5_file

# ---------------------------------------------------
import subprocess
import pickle


# ---------------------------------------------------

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

  # where to write results
  parser.add_argument('-output',default='output/primer_analysis/',type=str,help='where to save results')
  parser.add_argument('-name', type=str,help='filename where results must be saved')

  # model inputs
  parser.add_argument('-tf_weights','--tf_weights_path',default='lokatt/model/default/my_checkpoint',type=str,help='TF weights path default using lokatt/model/default/my_checkpoint')
  parser.add_argument('-kmer','--K',type = int,default = 5, help=argparse.SUPPRESS)
  parser.add_argument('-hdf5','--hdf5_file',default='',type=str,help='hdf5 file')
  parser.add_argument('-json','--json_file',default='',type=str,
                      help='JSON file from which simulation entries must be read, corr. to the given fast5 file (each entry in this JSON file contains the read_ids and the primers to find in the respective raw signals)')

  # sim parameters
  parser.add_argument('-primer_offset',default=2,type=int,help='from which index of the primer to start')
  parser.add_argument('-batch',type=int,default=100,help='batch size, default 100')
  parser.add_argument('-primer_length',type = int,default = 25, help='length of primers, default=25')
  parser.add_argument('-seg_length',type = int,default = 4096, help='length of signals used for one viterbi,default 4096')
  parser.add_argument('-sig_overlap',type = int,default = 600, help='')
  parser.add_argument('-ll',type=str2bool,default=True,help=argparse.SUPPRESS)
  parser.add_argument('-norm_sig',type=str2bool,default=True,help=argparse.SUPPRESS)
  parser.add_argument('-beam',type=int,default=512,help='number of beams, default 512')

  return parser

def parse_arguments(sys_input):
  parser = argparser()
  return parser.parse_args(sys_input)

def get_params(args):
  PARAMS = parse_arguments(args)
  if not PARAMS.output[-1]=='/':
    PARAMS.output += '/'
  return PARAMS

###########################################################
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
  sig_means = means_windowing(signals, window_size)#median
  differences = diffs(sig_means)
  duration = len(signals)/np.sum(differences > diff_thre)
  if duration > 20:
    duration = 20
  mu = 0.0927*duration+1.1454
  return mu
#

##################################################################

def read_id_exists(json_data, target_id):
# returns that entry in JSON data corresponding to a specific read id
  for ii, entry in enumerate(json_data):
    if isinstance(entry, dict) == False:
        continue
    entry_id = entry.get("read_id")
    if entry_id is not None and entry_id == target_id:
      return ii

  return None



def main(args):

  global base_dict
  global PARAMS

  PARAMS = args
  base_dict = {'A': 0, 'C': 1, 'G': 2, 'T': 3, 'a': 0, 'c': 1, 'g': 2, 't': 3}
  int_dict = {0: 'A', 1: 'C', 2:'G', 3: 'T'}

  hdf5_file = PARAMS.hdf5_file
  json_file_in = PARAMS.json_file

  max_signal_len = PARAMS.seg_length
  primer_len = PARAMS.primer_length - PARAMS.primer_offset
  #if a raw signal to be analysed exceeds this length, take its central window of this length

  transition_probability = np.load(resource_loader.get_path_to_datafile('transition_5mer_ecoli.npy')).astype(np.float32)
  batch_size = PARAMS.batch
  sig_overlap = PARAMS.sig_overlap

  duration = np.zeros([batch_size, 16], dtype=np.float32)
  tail_factor = np.zeros([batch_size], dtype=np.float32)
  base_per_read = 0

  l_duration = np.zeros((16),dtype=np.float32)
  l_tail = 0.8

  # ============================ PRINT =======================================
  # batch_size: #reads to be processed in parallel
  # seg_length: #length of each segment to be processed

  #print(f"PARAMS: seg_length = {seg_length}, batch_size = {batch_size}")
  # =============================================================================

  # data structures to pass to CUDA kernel
  batch_duration = np.zeros((batch_size,16)).astype(np.float32)
  batch_tail = np.zeros(batch_size).astype(np.float32)
  batch_input = np.zeros((batch_size, max_signal_len, 1)).astype(np.float32) - 100
  batch_primers = np.zeros((batch_size, primer_len)).astype(np.int32)
  batch_start_pos = np.zeros(batch_size).astype(np.int32)
  batch_best_scores = np.zeros(batch_size).astype(np.float32) - 9999
  batch_best_primer_pos = np.zeros(batch_size).astype(np.int32)
  batch_read_ids = []
  batch_primer_strings = []

  # where to store results
  #json_file_out = os.path.basename(PARAMS.fast5_file).replace('.fast5', '.json').replace('.f5', '.json')
  json_file_out = os.path.join(PARAMS.output, PARAMS.name)

  # load data from json_file_in
  with open(json_file_in, 'r') as f:
    sim_entries = json.load(f)

  # load data from json_file_out, if any
  data_out = []
  if os.path.exists(json_file_out):
    with open(json_file_out, 'r') as f:
      data_out = json.load(f)

  if 'unet' in PARAMS.tf_weights_path:
    myNN = Model_UNET(kmer=PARAMS.K)
  else:
    myNN = Model_RESBi(kmer=PARAMS.K)

  test = myNN(np.random.rand(1,2048,1).astype(np.float32)) #question: is this length of signal?? 4096
  myNN.load_weights(PARAMS.tf_weights_path)

  print('loaded tf weights at '+PARAMS.tf_weights_path)
  count = 0
  tf_trans = tf.constant(transition_probability)
  f5 = h5py.File(hdf5_file,'r')
  batch_id = 0
  for i_entry, entry in enumerate(tqdm(sim_entries)):
    
    if isinstance(entry, dict) == False:
        continue
    
    target_read_id = entry.get("read_id")
    target_fwd_primer = entry.get("fwd_primer")
    if target_read_id is None or target_fwd_primer is None:
        continue

    # get raw signal of corresponding read, derive estimated dwell-time distribution etc..
    raw_data = f5[target_read_id]['raw_signal']
    raw_data = get_fast5_raw_signal_from_hdf5_data(raw_data)
    norm_signals = prepro_signal(raw_data)

    # distribution of dwell times estimated from the raw signal
    ll_prob = estimate_duration(norm_signals)
    l_duration[:15] = ll_prob[:15]
    l_tail = ll_prob[16]/ll_prob[15]
    l_duration[-1] = ll_prob[15]/(1-l_tail)

    start = 0
    norm_signals_cropped = norm_signals[start : min(start + max_signal_len, len(norm_signals))]

    # expand data structures if needed
    if batch_id == len(batch_tail):
      batch_duration = np.vstack([batch_duration, np.zeros((1, 16)).astype(np.float32)])
      batch_tail = np.concatenate([batch_tail, np.array([0.0]).astype(np.float32)])
      batch_input = np.vstack([batch_input, np.zeros((1, max_signal_len, 1)).astype(np.float32) - 100])
      batch_primers = np.vstack([batch_primers, np.zeros((1, primer_len)).astype(np.int32)])
      batch_start_pos = np.concatenate([batch_start_pos, np.array([0]).astype(np.int32)])
      batch_best_scores = np.concatenate([batch_best_scores, np.array([-9999]).astype(np.float32)])
      batch_best_primer_pos = np.concatenate([batch_best_primer_pos, np.array([0]).astype(np.int32)])

    # assign inputs for batches
    batch_duration[batch_id, :] = l_duration[:]
    batch_tail[batch_id] = l_tail
    batch_input[batch_id, :len(norm_signals_cropped), 0] = norm_signals_cropped

    batch_primers[batch_id,:] = [base_dict[base] for base in target_fwd_primer[PARAMS.primer_offset:]]
    batch_start_pos[batch_id] = start
    batch_read_ids.append(target_read_id)
    batch_primer_strings.append(target_fwd_primer)
    batch_id += 1

    if batch_id >= batch_size or i_entry == len(sim_entries) - 1:
      actual_batch_size = min(batch_id, batch_size)
      batch_duration_cropped = batch_duration[:actual_batch_size]
      batch_tail_cropped = batch_tail[:actual_batch_size]
      batch_input_cropped = batch_input[:actual_batch_size]
      batch_primers_cropped = batch_primers[:actual_batch_size]
      batch_start_pos_cropped = batch_start_pos[:actual_batch_size]
      batch_best_scores_cropped = batch_best_scores[:actual_batch_size]
      batch_best_primer_pos_cropped = batch_best_primer_pos[:actual_batch_size]
      batch_read_ids_cropped = batch_read_ids[:actual_batch_size]
      batch_primer_strings_cropped = batch_primer_strings[:actual_batch_size]

      Px = myNN(batch_input_cropped)
      nowt = time.time()

      # output for each batch entry is currently a vector of max_signal_len scores.
      # we can also adapt it to output top 10 (index, score) pairs

      output = dnaseq_beam_primer_search(Px+1e-5, tf.Variable(batch_duration_cropped), tf.Variable(batch_tail_cropped), tf_trans, tf.Variable(batch_primers_cropped), number_of_beams=PARAMS.beam)
      output = output.numpy()
      endt = time.time()

      for i in range(output.shape[0]):
        scores = output[i]
        #max_score = max(scores)
        #max_score_pos = np.argmax(scores) + batch_start_pos_cropped[i]
        batch_best_scores_cropped[i] = max(scores)
        batch_best_primer_pos_cropped[i] = np.argmax(scores) + batch_start_pos_cropped[i]

      # collect results & save to file
      unique_read_ids = list(set(batch_read_ids_cropped))
      for read_id_i in unique_read_ids:
        scores_i = [sc if batch_read_ids_cropped[ii] == read_id_i else -9999 for ii, sc in enumerate(batch_best_scores_cropped)]
        #print(scores_i)
        best_score = max(scores_i)
        best_score_pos = batch_best_primer_pos_cropped[np.argmax(scores_i)]

        found_entry_ind = read_id_exists(data_out, read_id_i)
        found_ind_data_in = read_id_exists(sim_entries, read_id_i)
        if found_entry_ind is None:
          corr_entry = sim_entries[found_ind_data_in]
          corr_entry['lokatt_position'] = {str(PARAMS.primer_offset) : int(best_score_pos)} 
          corr_entry['lokatt_score'] = {str(PARAMS.primer_offset) : float(best_score)} 
          #guppy_position = corr_entry.get("guppy_position")
          #guppy_aligned_primer_ref = corr_entry.get("guppy_aligned_primer_ref")
          #guppy_aligned_primer_pattern = corr_entry.get("guppy_aligned_primer_pattern")
          #guppy_aligned_primer_match = corr_entry.get("guppy_aligned_primer_match")
          #guppy_score = corr_entry.get("guppy_score")
          #data_out.append({
          #                  "read_id": read_id_i,
          #                 "fwd_primer": batch_primer_strings_cropped[np.argmax(scores_i)],
          #                  "lokatt_score": float(best_score),
          #                  "lokatt_position": int(best_score_pos),
          #                  "guppy_score": int(guppy_score),
          #                  "guppy_position": guppy_position,
          #                  "guppy_aligned_primer_ref": guppy_aligned_primer_ref,
          #                  "guppy_aligned_primer_pattern": guppy_aligned_primer_pattern,
          #                  "guppy_aligned_primer_match": guppy_aligned_primer_match
          #                })
          data_out.append(corr_entry)
        else:
          prev_lokatt_score = data_out[found_entry_ind].get("lokatt_score")
          if prev_lokatt_score is None or prev_lokatt_score[str(PARAMS.primer_offset)] < best_score:
            data_out[found_entry_ind]["lokatt_score"] = {str(PARAMS.primer_offset) : float(best_score)} 
            data_out[found_entry_ind]["lokatt_position"] = {str(PARAMS.primer_offset) : int(best_score_pos)} 

        with open(json_file_out, 'w') as f:
          json.dump(data_out, f, indent=4)

      #trim data structures if needed
      if batch_id > batch_size:
        batch_duration = batch_duration[batch_size:]
        batch_tail = batch_tail[batch_size:]
        batch_input = batch_input[batch_size:]
        batch_primers = batch_primers[batch_size:]
        batch_start_pos = batch_start_pos[batch_size:]
        batch_best_scores = batch_best_scores[batch_size:]
        batch_best_primer_pos = batch_best_primer_pos[batch_size:]

        batch_read_ids = batch_read_ids[batch_size:]
        batch_primer_strings = batch_primer_strings[batch_size:]

        batch_id -= batch_size
        # pad variables if necessary
        if len(batch_tail) < batch_size:
          l = len(batch_tail)
          batch_duration = np.resize(batch_duration, (batch_size, 16))
          batch_tail = np.resize(batch_tail, batch_size)
          batch_input = np.vstack([batch_input, np.zeros((batch_size - l, max_signal_len, 1)).astype(np.float32) - 100])
          batch_primers = np.resize(batch_primers, (batch_size, primer_len))
          batch_start_pos = np.resize(batch_start_pos, batch_size)
          batch_best_scores = np.concatenate([batch_best_scores, np.full(batch_size - l, -9999, dtype=np.float32)])
          batch_best_primer_pos = np.resize(batch_best_primer_pos, batch_size)
        else:
          batch_id = 0
          batch_input[:] = -100
          batch_best_scores[:] = -9999
          batch_start_pos[:] = 0
          batch_best_primer_pos[:] = 0
          batch_read_ids = []
          batch_primer_strings = []
