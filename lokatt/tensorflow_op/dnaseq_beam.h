#pragma once

#include "cuda.h"
#include <stdint.h>

void dnaseq_lfbs_gpu(cudaStream_t& stream, float* nn_prior, int32_t* output, float* duration_probability, float* tail_factor, float* transition_probability,
                     int32_t* current_id, int32_t* parent_id, int32_t* parent_x_id, float* beamlist_duration, float* beamlist_x_duration, float* beamlist_score, float* beamlist_x_score,
                     int32_t* traceback,
                     int block_length, int kmer_length, int beamtail_length, int batch_size, int duration_length);

void dnaseq_beam_gpu(cudaStream_t& stream, float* nn_prior, int32_t* output,
                     float* duration_probability, float* tail_factor, float* transition_probability,
                     int32_t* current_id, int32_t* current_x_id, int32_t* parent_id, int32_t* parent_x_id,
                     int32_t* __restrict__ beamlist_kmer, int32_t* __restrict__ beamlist_x_kmer,
                     float* beamlist_duration, float* beamlist_x_duration, float* beamlist_score, float* beamlist_x_score,
                     int32_t* merge_id, int32_t* list_pos,
                     int32_t* traceback, int32_t* traceback_x,
                     int block_length, int kmer_length, int beamlist_length, int batch_size, int duration_length);

// brute force primer search
void dnaseq_beam_primer_search_brute_gpu(cudaStream_t& stream, float* nn_prior, float* scores,
                                       float* duration_probability, float* tail_factor, float* transition_probability,
                                       int32_t* primer, int primer_length, // target primer being sought & its length
                                       int32_t* current_id, int32_t* current_x_id, int32_t* parent_id, int32_t* parent_x_id,
                                       int32_t* kmer_seq_len, int32_t* kmer_seq_len_x, // tracking length of the beam path (# k-mers / seq.-aligned outer states)
                                       int32_t* start_pos, int32_t* start_pos_x,
                                       bool* is_root, bool* is_root_x,
                                       int32_t* __restrict__ beamlist_kmer, int32_t* __restrict__ beamlist_x_kmer,
                                       float* beamlist_duration, float* beamlist_x_duration,
                                       float* beamlist_score, float* beamlist_x_score,
                                       float* beamlist_score_norm, float* beamlist_x_score_norm,
                                       int32_t* merge_id, int32_t* list_pos,
                                       int block_length, int kmer_length, int beamlist_length, int batch_size, int duration_length);

// low-complexity primer search algorithm
void dnaseq_beam_primer_search_gpu(cudaStream_t& stream, float* nn_prior, float* scores,
                                       float* duration_probability, float* tail_factor, float* transition_probability,
                                       int32_t* primer, int primer_length,
                                       int32_t* current_id, int32_t* current_x_id, int32_t* parent_id, int32_t* parent_x_id,
                                       int32_t* kmer_seq_len, int32_t* kmer_seq_len_x, // tracking length of the beam path (# k-mers / seq.-aligned outer states)
                                       int32_t* start_pos, int32_t* start_pos_x,
                                       int32_t* __restrict__ beamlist_kmer, int32_t* __restrict__ beamlist_x_kmer,
                                       float* beamlist_duration, float* beamlist_x_duration,
                                       float* beamlist_score, float* beamlist_x_score,
                                       float* beamlist_score_norm, float* beamlist_x_score_norm,
                                       int32_t* merge_id, int32_t* list_pos,
                                       int block_length, int kmer_length, int beamlist_length, int batch_size, int duration_length);

void dnaseq_beam_decoder_conv_gpu(cudaStream_t& stream, float* nn_prior, int32_t* output, float* codeword_score, uint64_t* output_num_scores,
                             float* duration_probability, float* tail_factor, float* transition_probability,
                             int32_t* fwd_primer, int32_t* bck_primer, int primer_length, int32_t* offset, int cw_length,
                             int32_t* current_id, int32_t* current_x_id, int32_t* parent_id, int32_t* parent_x_id,
                             int32_t* kmer_seq_len, int32_t* kmer_seq_len_x, // track length of beam paths (k-mer / outer state sequences) of parents & children
                             uint32_t* syndrome_state, uint32_t* syndrome_state_x, // track syndrome states of parents & children
                             int32_t* params, int32_t* num_inputs,
                             uint32_t* allowedEdges, uint32_t* term_cs, uint8_t* term_inp, uint32_t* term_ns, int32_t* term_offsets,
                             int32_t* __restrict__ beamlist_kmer, int32_t* __restrict__ beamlist_x_kmer,
                             float* beamlist_duration, float* beamlist_x_duration, float* beamlist_score, float* beamlist_x_score,
                             int32_t* merge_id, int32_t* list_pos, int32_t* traceback, int32_t* traceback_x,
                             int block_length, int kmer_length, int beamlist_length, int batch_size, int duration_length);


void dnaseq_beam_decoder_marker_gpu(cudaStream_t& stream, float* nn_prior, int32_t* output, float* codeword_score, uint64_t* output_num_scores,
                                  float* duration_probability, float* tail_factor, float* transition_probability,
                                  int32_t* fwd_primer, int32_t* bck_primer, int primer_length, int32_t* offset, int cw_length,
                                  int* n_block,  int marker_length, int32_t* marker,
                                  int32_t* current_id, int32_t* current_x_id, int32_t* parent_id, int32_t* parent_x_id,
                                  int32_t* kmer_seq_len, int32_t* kmer_seq_len_x,
                                  int32_t* __restrict__ beamlist_kmer, int32_t* __restrict__ beamlist_x_kmer,
                                  float* beamlist_duration, float* beamlist_x_duration, float* beamlist_score, float* beamlist_x_score,
                                  int32_t* merge_id, int32_t* list_pos, int32_t* traceback, int32_t* traceback_x,
                                  int block_length, int kmer_length, int beamlist_length, int batch_size, int duration_length);

void dnaseq_beam_decoder_conv_marker_gpu(cudaStream_t& stream, float* nn_prior, int32_t* output, float* codeword_score,uint64_t* output_num_scores,
                                  float* duration_probability, float* tail_factor, float* transition_probability,
                                  int32_t* fwd_primer, int32_t* bck_primer, int primer_length, int32_t* offset, int cw_length,
                                  int* n_block,  int marker_length, int32_t* marker,
                                  int32_t* current_id, int32_t* current_x_id, int32_t* parent_id, int32_t* parent_x_id,
                                  int32_t* kmer_seq_len, int32_t* kmer_seq_len_x,
                                  uint32_t* syndrome_state, uint32_t* syndrome_state_x,
                                  int32_t* params, int32_t* num_inputs,
                                  uint32_t* allowedEdges, uint32_t* term_cs, uint8_t* term_inp, uint32_t* term_ns, int32_t* term_offsets,
                                  int32_t* __restrict__ beamlist_kmer, int32_t* __restrict__ beamlist_x_kmer,
                                  float* beamlist_duration, float* beamlist_x_duration, float* beamlist_score, float* beamlist_x_score,
                                  int64_t* merge_id, int32_t* list_pos, int32_t* traceback, int32_t* traceback_x,
                                  int block_length, int kmer_length, int beamlist_length, int batch_size, int duration_length);

void dnaseq_beam_decoder_base_gpu(cudaStream_t& stream, float* nn_prior, int32_t* output, float* codeword_score,uint64_t* output_num_scores,
                                  float* duration_probability, float* tail_factor, float* transition_probability,
                                  int32_t* fwd_primer, int32_t* bck_primer, int primer_length, int32_t* offset, int cw_length,
                                  int32_t* current_id, int32_t* current_x_id, int32_t* parent_id, int32_t* parent_x_id,
                                  int32_t* kmer_seq_len, int32_t* kmer_seq_len_x,
                                  int32_t* __restrict__ beamlist_kmer, int32_t* __restrict__ beamlist_x_kmer,
                                  float* beamlist_duration, float* beamlist_x_duration, float* beamlist_score, float* beamlist_x_score,
                                  int32_t* merge_id, int32_t* list_pos, int32_t* traceback, int32_t* traceback_x,
                                  int block_length, int kmer_length, int beamlist_length, int batch_size, int duration_length);


void dnaseq_viterbi_gpu(cudaStream_t& stream, float* nn_prior, int32_t* output, float* duration_probability, float* tail_factor, float* transition_probability,
                        float* alpha_buffer, int32_t* traceback,
                        int block_length, int kmer_length, int batch_size, int duration_length);
