#include "cuda_runtime.h"
#include "device_launch_parameters.h"

#include <iostream>
#include <stdio.h>
#include <time.h>
#include <cassert>
#include "dnaseq_beam.h"

// CUDA constants
constexpr int max_threads_per_block = 1024;

// Logt sum exp function (Jacobian log) to generate stable probabilities
__device__
float lse(float a, float b) {
    return fmaxf(a, b) + logf(1.0f + expf(-fabsf(a - b)));
}

constexpr float flt_large = 1.0e38f;

__device__
void warpReduce(volatile float* sdata, int tid) {
    sdata[tid] = lse(sdata[tid], sdata[tid + 16]);
    sdata[tid] = lse(sdata[tid], sdata[tid + 8]);
    sdata[tid] = lse(sdata[tid], sdata[tid + 4]);
    sdata[tid] = lse(sdata[tid], sdata[tid + 2]);
    sdata[tid] = lse(sdata[tid], sdata[tid + 1]);
}

__device__
void blockReduce(volatile float* sdata, int tid) {
    if (tid < 32) { // Only run this part with threads in first warp (limiting maximum number of threads to 1024)
        for (int range = 16; range > 0; range >>= 1) {
            int dst = tid * 32;
            int src = (tid + range) * 32;
            if ((src < blockDim.x) && (dst < blockDim.x)) {
                sdata[dst] = lse(sdata[dst], sdata[src]);
            }
        }
    }
}

__device__
void listReduce(volatile float* sdata, int tid) {
    __syncthreads(); // Why is this needed?
    warpReduce(sdata, tid);
    __syncthreads();
    blockReduce(sdata, tid);
    __syncthreads();
}


// Swap 2 values in memory
template <typename T> __device__ void inline swap(T& a, T& b)
{
    T c(a); a = b; b = c;
}
// Bitonic sorting algorithm from Wikipedia
template <typename T> __device__ void inline sort(T* val, int32_t* pos, int length) {
    __syncthreads(); // Assign positions
    for (int i = threadIdx.x; i < length; i += blockDim.x) {
        pos[i] = (int32_t) i;
    }
    __syncthreads();
    for (int k = 2; k <= length; k <<= 1) { // k is doubled every iteration
        for (int j = k >> 1; j > 0; j >>= 1) { // j is halved at every iteration, with truncation of fractional parts
            for (int i = threadIdx.x; i < length; i += blockDim.x) {
                int l = i ^ j; // Bitwise xor
                if (l > i) {
                    if ((((i & k) == 0) & (val[i] < val[l])) | (((i & k) != 0) & (val[i] > val[l]))) {
                        swap(val[i], val[l]);
                        swap(pos[i], pos[l]);
                    }
                }
            }
            __syncthreads();
        }
    }
}


// Local focus beam search CUDA kernel
__global__
void dnaseq_lfbs_kernel(const float* __restrict__ nn_prior, int32_t* __restrict__ output, float* __restrict__ duration_probability, const float* __restrict__ tail_factor, const float* __restrict__ transition_probability,
                        int32_t* __restrict__ current_id, int32_t* __restrict__ parent_id, int32_t* __restrict__ parent_x_id,
                        float* __restrict__ beamlist_duration, float* __restrict__ beamlist_x_duration, float* __restrict__ beamlist_score, float* __restrict__ beamlist_x_score,
                        int32_t* __restrict__ traceback,
                        int block_length, int kmer_length, int beamtail_length, int batch_size, int duration_length) {

    static __shared__ float sdata[max_threads_per_block + 16];
    sdata[threadIdx.x + 16] = -flt_large; // Clear list for bondary free reduction

    // Constants
    int batch_item = blockIdx.x;
    int total_kmers = 1 << (2 * kmer_length);
    int total_beamtails = 1 << (2 * beamtail_length);
    float tail = tail_factor[batch_item];

    // Position bufferes appropriately for current batch item
    nn_prior += total_kmers * block_length * batch_item;
    output += block_length * batch_item;
    duration_probability += duration_length * batch_item;

    current_id += total_beamtails * batch_item;
    parent_id += total_beamtails * batch_item;
    parent_x_id += 4 * total_beamtails * batch_item;
    beamlist_duration += total_beamtails * duration_length * batch_item;
    beamlist_x_duration += 4 * total_beamtails * duration_length * batch_item;
    beamlist_score += total_beamtails * batch_item;
    beamlist_x_score += 4 * total_beamtails * batch_item;

    traceback += total_beamtails * block_length * batch_item;

    // Temporary storage
    float log_prob;

    // Compute forward step
    for (int n = 0; n < block_length; n++) {
        if (n == 0) { // Initialize beams
            for (int t = threadIdx.x; t < total_beamtails; t += blockDim.x) {
                parent_id[t] = -1; // No parent in first
                current_id[t] = t;
                for (int d = 0; d < duration_length; d++) {
                    beamlist_duration[t + d * total_beamtails] = 0.0f; // Log prob
                }
                beamlist_score[t] = logf((float) duration_length);
            }
        }
        else {
            for (int t = threadIdx.x; t < total_beamtails; t += blockDim.x) {
                // Set up default traceback
                traceback[t + n * total_beamtails] = t; // Traceback to parent node
                float dur_sum;

                // Expand all children
                for (int b = 0; b < 4; b++) {
                    int tt = t + b * total_beamtails;
                    int tk = t >> (2 * (beamtail_length - kmer_length));
                    dur_sum = -flt_large;
                    for (int d = 0; d < duration_length; d++) { // *** there is probably an error in the the way that the transition probabilities are handled here *** (assumes kmer...)
                        log_prob = logf(transition_probability[tk]) + beamlist_duration[t + 0 * total_beamtails] + logf(duration_probability[d]);
                        beamlist_x_duration[tt + d * 4 * total_beamtails] = log_prob;
                        dur_sum = lse(dur_sum, log_prob);
                    }
                    parent_x_id[tt] = current_id[t];
                    beamlist_x_score[tt] = dur_sum;
                }
                // Propagate parent
                dur_sum = -flt_large;
                for (int d = 0; d < duration_length - 2; d++) {
                    log_prob = beamlist_duration[t + (d + 1) * total_beamtails];
                    beamlist_duration[t + d * total_beamtails] = log_prob;
                    dur_sum = lse(dur_sum, log_prob);
                }
                log_prob = logf(1 - tail) + beamlist_duration[t + (duration_length - 1) * total_beamtails];
                beamlist_duration[t + (duration_length - 2) * total_beamtails] = log_prob;
                dur_sum = lse(dur_sum, log_prob);
                log_prob = logf(tail) + beamlist_duration[t + (duration_length - 1) * total_beamtails];
                beamlist_duration[t + (duration_length - 1) * total_beamtails] = log_prob;
                dur_sum = lse(dur_sum, log_prob);
                beamlist_score[t] = dur_sum;
            }

            // Synchronize after all expanded beams
            __syncthreads();

            for (int t = threadIdx.x; t < total_beamtails; t += blockDim.x) {
                // Check for possible mergers
                for (int b = 0; b < 4; b++) {
                    int tt = t * 4 + b;
                    if (parent_x_id[tt] == parent_id[t]) { // If two beams share the same parent they are the same and can be merged (keep ids)
                        if (beamlist_x_score[tt] > beamlist_score[t]) {
                            traceback[t + n * total_beamtails] = (tt & (total_beamtails - 1)) - total_beamtails; // Negative index for new base
                        }
                        for (int d = 0; d < duration_length; d++) {
                            beamlist_duration[t + d * total_beamtails] = lse(beamlist_duration[t + d * total_beamtails], beamlist_x_duration[tt + d * 4 * total_beamtails]);
                        }
                        beamlist_score[t] = lse(beamlist_score[t], beamlist_x_score[tt]);
                        //if (current_id[tt] < current_id[t]) { // Keep the lowest id at merge
                        //    current_id[t] = current_id[tt];
                        //}
                    }
                }
                for (int b = 0; b < 4; b++) {
                    int tt = t * 4 + b; // Check all candidates for exchange
                    if (beamlist_x_score[tt] > beamlist_score[t]) { // Replace beam with better beam
                        parent_id[t] = parent_x_id[tt]; // Inherit parent at replace
                        //current_id[t] = current_id[tt]; // Inherit id at replace
                        current_id[t] = n * total_beamtails + t; // Create a new unique id for beam when needed
                        for (int d = 0; d < duration_length; d++) {
                            beamlist_duration[t + d * total_beamtails] =
                                    beamlist_x_duration[tt + d * 4 * total_beamtails];
                        }
                        beamlist_score[t] = beamlist_x_score[tt];
                        traceback[t + n * total_beamtails] = (tt & (total_beamtails - 1)) - total_beamtails; // Negative index for new base
                    }
                }
            }
        }

        // Synchronize after all mergers and pruning
        __syncthreads();

        // Update with observation score
        float thread_sum = -flt_large;
        for (int t = threadIdx.x; t < total_beamtails; t += blockDim.x) {
            int k = t >> (2 * (beamtail_length - kmer_length));
            float obs = logf(nn_prior[k + n * total_kmers]);
            float dur_sum = -flt_large;
            for (int d = 0; d < duration_length; d++) {
                log_prob = beamlist_duration[t + d * total_beamtails] + obs;
                beamlist_duration[t + d * total_beamtails] = log_prob;
                dur_sum = lse(dur_sum, log_prob);
            }
            beamlist_score[t] = dur_sum;
            thread_sum = lse(thread_sum, dur_sum);
        }

        // Normalize using shared memory (for numerical stability)
        sdata[threadIdx.x] = thread_sum;
        listReduce(sdata, threadIdx.x);
        thread_sum = sdata[0];
        for (int t = threadIdx.x; t < total_beamtails; t += blockDim.x) {
            for (int d = 0; d < duration_length; d++) {
                beamlist_duration[t + d * total_beamtails] -= thread_sum;
            }
            beamlist_score[t] -= thread_sum;
        }
    }

    // Backtracking
    __syncthreads();
    if (threadIdx.x == 0) {

        // Find the best end beam
        int best_beam = 0;
        float best_score = -flt_large;
        for (int t = 0; t < total_beamtails; t++) {
            if (beamlist_score[t] > best_score) {
                best_beam = t;
                best_score = beamlist_score[t];
            }
        }

        // Backtrack
        int t = best_beam;
        int len = 0;
        for (int n = block_length - 1; n >= 0; n--) {
            int tn = traceback[t + n * total_beamtails];
            if (tn < 0) {
                output[len++] = t >> (2 * (beamtail_length - kmer_length)); // Return kmers
                t = tn + total_beamtails; // Restore index
            }
            else {
                t = tn;
            }
        }
        // Pad with stop symbols
        for (int n = len; n < block_length; n++) {
            output[n] = -1;
        }
        // Reverse sequence
        for (int n = 0; n < (len >> 1); n++) {
            int32_t tmp = output[n];
            output[n] = output[len-n-1];
            output[len - n - 1] = tmp;
        }
    }
}


// Full beam search CUDA kernel
__global__
void dnaseq_beam_kernel(const float* __restrict__ nn_prior, int32_t* __restrict__ output, float* __restrict__ duration_probability,
                        const float* __restrict__ tail_factor, const float* __restrict__ transition_probability,
                        int32_t* __restrict__ current_id, int32_t* __restrict__ current_x_id, int32_t* __restrict__ parent_id, int32_t* __restrict__ parent_x_id,
                        int32_t* __restrict__ beamlist_kmer, int32_t* __restrict__ beamlist_x_kmer,
                        float* __restrict__ beamlist_duration, float* __restrict__ beamlist_x_duration, float* __restrict__ beamlist_score, float* __restrict__ beamlist_x_score,
                        int32_t* __restrict__ merge_id, int32_t* __restrict__ list_pos,
                        int32_t* __restrict__ traceback, int32_t* __restrict__ traceback_x,
                        int block_length, int kmer_length, int beamlist_length, int batch_size, int duration_length) {

    static __shared__ float sdata[max_threads_per_block + 16];
    sdata[threadIdx.x + 16] = -flt_large; // Clear list for boundary free reduction

    // Constants
    int batch_item = blockIdx.x;
    int total_kmers = 1 << (2 * kmer_length);
    float tail = tail_factor[batch_item];
    int sortlist_length = 1;
    for (int k = 5 * beamlist_length - 1; k > 0; k >>= 1) { // Find minimum length for sorting expanded beam list
        sortlist_length <<= 1;
    }
    int x_factor = sortlist_length > total_kmers ? sortlist_length : total_kmers;

    // Position buffers appropriately for current batch item
    nn_prior += total_kmers * block_length * batch_item;
    output += block_length * batch_item;
    duration_probability += duration_length * batch_item;

    current_id += beamlist_length * batch_item;
    current_x_id += x_factor * batch_item;
    parent_id += beamlist_length * batch_item;
    parent_x_id += x_factor * batch_item;
    beamlist_kmer += beamlist_length * block_length * batch_item;
    beamlist_x_kmer += x_factor * batch_item;
    beamlist_duration += beamlist_length * duration_length * batch_item;
    beamlist_x_duration += x_factor * duration_length * batch_item;
    beamlist_score += beamlist_length * batch_item;
    beamlist_x_score += x_factor * batch_item;

    traceback += beamlist_length * block_length * batch_item;
    traceback_x += x_factor * batch_item;

    merge_id += x_factor * batch_item;
    list_pos += x_factor * batch_item;

    // Temporary storage
    float log_prob;

    // Compute forward step
    for (int n = 0; n < block_length; n++) {

        if (n == 0) { // Initialize beams
            for (int t = threadIdx.x; t < total_kmers; t += blockDim.x) {
                parent_x_id[t] = t; // Makes the parents of first generation unique
                current_x_id[t] = t + x_factor; // Must not overlap with parents
                traceback_x[t] = 0; // Initialize

                beamlist_x_score[t] = logf(nn_prior[t + n * total_kmers]);
                beamlist_x_kmer[t] = t;
                for (int d = 0; d < duration_length; d++) {
                    beamlist_x_duration[t + d * x_factor] = beamlist_x_score[t] + logf(1 / (float)duration_length);
                }
            }
        }
        else { // Regular beam expansion
            // Initialize buffers used for sorting
            for (int t = threadIdx.x; t < sortlist_length; t += blockDim.x) {
                beamlist_x_score[t] = -flt_large; // Make sure unused entries end up last
                merge_id[t] = -1; // Make sure unused entries end up last
            }

            for (int t = threadIdx.x; t < beamlist_length; t += blockDim.x) {
                float dur_sum;

                // Continue parent without expanding
                current_x_id[t] = current_id[t];
                parent_x_id[t] = parent_id[t];

                int kp = beamlist_kmer[t + (n - 1) * beamlist_length]; // Parent (non-expanded) kmer
                beamlist_x_kmer[t] = kp;
                dur_sum = -flt_large;

                float obs = logf(nn_prior[kp + n * total_kmers]);
                for (int d = 0; d < duration_length - 2; d++) {
                    log_prob = obs + beamlist_duration[t + (d + 1) * beamlist_length];
                    beamlist_x_duration[t + d * x_factor] = log_prob;
                    dur_sum = lse(dur_sum, log_prob); // dur_sum accumulates total probability of durations in [1, duration_length - 2].
                }

                // for penultimate duration
                log_prob = obs + logf(1 - tail) + beamlist_duration[t + (duration_length - 1) * beamlist_length];
                beamlist_x_duration[t + (duration_length - 2) * x_factor] = log_prob;

                // for final duration
                dur_sum = lse(dur_sum, log_prob);
                log_prob = obs + logf(tail) + beamlist_duration[t + (duration_length - 1) * beamlist_length];
                beamlist_x_duration[t + (duration_length - 1) * x_factor] = log_prob;

                // what now
                dur_sum = lse(dur_sum, log_prob);
                beamlist_x_score[t] = dur_sum; // sums up all duration contributions (i.e., likelihood of beam surviving the next step)

                merge_id[t] = (parent_x_id[t] << 2) + (kp >> (2 * (kmer_length - 1))); // Unique ID for merge decision
                traceback_x[t] = t;

                // Expand all children
                for (int b = 0; b < 4; b++) {
                    int kt = kp + b * total_kmers; // Kmer transion
                    int kc = kt >> 2; // Child kmer
                    int tt = t + (b + 1) * beamlist_length; // Place in expanded list
                    obs = logf(nn_prior[kc + n * total_kmers]);
                    current_x_id[tt] = tt + (n + 1) * x_factor; // New unique ID for beam
                    parent_x_id[tt] = current_id[t];
                    beamlist_x_kmer[tt] = kc;
                    dur_sum = -flt_large;

                    for (int d = 0; d < duration_length; d++) {
                        log_prob = obs + logf(transition_probability[kt]) + beamlist_duration[t + 0 * beamlist_length] + logf(duration_probability[d]);
                        beamlist_x_duration[tt + d * x_factor] = log_prob;
                        dur_sum = lse(dur_sum, log_prob);
                    }
                    beamlist_x_score[tt] = dur_sum;
                    merge_id[tt] = (parent_x_id[tt] << 2) + b; // Unique ID for merge decision
                    traceback_x[tt] = t - beamlist_length; // Negative index for new base
                }
            }

            // Merge
            sort(merge_id, list_pos, sortlist_length);
            for (int t = threadIdx.x; t < (4 + 1) * beamlist_length; t += blockDim.x) {
                if (merge_id[t] == merge_id[t + 1]) { // Found two elements to merge
                    // parent id and kmer are allready the same
                    int t1 = list_pos[t];
                    int t2 = list_pos[t + 1];
                    if ((parent_x_id[t1] != parent_x_id[t2]) | (beamlist_x_kmer[t1] != beamlist_x_kmer[t2])) {
                        printf("Found an error in the code (batch_id=%d, n=%d, t1=%d, t2=%d, t=%d)!\n",blockIdx.x,n,t1,t2,t);
                        printf("  parent_x_id[t1] = %d)!\n", parent_x_id[t1]);
                        printf("  parent_x_id[t2] = %d)!\n", parent_x_id[t2]);
                        printf("  beamlist_x_kmer[t1] = %d)!\n", beamlist_x_kmer[t1]);
                        printf("  beamlist_x_kmer[t2] = %d)!\n", beamlist_x_kmer[t2]);
                        printf("  merge_id[t] = %d)!\n", merge_id[t]);
                        printf("  merge_id[t + 1] = %d)!\n", merge_id[t + 1]);
                    }

                    for (int d = 0; d < duration_length; d++) {
                        beamlist_x_duration[t1 + d * x_factor] = lse(beamlist_x_duration[t1 + d * x_factor], beamlist_x_duration[t2 + d * x_factor]);
                    }
                    if (beamlist_x_score[t2] > beamlist_score[t1]) {
                        traceback_x[t1] = traceback_x[t2]; // Keep the highest scoring path in traceback
                    }
                    beamlist_x_score[t1] = lse(beamlist_x_score[t1], beamlist_x_score[t2]);
                    beamlist_x_score[t2] = -flt_large; // Null out left over beam
                    if (current_x_id[t1] > current_x_id[t2]) current_x_id[t1] = current_x_id[t2]; // Always keep the lower id
                }
            }
        }

        // Sort beam list to allow for pruning for the beamlist_lenght best beams
        sort(beamlist_x_score, list_pos, (n == 0) ? total_kmers : sortlist_length);
        for (int t = threadIdx.x; t < beamlist_length; t += blockDim.x) {
            int tt = list_pos[t];
            current_id[t] = current_x_id[tt];
            parent_id[t] = parent_x_id[tt];
            for (int d = 0; d < duration_length; d++) {
                beamlist_duration[t + d * beamlist_length] = beamlist_x_duration[tt + d * x_factor];
            }
            beamlist_score[t] = beamlist_x_score[t]; // Not tt because this list is allready sorted
            beamlist_kmer[t + n * beamlist_length] = beamlist_x_kmer[tt];
            traceback[t + n * beamlist_length] = traceback_x[tt];
        }

        // Synchronize after pruning
        __syncthreads();

        // Normalize using shared memory (for numerical stability)
        float thread_sum = -flt_large;
        for (int t = threadIdx.x; t < beamlist_length; t += blockDim.x) {
            thread_sum = lse(thread_sum, beamlist_score[t]);
        }
        sdata[threadIdx.x] = thread_sum;
        listReduce(sdata, threadIdx.x);
        thread_sum = sdata[0];
        for (int t = threadIdx.x; t < beamlist_length; t += blockDim.x) {
            for (int d = 0; d < duration_length; d++) {
                beamlist_duration[t + d * beamlist_length] -= thread_sum;
            }
            beamlist_score[t] -= thread_sum;
        }
    }

    //return;

    // Backtracking
    __syncthreads();
    if (threadIdx.x == 0) {

        // Best beam is always on top due to prior sorting
        int best_beam = 0;

        // Backtrack
        int t = best_beam;
        int len = 0;
        for (int n = block_length - 1; n >= 0; n--) {
            int tn = traceback[t + n * beamlist_length];
            //printf("Trace back at n=%d is %d\n", n, tn);
            if (tn < 0) {
                output[len++] = beamlist_kmer[t + n * beamlist_length]; // Return kmers
                t = tn + beamlist_length; // Restore index
            }
            else {
                t = tn;
            }
        }
        // Pad with stop symbols
        for (int n = len; n < block_length; n++) {
            output[n] = -1;
        }
        // Reverse sequence
        for (int n = 0; n < (len >> 1); n++) {
            int32_t tmp = output[n];
            output[n] = output[len - n - 1];
            output[len - n - 1] = tmp;
        }
    }
}

__global__
void dnaseq_beam_primer_search_brute_kernel(const float* __restrict__ nn_prior, float* __restrict__ output_scores,
                                            float* __restrict__ duration_probability, const float* __restrict__ tail_factor,
                                            const float* __restrict__ transition_probability,
                                            const int32_t* __restrict__ primer, int primer_length,
                                            int32_t* __restrict__ current_id, int32_t* __restrict__ current_x_id,
                                            int32_t* __restrict__ parent_id, int32_t* __restrict__ parent_x_id,
                                            int32_t* __restrict__ kmer_seq_len, int32_t* __restrict__ kmer_seq_len_x,
                                            int32_t* __restrict__ start_pos, int32_t* __restrict__ start_pos_x,
                                            bool* __restrict__ is_root, bool* __restrict__ is_root_x,
                                            int32_t* __restrict__ beamlist_kmer, int32_t* __restrict__ beamlist_x_kmer,
                                            float* __restrict__ beamlist_duration, float* __restrict__ beamlist_x_duration,
                                            float* __restrict__ beamlist_score, float* __restrict__ beamlist_x_score,
                                            float* __restrict__ beamlist_score_norm, float* __restrict__ beamlist_x_score_norm,
                                            int32_t* __restrict__ merge_id, int32_t* __restrict__ list_pos,
                                            int block_length, int kmer_length, int beamlist_length, int batch_size, int duration_length) {

    // Constants
    int batch_item = blockIdx.x;
    int total_kmers = 1 << (2 * kmer_length);
    float tail = tail_factor[batch_item];

    int sortlist_length = 1;
    for (int k = 2 * beamlist_length - 1; k > 0; k >>= 1) { // Find minimum length for sorting expanded beam list
        sortlist_length <<= 1;
    }
    int x_factor = sortlist_length > total_kmers ? sortlist_length : total_kmers;
    int init_primer_kmer = 0;
    for(int i = 0; i < kmer_length; i++){
        init_primer_kmer <<= 2;
        init_primer_kmer += primer[kmer_length - i - 1];
    }
    //printf("  total_kmers = %d, init_kmer = %d, ", total_kmers, init_primer_kmer);
    //printf(" x_factor = %d, duration_length = %d, batch_size = %d, beamlist_length = %d, sortlist_length = %d \n", x_factor, duration_length, batch_size, beamlist_length, sortlist_length);

    // Position buffers appropriately for current batch item
    nn_prior += total_kmers * block_length * batch_item;
    output_scores += block_length * batch_item;//beamlist_length * batch_item;
    duration_probability += duration_length * batch_item;

    current_id += beamlist_length * batch_item;
    current_x_id += x_factor * batch_item;
    parent_id += beamlist_length * batch_item;
    parent_x_id += x_factor * batch_item;

    kmer_seq_len += beamlist_length * batch_item; // AB
    kmer_seq_len_x += x_factor * batch_item; // AB

    start_pos += beamlist_length * batch_item; // AB
    start_pos_x += x_factor * batch_item; // AB

    is_root += beamlist_length * batch_item; // AB
    is_root_x += x_factor * batch_item; // AB

    beamlist_kmer += beamlist_length * block_length * batch_item;
    beamlist_x_kmer += x_factor * batch_item;
    beamlist_duration += beamlist_length * duration_length * batch_item;
    beamlist_x_duration += x_factor * duration_length * batch_item;
    beamlist_score += beamlist_length * batch_item;
    beamlist_score_norm += beamlist_length * batch_item;
    beamlist_x_score += x_factor * batch_item;
    beamlist_x_score_norm += x_factor * batch_item;

    merge_id += x_factor * batch_item;
    list_pos += x_factor * batch_item;

    // Temporary storage
    float log_prob;

    // initialize all scores to -inf
    for (int i = 0; i < block_length; i++)
        output_scores[i] = -flt_large;

    // --------------------- iterate for each starting position ---------------------------------
    for(int start_pos_ = 1; start_pos_ <= block_length - kmer_length + 1; start_pos_++){

        // Compute forward step
        for (int n = start_pos_ - 1; n < start_pos_ + 600; n++) {

            if (n == start_pos_ - 1) { // Initialize beams
                for (int t = threadIdx.x; t < x_factor; t += blockDim.x) { //AB switched sortlist_length to x_factor
                    parent_x_id[t] = t; // Makes the parents of first generation unique
                    current_x_id[t] = t + x_factor; // Must not overlap with parents
                    beamlist_x_kmer[t] = t;

                    if (t == 0) { // put tree root only on one thread
                        beamlist_x_score[t] = logf(nn_prior[init_primer_kmer + n * total_kmers]);
                        beamlist_x_score_norm[t] = logf(nn_prior[init_primer_kmer + n * total_kmers]);

                        kmer_seq_len_x[t] = 1; // AB -> Initialize k-mer length hypothesized by this beam
                        beamlist_x_kmer[t] = init_primer_kmer;

                        //printf("init score = %f\n", logf(nn_prior[init_primer_kmer + n * total_kmers]));
                    } else {
                        // AB: only allow init_primer_kmer
                        beamlist_x_kmer[t] = 0;
                        beamlist_x_score[t] = -flt_large;
                        beamlist_x_score_norm[t] = -flt_large;
                        kmer_seq_len_x[t] = 0;
                    }

                    for (int d = 0; d < duration_length; d++) {
                        beamlist_x_duration[t + d * x_factor] = beamlist_x_score[t] + logf(1 / (float) duration_length);
                    }
                }
            } else { // Regular beam expansion
                // Initialize buffers used for sorting
                for (int t = threadIdx.x; t < x_factor; t += blockDim.x) { //AB switched sortlist_length to X_factor
                    beamlist_x_score[t] = -flt_large; // Make sure unused entries end up last
                    beamlist_x_score_norm[t] = -flt_large; // Make sure unused entries end up last
                    merge_id[t] = -1; // Make sure unused entries end up last
                    kmer_seq_len_x[t] = 0;
                }

                for (int t = threadIdx.x; t < beamlist_length; t += blockDim.x) {
                    float dur_sum;
                    int kp = beamlist_kmer[t + (n - 1) * beamlist_length]; // Parent (non-expanded) k-mer

                    // -------------- AB:  leaf beam 1: Continue parent without expanding, i.e., dwelling longer ----------
                    current_x_id[t] = current_id[t];
                    parent_x_id[t] = parent_id[t];
                    kmer_seq_len_x[t] = kmer_seq_len[t]; // length of sequence hypothesized by this beam

                    beamlist_x_kmer[t] = kp;
                    dur_sum = -flt_large;
                    float obs = logf(nn_prior[kp + n * total_kmers]);
                    if (kmer_seq_len[t] != 0) {
                        for (int d = 0; d < duration_length - 2; d++) {
                            log_prob = obs + beamlist_duration[t + (d + 1) * beamlist_length];
                            beamlist_x_duration[t + d * x_factor] = log_prob;
                            dur_sum = lse(dur_sum, log_prob);
                        }
                        log_prob = obs + logf(1 - tail) + beamlist_duration[t + (duration_length - 1) * beamlist_length];
                        beamlist_x_duration[t + (duration_length - 2) * x_factor] = log_prob;
                        dur_sum = lse(dur_sum, log_prob);

                        log_prob = obs + logf(tail) + beamlist_duration[t + (duration_length - 1) * beamlist_length];
                        beamlist_x_duration[t + (duration_length - 1) * x_factor] = log_prob;
                        dur_sum = lse(dur_sum, log_prob);

                        // AB update output_scores
                        // OPT 1: MAX
                        /*if (kmer_seq_len[t] == (primer_length - kmer_length + 1) && output_scores[start_pos_ - 1] < dur_sum)
                            output_scores[start_pos_ - 1] = dur_sum;*/
                        // OPT 2: SUM
                        if (kmer_seq_len[t] == (primer_length - kmer_length + 1) && dur_sum > -flt_large)
                            output_scores[start_pos_ - 1] = lse(dur_sum, output_scores[start_pos_ - 1]);

                    }

                    beamlist_x_score[t] = dur_sum;
                    beamlist_x_score_norm[t] = dur_sum / kmer_seq_len[t];
                    merge_id[t] =
                            (parent_x_id[t] << 2) + (kp >> (2 * (kmer_length - 1))); // Unique ID for merge decision


                    // --------------- AB: leaf beam 2: Expand by next base ----------------------
                    int tt = t + beamlist_length; // Place in expanded list
                    current_x_id[tt] = tt + (n + 1) * x_factor; // New unique ID for beam
                    parent_x_id[tt] = current_id[t];

                    kmer_seq_len_x[tt] = kmer_seq_len[t] + 1;

                    dur_sum = -flt_large;

                    if (kmer_seq_len[t] != 0 && kmer_seq_len[t] < (primer_length - kmer_length + 1)) {
                        int b = primer[kmer_seq_len_x[tt] + kmer_length - 2];
                        merge_id[tt] = (parent_x_id[tt] << 2) + b; // Unique ID for merge decision
                        int kt = kp + b * total_kmers; // K-mer transition
                        int kc = kt >> 2; // Child kmer

                        beamlist_x_kmer[tt] = kc;
                        obs = logf(nn_prior[kc + n * total_kmers]);

                        for (int d = 0; d < duration_length; d++) {
                            log_prob = obs //+ logf(transition_probability[kt]) +
                                       + beamlist_duration[t + 0 * beamlist_length] + logf(duration_probability[d]);
                            beamlist_x_duration[tt + d * x_factor] = log_prob;
                            dur_sum = lse(dur_sum, log_prob);
                        }

                        // AB update output_scores
                        // OPT 1: MAX
                        /*if (kmer_seq_len[t] == (primer_length - kmer_length + 1) && output_scores[start_pos_- 1] < dur_sum)
                            output_scores[start_pos_ - 1] = dur_sum;*/
                        // OPT 2: SUM
                        if (kmer_seq_len[t] == (primer_length - kmer_length) && dur_sum > -flt_large) {
                            output_scores[start_pos_ - 1] = lse(dur_sum, output_scores[start_pos_ - 1]);
                        }


                    }

                    beamlist_x_score[tt] = dur_sum;
                    beamlist_x_score_norm[tt] = dur_sum / (kmer_seq_len[t] + 1);

                    //if(beamlist_score[t] > -flt_large && beamlist_x_score[tt] <= -flt_large && kmer_seq_len[t] < 5)
                    //printf("kmer seq len = %d, score = %f, norm score = %f, new score = %f, new norm score = %f \n", (kmer_seq_len[t] + 1),
                    //           beamlist_score[t], beamlist_score_norm[t], beamlist_x_score[tt], beamlist_x_score_norm[tt]);



                }
                // ------------------------ leaf beams computed ---------------------------------

                // Merge
                sort(merge_id, list_pos, x_factor); //switched sortlist_length to x_factor
                for (int t = threadIdx.x; t < 2 * beamlist_length; t += blockDim.x) {
                    if (merge_id[t] == merge_id[t + 1] && merge_id[t] != -1) { // Found two elements to merge
                        // parent id and kmer are already the same
                        int t1 = list_pos[t];
                        int t2 = list_pos[t + 1];

                        if (kmer_seq_len_x[t1] != kmer_seq_len_x[t2] || kmer_seq_len_x[t2] == 0 || kmer_seq_len_x[t1] == 0) continue;

                        if ((parent_x_id[t1] != parent_x_id[t2]) | (beamlist_x_kmer[t1] != beamlist_x_kmer[t2])) {
                            printf("Found an error in the code (batch_id=%d, n=%d, t1=%d, t2=%d, t=%d)!\n", blockIdx.x,
                                   n, t1, t2, t);
                            printf("  parent_x_id[t1] = %d)!\n", parent_x_id[t1]);
                            printf("  parent_x_id[t2] = %d)!\n", parent_x_id[t2]);
                            printf("  beamlist_x_kmer[t1] = %d)!\n", beamlist_x_kmer[t1]);
                            printf("  beamlist_x_kmer[t2] = %d)!\n", beamlist_x_kmer[t2]);
                            printf("  merge_id[t] = %d)!\n", merge_id[t]);
                            printf("  merge_id[t + 1] = %d)!\n", merge_id[t + 1]);
                        }

                        for (int d = 0; d < duration_length; d++) {
                            beamlist_x_duration[t1 + d * x_factor] = lse(beamlist_x_duration[t1 + d * x_factor],
                                                                         beamlist_x_duration[t2 + d * x_factor]);
                        }

                        // two possibilities of merging :)
                        //if(start_pos_x[t1] == start_pos_x[t2]){
                        beamlist_x_score[t1] = lse(beamlist_x_score[t1], beamlist_x_score[t2]);
                        // AB assert that is_root_x values are equal??
                        beamlist_x_score[t2] = -flt_large; // Null out left over beam
                        if (current_x_id[t1] > current_x_id[t2])
                            current_x_id[t1] = current_x_id[t2]; // Always keep the lower id
                        //}
                        /*else{
                            beamlist_x_score[t1] = (beamlist_x_score[t1] > beamlist_x_score[t2]) ? beamlist_x_score[t1] : beamlist_x_score[t2];
                            start_pos_x[t1] = (beamlist_x_score[t1] > beamlist_x_score[t2]) ? start_pos_x[t1] : start_pos_x[t2];
                            is_root_x[t1] = (beamlist_x_score[t1] > beamlist_x_score[t2]) ? is_root_x[t1] : is_root_x[t2];
                        }*/
                    }

                }
                //  ---------------------- Merge ends --------------------------------------------
            }

            // Sort beam list to allow for pruning for the beamlist_length best beams
            sort(beamlist_x_score, list_pos, x_factor); // sortlist_length to x_factor
            for (int t = threadIdx.x; t < beamlist_length; t += blockDim.x) {
                int tt = list_pos[t];
                current_id[t] = current_x_id[tt];
                parent_id[t] = parent_x_id[tt];
                kmer_seq_len[t] = kmer_seq_len_x[tt]; // AB

                for (int d = 0; d < duration_length; d++) {
                    beamlist_duration[t + d * beamlist_length] = beamlist_x_duration[tt + d * x_factor];
                }
                beamlist_score[t] = beamlist_x_score[t]; // Not tt because this list is already sorted
                beamlist_score_norm[t] = beamlist_x_score_norm[t];
                beamlist_kmer[t + n * beamlist_length] = beamlist_x_kmer[tt];

            }
            // Synchronize after pruning
            __syncthreads();
        }
        __syncthreads();
    }

    //return;

    // Backtracking
    __syncthreads();
    if (threadIdx.x == 0) {

        // scan through beams. Only select those which have covered the full primer
        /*for(int t = 0; t < beamlist_length; t++){
            if(kmer_seq_len[t] == primer_length - kmer_length + 1){
                output_scores[start_pos[t] - 1] = beamlist_score[t];
            }
        }*/

    }
}

__global__
void dnaseq_beam_primer_search_kernel(const float* __restrict__ nn_prior, float* __restrict__ output_scores,
                                      float* __restrict__ duration_probability, const float* __restrict__ tail_factor,
                                      const float* __restrict__ transition_probability,
                                      const int32_t* __restrict__ primer, int primer_length,
                                      int32_t* __restrict__ current_id, int32_t* __restrict__ current_x_id,
                                      int32_t* __restrict__ parent_id, int32_t* __restrict__ parent_x_id,
                                      int32_t* __restrict__ kmer_seq_len, int32_t* __restrict__ kmer_seq_len_x,
                                      int32_t* __restrict__ start_pos, int32_t* __restrict__ start_pos_x,
                                      int32_t* __restrict__ beamlist_kmer, int32_t* __restrict__ beamlist_x_kmer,
                                      float* __restrict__ beamlist_duration, float* __restrict__ beamlist_x_duration,
                                      float* __restrict__ beamlist_score, float* __restrict__ beamlist_x_score,
                                      float* __restrict__ beamlist_score_norm, float* __restrict__ beamlist_x_score_norm,
                                      int32_t* __restrict__ merge_id, int32_t* __restrict__ list_pos,
                                      int block_length, int kmer_length, int beamlist_length, int batch_size, int duration_length) {

    // Constants
    int batch_item = blockIdx.x;
    int total_kmers = 1 << (2 * kmer_length);
    float tail = tail_factor[batch_item];

    int segment_length = 512;
    int max_num_primer_samples = 375;
    int shift = 200;
    
    //if(threadIdx.x == 0)
    //    printf("shift: %d\n", shift);
    
    int sortlist_length = 1;
    for (int k = 2 * beamlist_length - 1; k > 0; k >>= 1) {
        sortlist_length <<= 1;
    }
    int x_factor = sortlist_length;

    // Position buffers appropriately for current batch item
    nn_prior += total_kmers * block_length * batch_item;
    output_scores += block_length * batch_item;
    duration_probability += duration_length * batch_item;
    primer += primer_length * batch_item;

    current_id += beamlist_length * batch_item;
    current_x_id += x_factor * batch_item;
    parent_id += beamlist_length * batch_item;
    parent_x_id += x_factor * batch_item;

    kmer_seq_len += beamlist_length * batch_item;
    kmer_seq_len_x += x_factor * batch_item;

    start_pos += beamlist_length * batch_item;
    start_pos_x += x_factor * batch_item;

    beamlist_kmer += beamlist_length * block_length * batch_item;
    beamlist_x_kmer += x_factor * batch_item;
    beamlist_duration += beamlist_length * duration_length * batch_item;
    beamlist_x_duration += x_factor * duration_length * batch_item;
    beamlist_score += beamlist_length * batch_item;
    beamlist_score_norm += beamlist_length * batch_item;
    beamlist_x_score += x_factor * batch_item;
    beamlist_x_score_norm += x_factor * batch_item;

    merge_id += x_factor * batch_item;
    list_pos += x_factor * batch_item;

    // Temporary storage
    float log_prob;

    int init_primer_kmer = 0;
    for(int i = 0; i < kmer_length; i++){
        init_primer_kmer <<= 2;
        init_primer_kmer += primer[kmer_length - i - 1];
    }

    // initialize all scores to -inf
    for (int i = threadIdx.x; i < block_length; i += blockDim.x)
        output_scores[i] = -flt_large;
    __syncthreads();

    int max_position = block_length - max_num_primer_samples;

    // Loop over all start_offsets from 0 to shift-1
    for (int start_offset = 0; start_offset < shift; start_offset++) {
        
        // For this start_offset, calculate how many positions we have: start_offset, start_offset+shift, start_offset+2*shift, ...
        int num_positions_for_offset = 0;
        for (int pos = start_offset; pos <= max_position; pos += shift) {
            num_positions_for_offset++;
        }
        
        // Process these positions in batches of segment_length (512)
        int num_batches = (num_positions_for_offset + segment_length - 1) / segment_length;
        
        for (int batch_idx = 0; batch_idx < num_batches; batch_idx++) {
            
            // CLEANUP OF THE CHILDREN'S BEAM LIST
            for (int i = threadIdx.x; i < x_factor; i += blockDim.x) {
                beamlist_x_score[i] = -flt_large;
                merge_id[i] = -1;
            }
            __syncthreads();

            // A. GENERATE INITIAL BEAMS
            // For this batch, we process positions: start_offset + (batch_idx*segment_length + t)*shift
            for (int t = threadIdx.x; t < segment_length; t += blockDim.x) {
                int position_idx = batch_idx * segment_length + t;
                int beam_starting_pos = start_offset + position_idx * shift;
                
                // Make sure we don't exceed the valid range
                if (beam_starting_pos > max_position) {
                    beamlist_x_score[t] = -flt_large;
                    continue;
                }

                start_pos_x[t] = beam_starting_pos;
                parent_x_id[t] = t;
                current_x_id[t] = t + x_factor;
                kmer_seq_len_x[t] = 1;
                beamlist_x_kmer[t] = init_primer_kmer;

                beamlist_x_score[t] = logf(nn_prior[init_primer_kmer + beam_starting_pos * total_kmers]);

                for (int d = 0; d < duration_length; d++) {
                    beamlist_x_duration[t + d * x_factor] = beamlist_x_score[t] + logf(duration_probability[d]);
                }
            }
            __syncthreads();

            // B. Propagate the beams for primer samples
            for (int sample_depth = 1; sample_depth < max_num_primer_samples; sample_depth++) {

                // 1. Sort the children
                sort(beamlist_x_score, list_pos, x_factor);
                
                // 2. Prune by copying top beams to parents' list
                for (int t = threadIdx.x; t < beamlist_length; t += blockDim.x) {
                    int tt = list_pos[t];
                    start_pos[t] = start_pos_x[tt];
                    parent_id[t] = parent_x_id[tt];
                    current_id[t] = current_x_id[tt];
                    kmer_seq_len[t] = kmer_seq_len_x[tt];
                    beamlist_kmer[t] = beamlist_x_kmer[tt];
                    beamlist_score[t] = beamlist_x_score[t];

                    for (int d = 0; d < duration_length; d++) {
                        beamlist_duration[t + d * beamlist_length] = beamlist_x_duration[tt + d * x_factor];
                    }
                }
                __syncthreads();

                // 3. Generate new children
                // 3.1. Initialize children arrays
                for (int t = threadIdx.x; t < x_factor; t += blockDim.x) {
                    beamlist_x_score[t] = -flt_large;
                    merge_id[t] = -1;
                    kmer_seq_len_x[t] = 0;
                }
                __syncthreads();

                // 3.2. Fill in children array with new leafs
                for (int t = threadIdx.x; t < beamlist_length; t += blockDim.x) {
                    // Check if this is a valid beam (not a pruned one with -flt_large score)
                    if (beamlist_score[t] <= -flt_large + 1.0f) {
                        continue;
                    }
                    
                    int current_sample = start_pos[t] + sample_depth;
                    
                    // Bounds check for current_sample
                    if (current_sample >= block_length) {
                        continue;
                    }

                    float dur_sum;
                    int kp = beamlist_kmer[t];

                    // 3.2.1 Dwelling leaf (continue without expanding)
                    start_pos_x[t] = start_pos[t];
                    parent_x_id[t] = parent_id[t];
                    current_x_id[t] = current_id[t];
                    kmer_seq_len_x[t] = kmer_seq_len[t];
                    beamlist_x_kmer[t] = kp;

                    dur_sum = -flt_large;
                    float obs = logf(nn_prior[kp + current_sample * total_kmers]);
                    
                    for (int d = 0; d < duration_length - 2; d++) {
                        log_prob = obs + beamlist_duration[t + (d + 1) * beamlist_length];
                        beamlist_x_duration[t + d * x_factor] = log_prob;
                        dur_sum = lse(dur_sum, log_prob);
                    }
                    
                    log_prob = obs + logf(1 - tail) + beamlist_duration[t + (duration_length - 1) * beamlist_length];
                    beamlist_x_duration[t + (duration_length - 2) * x_factor] = log_prob;
                    dur_sum = lse(dur_sum, log_prob);

                    log_prob = obs + logf(tail) + beamlist_duration[t + (duration_length - 1) * beamlist_length];
                    beamlist_x_duration[t + (duration_length - 1) * x_factor] = log_prob;
                    dur_sum = lse(dur_sum, log_prob);

                    beamlist_x_score[t] = dur_sum;

                    if (kmer_seq_len_x[t] == (primer_length - kmer_length + 1) && dur_sum > -flt_large)
                        output_scores[start_pos_x[t]] = lse(dur_sum, output_scores[start_pos_x[t]]);

                    merge_id[t] = (start_pos_x[t] << 25) + (parent_x_id[t] << 2) + (kp >> (2 * (kmer_length - 1)));

                    // 3.2.2 Expansion leaf (switch to next kmer)
                    int tt = t + beamlist_length;
                    
                    // Ensure tt is within bounds of x_factor
                    if (tt >= x_factor) {
                        continue;
                    }
                    
                    start_pos_x[tt] = start_pos[t];
                    parent_x_id[tt] = current_id[t];
                    current_x_id[tt] = tt + (current_sample + 1) * x_factor;
                    kmer_seq_len_x[tt] = kmer_seq_len[t] + 1;

                    dur_sum = -flt_large;

                    if (kmer_seq_len[t] < (primer_length - kmer_length + 1)) {
                        int b = primer[kmer_seq_len_x[tt] + kmer_length - 2];
                        merge_id[tt] = (start_pos_x[t] << 25) + (parent_x_id[tt] << 2) + b;

                        int kt = kp + b * total_kmers;
                        int kc = kt >> 2;

                        beamlist_x_kmer[tt] = kc;
                        obs = logf(nn_prior[kc + current_sample * total_kmers]);

                        for (int d = 0; d < duration_length; d++) {
                            log_prob = obs + beamlist_duration[t + 0 * beamlist_length] + logf(duration_probability[d]);
                            beamlist_x_duration[tt + d * x_factor] = log_prob;
                            dur_sum = lse(dur_sum, log_prob);
                        }

                        if (kmer_seq_len_x[tt] == (primer_length - kmer_length + 1) && dur_sum > -flt_large)
                            output_scores[start_pos_x[tt]] = lse(dur_sum, output_scores[start_pos_x[tt]]);
                    }
                    beamlist_x_score[tt] = dur_sum;
                }
                __syncthreads();

                // 4. Merge the children
                sort(merge_id, list_pos, x_factor);
                for (int t = threadIdx.x; t < 2 * beamlist_length; t += blockDim.x) {
                    if (t + 1 >= x_factor) continue; // Bounds check
                    
                    if (merge_id[t] == merge_id[t + 1] && merge_id[t] != -1) {
                        int t1 = list_pos[t];
                        int t2 = list_pos[t + 1];

                        if (kmer_seq_len_x[t1] != kmer_seq_len_x[t2] || kmer_seq_len_x[t2] == 0 || kmer_seq_len_x[t1] == 0) 
                            continue;

                        for (int d = 0; d < duration_length; d++) {
                            beamlist_x_duration[t1 + d * x_factor] = lse(beamlist_x_duration[t1 + d * x_factor],
                                                                         beamlist_x_duration[t2 + d * x_factor]);
                        }

                        beamlist_x_score[t1] = lse(beamlist_x_score[t1], beamlist_x_score[t2]);
                        beamlist_x_score[t2] = -flt_large;
                        
                        if (current_x_id[t1] > current_x_id[t2])
                            current_x_id[t1] = current_x_id[t2];
                    }
                }
                __syncthreads();
            }
            __syncthreads();
        }
    }
}
// Full
__global__
void dnaseq_beam_decoder_conv_kernel(const float* __restrict__ nn_prior, int32_t* __restrict__ output,
                                     float* __restrict__ codeword_score, uint64_t* __restrict__ num_scores, float* __restrict__ duration_probability,
                                     const float* __restrict__ tail_factor, const float* __restrict__ transition_probability,
                                     const int32_t* fwd_primer, const int32_t* bck_primer, const int primer_length, const int32_t* offset, const int cw_length,
                                     int32_t* __restrict__ current_id, int32_t* __restrict__ current_x_id, int32_t* __restrict__ parent_id, int32_t* __restrict__ parent_x_id,
                                     int32_t* __restrict__ kmer_seq_len, int32_t* __restrict__ kmer_seq_len_x,
                                     uint32_t* __restrict__ syndrome_state, uint32_t* __restrict__ syndrome_state_x,
                                     const int32_t* params, const int32_t* num_inputs,
                                     const uint32_t* allowedEdges, const uint32_t* term_cs, const uint8_t* term_inp, const uint32_t* term_ns, const int32_t* term_offsets,
                                     int32_t* __restrict__ beamlist_kmer, int32_t* __restrict__ beamlist_x_kmer,
                                     float* __restrict__ beamlist_duration, float* __restrict__ beamlist_x_duration, float* __restrict__ beamlist_score, float* __restrict__ beamlist_x_score,
                                     int32_t* __restrict__ merge_id, int32_t* __restrict__ list_pos,
                                     int32_t* __restrict__ traceback, int32_t* __restrict__ traceback_x,
                                     int block_length, int kmer_length, int beamlist_length, int batch_size, int duration_length) {

    __shared__ float best_score;
    __shared__ int best_idx;

    // Constants
    int c = params[0];
    int total_states = params[1];
    int num_term_code_symbols = params[2];
    int target_kmer_length = cw_length + 2 * primer_length - kmer_length + 1;

    int batch_item = blockIdx.x;
    int total_kmers = 1 << (2 * kmer_length);
    float tail = tail_factor[batch_item];
    int sortlist_length = 1;
    for (int k = 5 * beamlist_length - 1; k > 0; k >>= 1) { // Find minimum length for sorting expanded beam list
        sortlist_length <<= 1;
    }
    int x_factor = sortlist_length;

    // Position buffers appropriately for current batch item
    nn_prior += total_kmers * block_length * batch_item;
    output += target_kmer_length * batch_item;
    duration_probability += duration_length * batch_item;

    fwd_primer += primer_length * batch_item;
    bck_primer += primer_length * batch_item;
    offset += cw_length * batch_item;

    current_id += beamlist_length * batch_item;
    current_x_id += x_factor * batch_item;
    parent_id += beamlist_length * batch_item;
    parent_x_id += x_factor * batch_item;
    beamlist_kmer += beamlist_length * block_length * batch_item;
    beamlist_x_kmer += x_factor * batch_item;
    beamlist_duration += beamlist_length * duration_length * batch_item;
    beamlist_x_duration += x_factor * duration_length * batch_item;
    beamlist_score += beamlist_length * batch_item;
    beamlist_x_score += x_factor * batch_item;

    traceback += beamlist_length * block_length * batch_item;
    traceback_x += x_factor * batch_item;

    merge_id += x_factor * batch_item;
    list_pos += x_factor * batch_item;

    kmer_seq_len += beamlist_length * batch_item;
    kmer_seq_len_x += x_factor * batch_item;
    syndrome_state += beamlist_length * batch_item;
    syndrome_state_x += x_factor * batch_item;

    // Temporary storage
    float log_prob;
    int init_primer_kmer = 0;
    for(int i = 0; i < kmer_length; i++){
        init_primer_kmer <<= 2;
        init_primer_kmer += fwd_primer[kmer_length - i - 1];//primer[i];
    }

    if (threadIdx.x == 0) {
        codeword_score[batch_item] = -flt_large;
        num_scores[batch_item] = 0;
        for (int ni = 0; ni < target_kmer_length; ni++) {
            output[ni] = -1;
        }
    }
    __syncthreads();

    // Compute forward step
    for (int n = 0; n < block_length; n++) {

        if (threadIdx.x == 0) {
            best_score = codeword_score[batch_item];
            best_idx = -1;
        }
        __syncthreads();

        if (n == 0) { // Initialize beams
            for (int t = threadIdx.x; t < x_factor; t += blockDim.x) {
                parent_x_id[t] = t; // Makes the parents of first generation unique
                current_x_id[t] = t + x_factor; // Must not overlap with parents
                traceback_x[t] = 0; // Initialize

                beamlist_x_score[t] = (t == init_primer_kmer) ? logf(nn_prior[t + n * total_kmers]) : -flt_large;
                beamlist_x_kmer[t] = t;

                kmer_seq_len_x[t] = (t == init_primer_kmer) ? 1 : 0;
                syndrome_state_x[t] = 0;

                for (int d = 0; d < duration_length; d++) {
                    beamlist_x_duration[t + d * x_factor] = beamlist_x_score[t] + logf(1 / (float)duration_length);
                }
            }
        }
        else { // Regular beam expansion
            // Initialize buffers used for sorting
            for (int t = threadIdx.x; t < sortlist_length; t += blockDim.x) {
                beamlist_x_score[t] = -flt_large; // Make sure unused entries end up last
                merge_id[t] = -1; // Make sure unused entries end up last
            }

            // create child beams
            for (int t = threadIdx.x; t < beamlist_length; t += blockDim.x) {
                float dur_sum;

                //  ========================= Continue parent without expanding ================================
                current_x_id[t] = current_id[t];
                parent_x_id[t] = parent_id[t];

                int kp = beamlist_kmer[t + (n - 1) * beamlist_length]; // Parent (non-expanded) kmer
                beamlist_x_kmer[t] = kp;
                dur_sum = -flt_large;

                float obs = logf(nn_prior[kp + n * total_kmers]);
                for (int d = 0; d < duration_length - 2; d++) {
                    log_prob = obs + beamlist_duration[t + (d + 1) * beamlist_length];
                    beamlist_x_duration[t + d * x_factor] = log_prob;
                    dur_sum = lse(dur_sum, log_prob); // dur_sum accumulates total probability of durations in [1, duration_length - 2].
                    num_scores[batch_item] += 1;
                }

                // for penultimate duration
                log_prob = obs + logf(1 - tail) + beamlist_duration[t + (duration_length - 1) * beamlist_length];
                beamlist_x_duration[t + (duration_length - 2) * x_factor] = log_prob;
                num_scores[batch_item] += 1;
                
                // for final duration
                dur_sum = lse(dur_sum, log_prob);
                log_prob = obs + logf(tail) + beamlist_duration[t + (duration_length - 1) * beamlist_length];
                beamlist_x_duration[t + (duration_length - 1) * x_factor] = log_prob;
                num_scores[batch_item] += 1;
                
                // what now
                dur_sum = lse(dur_sum, log_prob);
                beamlist_x_score[t] = dur_sum; // sums up all duration contributions (i.e., likelihood of beam surviving the next step)

                merge_id[t] = (parent_x_id[t] << 2) + (kp >> (2 * (kmer_length - 1))); // Unique ID for merge decision
                traceback_x[t] = t;

                kmer_seq_len_x[t] = kmer_seq_len[t]; // length of sequence hypothesized by this beam
                syndrome_state_x[t] = syndrome_state[t];

                // =========================== Expand all children ===============================================
                for (int b = 0; b < 4; b++) {
                    int kt = kp + b * total_kmers; // K-mer transion
                    int kc = kt >> 2; // Child k-mer
                    int tt = t + (b + 1) * beamlist_length; // Place in expanded list
                    obs = logf(nn_prior[kc + n * total_kmers]);
                    current_x_id[tt] = tt + (n + 1) * x_factor; // New unique ID for beam
                    parent_x_id[tt] = current_id[t];
                    beamlist_x_kmer[tt] = kc;
                    dur_sum = -flt_large;

                    kmer_seq_len_x[tt] = (kmer_seq_len[t] > 0) ? (kmer_seq_len[t] + 1) : 0;
                    syndrome_state_x[tt] = 0;

                    // CASE 1: The next base to be extended is still part of the primer
                    if(kmer_seq_len[t] > 0 && kmer_seq_len[t] < (primer_length - kmer_length + 1) &&
                        b == fwd_primer[kmer_seq_len[t] + kmer_length - 1]){
                        merge_id[tt] = (parent_x_id[tt] << 2) + b; // Unique ID for merge decision

                        // added condition
                        for (int d = 0; d < duration_length; d++) {
                            log_prob = obs + logf(transition_probability[kt]) +
                                        beamlist_duration[t + 0 * beamlist_length] + logf(duration_probability[d]);
                            beamlist_x_duration[tt + d * x_factor] = log_prob;
                            num_scores[batch_item] += 1;
                            dur_sum = lse(dur_sum, log_prob);
                        }
                    }
                    // CASE 2: The next base is part of the codeword (non-terminating part of trellis) [INCORPORATE OFFSET]
                    else if(kmer_seq_len[t] >= (primer_length - kmer_length + 1) &&
                        kmer_seq_len[t] <= primer_length + cw_length - kmer_length - num_term_code_symbols){
                        int dec_tree_level = (kmer_seq_len[t] - (primer_length - kmer_length + 1)) % c;
                        int b_cw = (b + 4 - offset[kmer_seq_len[t] - (primer_length - kmer_length + 1)]) % 4;
                        int index = dec_tree_level * total_states * 8 + syndrome_state[t] * 8 + b_cw * 2;
                        uint32_t has_edge = allowedEdges[index];

                        if(has_edge == 1){
                            // update syndrome state
                            syndrome_state_x[tt] = allowedEdges[index + 1];
                            merge_id[tt] = (parent_x_id[tt] << 2) + b; // Unique ID for merge decision
                            for (int d = 0; d < duration_length; d++) {
                                log_prob = obs + logf(transition_probability[kt]) +
                                            beamlist_duration[t + 0 * beamlist_length] + logf(duration_probability[d]);
                                beamlist_x_duration[tt + d * x_factor] = log_prob;
                                dur_sum = lse(dur_sum, log_prob);
                                num_scores[batch_item] += 1;
                            }
                        }
                    }
                        // CASE 3: The next base is part of the codeword (terminating part of trellis) [INCORPORATE OFFSET]
                    else if(kmer_seq_len[t] > (primer_length + cw_length - kmer_length - num_term_code_symbols) && kmer_seq_len[t] <= (primer_length + cw_length - kmer_length)){

                        int dec_tree_level = kmer_seq_len[t] - (primer_length + cw_length - num_term_code_symbols - kmer_length + 1);

                        // locate that entry in range term_offsets[dec_tree_level] and term_offsets[dec_tree_level + 1] - 1, in the array term_cs, that equals syndrome_state[t]
                        int left = term_offsets[dec_tree_level], right = term_offsets[dec_tree_level + 1] - 1;
                        int cs_index = -1;

                        while (left <= right) {
                            int mid = left + (right - left) / 2;
                            if (term_cs[mid] == syndrome_state[t]) {
                                cs_index = mid;
                                break;
                            }
                            if (term_cs[mid] < syndrome_state[t]) left = mid + 1;
                            else right = mid - 1;
                        }

                        assert(cs_index != -1);

                        int b_cw = (b + 4 - offset[kmer_seq_len[t] - (primer_length - kmer_length + 1)]) % 4;

                        if(term_inp[cs_index] == b_cw){

                            // update syndrome state
                            syndrome_state_x[tt] = term_ns[cs_index];
                            merge_id[tt] = (parent_x_id[tt] << 2) + b; // Unique ID for merge decision
                            for (int d = 0; d < duration_length; d++) {
                                log_prob = obs + logf(transition_probability[kt]) + beamlist_duration[t + 0 * beamlist_length] + logf(duration_probability[d]);
                                beamlist_x_duration[tt + d * x_factor] = log_prob;
                                dur_sum = lse(dur_sum, log_prob);
                                num_scores[batch_item] += 1;
                            }
                        }
                    }
                        // CASE 4: terminate with backward primer
                    else if(kmer_seq_len[t] > (primer_length + cw_length - kmer_length) && kmer_seq_len[t] <= (2 * primer_length + cw_length - kmer_length) && b == bck_primer[kmer_seq_len[t] - (primer_length + cw_length - kmer_length) - 1]){
                        merge_id[tt] = (parent_x_id[tt] << 2) + b; // Unique ID for merge decision
                        for (int d = 0; d < duration_length; d++) {
                            log_prob = obs + logf(transition_probability[kt]) + beamlist_duration[t + 0 * beamlist_length] + logf(duration_probability[d]);
                            beamlist_x_duration[tt + d * x_factor] = log_prob;
                            dur_sum = lse(dur_sum, log_prob);
                            num_scores[batch_item] += 1;
                        }
                    }

                    beamlist_x_score[tt] = dur_sum;
                    traceback_x[tt] = t - beamlist_length; // Negative index for new base
                }
            }

            // Merge
            sort(merge_id, list_pos, sortlist_length);
            for (int t = threadIdx.x; t < (4 + 1) * beamlist_length; t += blockDim.x) {
                if (merge_id[t] == merge_id[t + 1] && merge_id[t] != -1) { // Found two elements to merge

                    // parent id and k-mer are already the same
                    int t1 = list_pos[t];
                    int t2 = list_pos[t + 1];

                    if ((parent_x_id[t1] != parent_x_id[t2]) | (beamlist_x_kmer[t1] != beamlist_x_kmer[t2])) {
                        printf("Found an error in the code (batch_id=%d, n=%d, t1=%d, t2=%d, t=%d)!\n",blockIdx.x,n,t1,t2,t);
                        printf("  parent_x_id[t1] = %d)!\n", parent_x_id[t1]);
                        printf("  parent_x_id[t2] = %d)!\n", parent_x_id[t2]);
                        printf("  beamlist_x_kmer[t1] = %d)!\n", beamlist_x_kmer[t1]);
                        printf("  beamlist_x_kmer[t2] = %d)!\n", beamlist_x_kmer[t2]);
                        printf("  merge_id[t] = %d)!\n", merge_id[t]);
                        printf("  merge_id[t + 1] = %d)!\n", merge_id[t + 1]);
                        printf("  syndrome_state_x[t1] = %d)!\n", syndrome_state_x[t1]);
                        printf("  syndrome_state_x[t2] = %d)!\n", syndrome_state_x[t2]);
                        printf("  kmer_seq_len_x[t1] = %d)!\n", kmer_seq_len_x[t1]);
                        printf("  kmer_seq_len_x[t2] = %d)!\n", kmer_seq_len_x[t2]);
                    }

                    // ==================== two kinds of merging depending on syndrome states ========================
                    // sum up scores if same syndrome state, else take max
                    if(syndrome_state_x[t1] == syndrome_state_x[t2]){
                        for (int d = 0; d < duration_length; d++) {
                            beamlist_x_duration[t1 + d * x_factor] = lse(beamlist_x_duration[t1 + d * x_factor], beamlist_x_duration[t2 + d * x_factor]);
                        }
                        if (beamlist_x_score[t2] > beamlist_score[t1]) {
                            traceback_x[t1] = traceback_x[t2]; // Keep the highest scoring path in traceback
                        }
                        beamlist_x_score[t1] = lse(beamlist_x_score[t1], beamlist_x_score[t2]);
                        if (current_x_id[t1] > current_x_id[t2]) current_x_id[t1] = current_x_id[t2]; // Always keep the lower id
                    }
                    else{
                        if(beamlist_x_score[t1] < beamlist_x_score[t2]){
                            syndrome_state_x[t1] = syndrome_state_x[t2];
                            for (int d = 0; d < duration_length; d++) {
                                beamlist_x_duration[t1 + d * x_factor] = beamlist_x_duration[t2 + d * x_factor];
                            }
                            beamlist_x_score[t1] = beamlist_x_score[t2];
                            current_x_id[t1] = current_x_id[t2];
                            traceback_x[t1] = traceback_x[t2];
                        }
                    }
                    beamlist_x_score[t2] = -flt_large; // Null out left over beam
                    // ================================================================================================
                }

            }

        }

        // Sort beam list to allow for pruning for the beamlist_length best beams
        sort(beamlist_x_score, list_pos, sortlist_length);

        // pruning
        for (int t = threadIdx.x; t < beamlist_length; t += blockDim.x) {
            int tt = list_pos[t];
            current_id[t] = current_x_id[tt];
            parent_id[t] = parent_x_id[tt];
            kmer_seq_len[t] = kmer_seq_len_x[tt];
            syndrome_state[t] = syndrome_state_x[tt];

            for (int d = 0; d < duration_length; d++) {
                beamlist_duration[t + d * beamlist_length] = beamlist_x_duration[tt + d * x_factor];
            }

            beamlist_score[t] = beamlist_x_score[t]; // Not tt because this list is allready sorted
            beamlist_kmer[t + n * beamlist_length] = beamlist_x_kmer[tt];
            traceback[t + n * beamlist_length] = traceback_x[tt];

        }

        __syncthreads();

        // find best score among valid candidates
        if(threadIdx.x == 0){
            for (int t = 0; t < beamlist_length; t++) {
                if(beamlist_score[t] < best_score)
                    break;
                else if(kmer_seq_len[t] == target_kmer_length && best_score < beamlist_score[t]){
                    best_score = beamlist_score[t];
                    best_idx = t;
                    break;
                }
            }
        }

        __syncthreads();

        // thread 0 will update final output
        if(threadIdx.x == 0 && best_idx >= 0 && best_score > codeword_score[batch_item]){

            //  update score
            codeword_score[batch_item] = best_score;

            // update output
            int ti = best_idx;
            int len = 0;
            for(int ni = n; ni >= 0; ni--){
                int tn = traceback[ti + ni * beamlist_length];
                if(tn < 0){
                    output[len++] = beamlist_kmer[ti + ni * beamlist_length]; // Return kmers
                    ti = tn + beamlist_length; // Restore index
                }
                else    ti = tn;
            }
            output[len++] = init_primer_kmer;
            // pad with stop symbols
            for (int ni = len; ni < target_kmer_length; ni++) {
                output[ni] = -1;
            }
            // reverse sequence
            for (int ni = 0; ni < (len >> 1); ni++) {
                int32_t tmp = output[ni];
                output[ni] = output[len - ni - 1];
                output[len - ni - 1] = tmp;
            }

        }

        // Synchronize after pruning
        __syncthreads();
    }

    __syncthreads();
}

__global__
void dnaseq_beam_decoder_marker_kernel(const float* __restrict__ nn_prior, int32_t* __restrict__ output,
                                       float* __restrict__ codeword_score, uint64_t* __restrict__ num_scores, float* __restrict__ duration_probability,
                                       const float* __restrict__ tail_factor, const float* __restrict__ transition_probability,
                                       const int32_t* fwd_primer, const int32_t* bck_primer, const int primer_length, const int32_t* offset,
                                       const int cw_length, const int* n_block, int marker_length, const int32_t* marker,
                                       int32_t* __restrict__ current_id, int32_t* __restrict__ current_x_id, int32_t* __restrict__ parent_id, int32_t* __restrict__ parent_x_id,
                                       int32_t* __restrict__ kmer_seq_len, int32_t* __restrict__ kmer_seq_len_x,
                                       int32_t* __restrict__ beamlist_kmer, int32_t* __restrict__ beamlist_x_kmer,
                                       float* __restrict__ beamlist_duration, float* __restrict__ beamlist_x_duration, float* __restrict__ beamlist_score, float* __restrict__ beamlist_x_score,
                                       int32_t* __restrict__ merge_id, int32_t* __restrict__ list_pos,
                                       int32_t* __restrict__ traceback, int32_t* __restrict__ traceback_x,
                                       int block_length, int kmer_length, int beamlist_length, int batch_size, int duration_length) {

    __shared__ float best_score;
    __shared__ int best_idx;

    // Constants
    int n_marker_block = n_block[0];
    int target_kmer_length = cw_length + 2 * primer_length - kmer_length + 1;
    int codeblock_length = n_marker_block + marker_length;

    int batch_item = blockIdx.x;
    int total_kmers = 1 << (2 * kmer_length);
    float tail = tail_factor[batch_item];
    int sortlist_length = 1;
    for (int k = 5 * beamlist_length - 1; k > 0; k >>= 1) { // Find minimum length for sorting expanded beam list
        sortlist_length <<= 1;
    }
    int x_factor = sortlist_length;

    // Position buffers appropriately for current batch item
    nn_prior += total_kmers * block_length * batch_item;
    output += target_kmer_length * batch_item;
    duration_probability += duration_length * batch_item;

    fwd_primer += primer_length * batch_item;
    bck_primer += primer_length * batch_item;
    offset += cw_length * batch_item;

    current_id += beamlist_length * batch_item;
    current_x_id += x_factor * batch_item;
    parent_id += beamlist_length * batch_item;
    parent_x_id += x_factor * batch_item;
    beamlist_kmer += beamlist_length * block_length * batch_item;
    beamlist_x_kmer += x_factor * batch_item;
    beamlist_duration += beamlist_length * duration_length * batch_item;
    beamlist_x_duration += x_factor * duration_length * batch_item;
    beamlist_score += beamlist_length * batch_item;
    beamlist_x_score += x_factor * batch_item;

    traceback += beamlist_length * block_length * batch_item;
    traceback_x += x_factor * batch_item;

    merge_id += x_factor * batch_item;
    list_pos += x_factor * batch_item;

    kmer_seq_len += beamlist_length * batch_item;
    kmer_seq_len_x += x_factor * batch_item;

    // Temporary storage
    float log_prob;
    int init_primer_kmer = 0;
    for(int i = 0; i < kmer_length; i++){
        init_primer_kmer <<= 2;
        init_primer_kmer += fwd_primer[kmer_length - i - 1];//primer[i];
    }

    if (threadIdx.x == 0) {
        codeword_score[batch_item] = -flt_large;
        num_scores[batch_item] = 0;
        for (int ni = 0; ni < target_kmer_length; ni++) {
            output[ni] = -1;
        }
    }
    __syncthreads();

    // Compute forward step
    for (int n = 0; n < block_length; n++) {

        if (threadIdx.x == 0) {
            best_score = codeword_score[batch_item];
            best_idx = -1;
        }
        __syncthreads();

        if (n == 0) { // Initialize beams
            for (int t = threadIdx.x; t < x_factor; t += blockDim.x) {
                parent_x_id[t] = t; // Makes the parents of first generation unique
                current_x_id[t] = t + x_factor; // Must not overlap with parents
                traceback_x[t] = 0; // Initialize

                beamlist_x_score[t] = (t == init_primer_kmer) ? logf(nn_prior[t + n * total_kmers]) : -flt_large;
                beamlist_x_kmer[t] = t;

                kmer_seq_len_x[t] = (t == init_primer_kmer) ? 1 : 0;

                for (int d = 0; d < duration_length; d++) {
                    beamlist_x_duration[t + d * x_factor] = beamlist_x_score[t] + logf(1 / (float)duration_length);
                }
            }
        }
        else { // Regular beam expansion
            // Initialize buffers used for sorting
            for (int t = threadIdx.x; t < sortlist_length; t += blockDim.x) {
                beamlist_x_score[t] = -flt_large; // Make sure unused entries end up last
                merge_id[t] = -1; // Make sure unused entries end up last
            }

            // create child beams
            for (int t = threadIdx.x; t < beamlist_length; t += blockDim.x) {
                float dur_sum;

                //  ========================= Continue parent without expanding ================================
                current_x_id[t] = current_id[t];
                parent_x_id[t] = parent_id[t];

                int kp = beamlist_kmer[t + (n - 1) * beamlist_length]; // Parent (non-expanded) kmer
                beamlist_x_kmer[t] = kp;
                dur_sum = -flt_large;

                float obs = logf(nn_prior[kp + n * total_kmers]);
                for (int d = 0; d < duration_length - 2; d++) {
                    log_prob = obs + beamlist_duration[t + (d + 1) * beamlist_length];
                    beamlist_x_duration[t + d * x_factor] = log_prob;
                    dur_sum = lse(dur_sum, log_prob); // dur_sum accumulates total probability of durations in [1, duration_length - 2].
                    num_scores[batch_item] += 1;
                }

                // for penultimate duration
                log_prob = obs + logf(1 - tail) + beamlist_duration[t + (duration_length - 1) * beamlist_length];
                beamlist_x_duration[t + (duration_length - 2) * x_factor] = log_prob;
                num_scores[batch_item] += 1;
                // for final duration
                dur_sum = lse(dur_sum, log_prob);
                log_prob = obs + logf(tail) + beamlist_duration[t + (duration_length - 1) * beamlist_length];
                beamlist_x_duration[t + (duration_length - 1) * x_factor] = log_prob;
                num_scores[batch_item] += 1;
                // what now
                dur_sum = lse(dur_sum, log_prob);
                beamlist_x_score[t] = dur_sum; // sums up all duration contributions (i.e., likelihood of beam surviving the next step)

                merge_id[t] = (parent_x_id[t] << 2) + (kp >> (2 * (kmer_length - 1))); // Unique ID for merge decision
                traceback_x[t] = t;

                kmer_seq_len_x[t] = kmer_seq_len[t]; // length of sequence hypothesized by this beam

                // =========================== Expand all children ===============================================
                for (int b = 0; b < 4; b++) {
                    int kt = kp + b * total_kmers; // K-mer transion
                    int kc = kt >> 2; // Child k-mer
                    int tt = t + (b + 1) * beamlist_length; // Place in expanded list
                    obs = logf(nn_prior[kc + n * total_kmers]);
                    current_x_id[tt] = tt + (n + 1) * x_factor; // New unique ID for beam
                    parent_x_id[tt] = current_id[t];
                    beamlist_x_kmer[tt] = kc;
                    dur_sum = -flt_large;

                    kmer_seq_len_x[tt] = (kmer_seq_len[t] > 0) ? (kmer_seq_len[t] + 1) : 0;

                    // CASE 1: The next base to be extended is still part of the primer
                    if(kmer_seq_len[t] > 0 && kmer_seq_len[t] < (primer_length - kmer_length + 1) && b == fwd_primer[kmer_seq_len[t] + kmer_length - 1]){
                        merge_id[tt] = (parent_x_id[tt] << 2) + b; // Unique ID for merge decision

                        // added condition
                        for (int d = 0; d < duration_length; d++) {
                            log_prob = obs + logf(transition_probability[kt]) + beamlist_duration[t + 0 * beamlist_length] + logf(duration_probability[d]);
                            beamlist_x_duration[tt + d * x_factor] = log_prob;
                            dur_sum = lse(dur_sum, log_prob);
                            num_scores[batch_item] += 1;
                        }
                    }
                        // CASE 2: Payload region (marker and non-marker regions, need to account for offset)
                    else if(kmer_seq_len[t] >= (primer_length - kmer_length + 1) && kmer_seq_len[t] <= (primer_length + cw_length - kmer_length)){

                        int cw_idx = (kmer_seq_len[t] - (primer_length - kmer_length + 1)) % codeblock_length;

                        // transition is allowed in non-marker region for any base
                        // in marker region, base must equal the corresponding base in the marker
                        bool edge = (cw_idx < n_marker_block);

                        if(!edge){// i.e., cw_idx >= n_marker_block
                            int b_cw = (b + 4 - offset[kmer_seq_len[t] - (primer_length - kmer_length + 1)]) % 4;
                            edge = (b_cw == marker[cw_idx - n_marker_block]);
                        }

                        if(edge) {
                            merge_id[tt] = (parent_x_id[tt] << 2) + b; // Unique ID for merge decision
                            for (int d = 0; d < duration_length; d++) {
                                log_prob = obs + logf(transition_probability[kt]) +
                                           beamlist_duration[t + 0 * beamlist_length] + logf(duration_probability[d]);
                                beamlist_x_duration[tt + d * x_factor] = log_prob;
                                dur_sum = lse(dur_sum, log_prob);
                                num_scores[batch_item] += 1;
                            }
                        }
                    }
                        // CASE 4: terminate with backward primer
                    else if(kmer_seq_len[t] > (primer_length + cw_length - kmer_length) && kmer_seq_len[t] <= (2 * primer_length + cw_length - kmer_length) && b == bck_primer[kmer_seq_len[t] - (primer_length + cw_length - kmer_length) - 1]){
                        merge_id[tt] = (parent_x_id[tt] << 2) + b; // Unique ID for merge decision
                        for (int d = 0; d < duration_length; d++) {
                            log_prob = obs + logf(transition_probability[kt]) + beamlist_duration[t + 0 * beamlist_length] + logf(duration_probability[d]);
                            beamlist_x_duration[tt + d * x_factor] = log_prob;
                            dur_sum = lse(dur_sum, log_prob);
                            num_scores[batch_item] += 1;
                        }
                    }

                    beamlist_x_score[tt] = dur_sum;
                    traceback_x[tt] = t - beamlist_length; // Negative index for new base
                }
            }

            // Merge
            sort(merge_id, list_pos, sortlist_length);
            for (int t = threadIdx.x; t < (4 + 1) * beamlist_length; t += blockDim.x) {
                if (merge_id[t] == merge_id[t + 1] && merge_id[t] != -1) { // Found two elements to merge

                    // parent id and k-mer are already the same
                    int t1 = list_pos[t];
                    int t2 = list_pos[t + 1];

                    if ((parent_x_id[t1] != parent_x_id[t2]) | (beamlist_x_kmer[t1] != beamlist_x_kmer[t2])) {
                        printf("Found an error in the code (batch_id=%d, n=%d, t1=%d, t2=%d, t=%d)!\n",blockIdx.x,n,t1,t2,t);
                        printf("  parent_x_id[t1] = %d)!\n", parent_x_id[t1]);
                        printf("  parent_x_id[t2] = %d)!\n", parent_x_id[t2]);
                        printf("  beamlist_x_kmer[t1] = %d)!\n", beamlist_x_kmer[t1]);
                        printf("  beamlist_x_kmer[t2] = %d)!\n", beamlist_x_kmer[t2]);
                        printf("  merge_id[t] = %d)!\n", merge_id[t]);
                        printf("  merge_id[t + 1] = %d)!\n", merge_id[t + 1]);
                        printf("  kmer_seq_len_x[t1] = %d)!\n", kmer_seq_len_x[t1]);
                        printf("  kmer_seq_len_x[t2] = %d)!\n", kmer_seq_len_x[t2]);
                    }

                    // sum up scores
                    for (int d = 0; d < duration_length; d++) {
                        beamlist_x_duration[t1 + d * x_factor] = lse(beamlist_x_duration[t1 + d * x_factor], beamlist_x_duration[t2 + d * x_factor]);
                    }
                    if (beamlist_x_score[t2] > beamlist_score[t1]) {
                        traceback_x[t1] = traceback_x[t2]; // Keep the highest scoring path in traceback
                    }
                    beamlist_x_score[t1] = lse(beamlist_x_score[t1], beamlist_x_score[t2]);
                    if (current_x_id[t1] > current_x_id[t2]) current_x_id[t1] = current_x_id[t2]; // Always keep the lower id

                    beamlist_x_score[t2] = -flt_large; // Null out left over beam
                }

            }

        }

        // Sort beam list to allow for pruning for the beamlist_length best beams
        sort(beamlist_x_score, list_pos, sortlist_length);

        // pruning
        for (int t = threadIdx.x; t < beamlist_length; t += blockDim.x) {
            int tt = list_pos[t];
            current_id[t] = current_x_id[tt];
            parent_id[t] = parent_x_id[tt];
            kmer_seq_len[t] = kmer_seq_len_x[tt];

            for (int d = 0; d < duration_length; d++) {
                beamlist_duration[t + d * beamlist_length] = beamlist_x_duration[tt + d * x_factor];
            }

            beamlist_score[t] = beamlist_x_score[t]; // Not tt because this list is allready sorted
            beamlist_kmer[t + n * beamlist_length] = beamlist_x_kmer[tt];
            traceback[t + n * beamlist_length] = traceback_x[tt];

        }

        __syncthreads();

        // find best score among valid candidates
        if(threadIdx.x == 0){
            for (int t = 0; t < beamlist_length; t++) {
                if(beamlist_score[t] < best_score)
                    break;
                else if(kmer_seq_len[t] == target_kmer_length && best_score < beamlist_score[t]){
                    best_score = beamlist_score[t];
                    best_idx = t;
                    break;
                }
            }
        }

        __syncthreads();

        // thread 0 will update final output
        if(threadIdx.x == 0 && best_idx >= 0 && best_score > codeword_score[batch_item]){

            //  update score
            codeword_score[batch_item] = best_score;

            // update output
            int ti = best_idx;
            int len = 0;
            for(int ni = n; ni >= 0; ni--){
                int tn = traceback[ti + ni * beamlist_length];
                if(tn < 0){
                    output[len++] = beamlist_kmer[ti + ni * beamlist_length]; // Return kmers
                    ti = tn + beamlist_length; // Restore index
                }
                else    ti = tn;
            }
            output[len++] = init_primer_kmer;
            // pad with stop symbols
            for (int ni = len; ni < target_kmer_length; ni++) {
                output[ni] = -1;
            }
            // reverse sequence
            for (int ni = 0; ni < (len >> 1); ni++) {
                int32_t tmp = output[ni];
                output[ni] = output[len - ni - 1];
                output[len - ni - 1] = tmp;
            }

        }

        // Synchronize after pruning
        __syncthreads();
    }

    __syncthreads();
}



__global__
void dnaseq_beam_decoder_conv_marker_kernel(const float* __restrict__ nn_prior, int32_t* __restrict__ output,
                                            float* __restrict__ codeword_score, uint64_t* __restrict__ num_scores, float* __restrict__ duration_probability,
                                            const float* __restrict__ tail_factor, const float* __restrict__ transition_probability,
                                            const int32_t* fwd_primer, const int32_t* bck_primer, const int primer_length, const int32_t* offset, const int cw_length,
                                            const int* n_block, int marker_length, const int32_t* marker,
                                            int32_t* __restrict__ current_id, int32_t* __restrict__ current_x_id, int32_t* __restrict__ parent_id, int32_t* __restrict__ parent_x_id,
                                            int32_t* __restrict__ kmer_seq_len, int32_t* __restrict__ kmer_seq_len_x,
                                            uint32_t* __restrict__ syndrome_state, uint32_t* __restrict__ syndrome_state_x,
                                            const int32_t* params, const int32_t* num_inputs,
                                            const uint32_t* allowedEdges, const uint32_t* term_cs, const uint8_t* term_inp, const uint32_t* term_ns, const int32_t* term_offsets,
                                            int32_t* __restrict__ beamlist_kmer, int32_t* __restrict__ beamlist_x_kmer,
                                            float* __restrict__ beamlist_duration, float* __restrict__ beamlist_x_duration, float* __restrict__ beamlist_score, float* __restrict__ beamlist_x_score,
                                            int64_t* __restrict__ merge_id, int32_t* __restrict__ list_pos,
                                            int32_t* __restrict__ traceback, int32_t* __restrict__ traceback_x,
                                            int block_length, int kmer_length, int beamlist_length, int batch_size, int duration_length) {

    __shared__ int ind_to_conv_tree_map[512]; // length of this array should exceed length of payload
    __shared__ float best_score;
    __shared__ int best_idx;


    // Constants
    int c = params[0];
    int total_states = params[1];
    int num_term_code_symbols = params[2];
    int k_marker_block = n_block[0];
    int target_kmer_length = cw_length + 2 * primer_length - kmer_length + 1;
    int marker_block_length = k_marker_block + marker_length;

    int batch_item = blockIdx.x;
    int total_kmers = 1 << (2 * kmer_length);
    float tail = tail_factor[batch_item];
    int sortlist_length = 1;
    for (int k = 5 * beamlist_length - 1; k > 0; k >>= 1) { // Find minimum length for sorting expanded beam list
        sortlist_length <<= 1;
    }
    int x_factor = sortlist_length;

    // Position buffers appropriately for current batch item
    nn_prior += total_kmers * block_length * batch_item;
    output += target_kmer_length * batch_item;
    duration_probability += duration_length * batch_item;

    fwd_primer += primer_length * batch_item;
    bck_primer += primer_length * batch_item;
    offset += cw_length * batch_item;

    current_id += beamlist_length * batch_item;
    current_x_id += x_factor * batch_item;
    parent_id += beamlist_length * batch_item;
    parent_x_id += x_factor * batch_item;
    beamlist_kmer += beamlist_length * block_length * batch_item;
    beamlist_x_kmer += x_factor * batch_item;
    beamlist_duration += beamlist_length * duration_length * batch_item;
    beamlist_x_duration += x_factor * duration_length * batch_item;
    beamlist_score += beamlist_length * batch_item;
    beamlist_x_score += x_factor * batch_item;

    traceback += beamlist_length * block_length * batch_item;
    traceback_x += x_factor * batch_item;

    merge_id += x_factor * batch_item;
    list_pos += x_factor * batch_item;

    kmer_seq_len += beamlist_length * batch_item;
    kmer_seq_len_x += x_factor * batch_item;
    syndrome_state += beamlist_length * batch_item;
    syndrome_state_x += x_factor * batch_item;

    // Temporary storage
    float log_prob;

    // assign ind_to_conv_tree_map
    // Since the payload 'cw' is formed by taking a codeword of a convolutional code 'cw1',
    // and inserting after every k_marker_block symbols in cw1, a marker of length marker_length,
    // the array ind_to_conv_tree_map specifies which index of cw, corresponds to which index of cw1,
    // (if the index is part of the non-marker part of cw).
    int xx = 0;
    for(int ii = 0; ii < cw_length; ii++, xx++){
        if((ii % marker_block_length) >= k_marker_block) xx--;
        ind_to_conv_tree_map[ii] = xx;
    }
    // length of codeword without marker symbols
    int conv_cw_length = xx;

    int init_primer_kmer = 0;
    for(int i = 0; i < kmer_length; i++){
        init_primer_kmer <<= 2;
        init_primer_kmer += fwd_primer[kmer_length - i - 1];//primer[i];
    }

    if(threadIdx.x == 0) {
        //printf("conv cw length: %d, k_marker: %d, marker_length: %d", conv_cw_length, k_marker_block, marker_length);
        for (int ni = 0; ni < target_kmer_length; ni++) {
            output[ni] = -1;
        }
        codeword_score[batch_item] = -flt_large;
        num_scores[batch_item] = 0;
    }
    __syncthreads();

    // Compute forward step
    for (int n = 0; n < block_length; n++) {

        if (threadIdx.x == 0) {
            best_score = codeword_score[batch_item];
            best_idx = -1;
        }
        __syncthreads();

        if (n == 0) { // Initialize beams
            for (int t = threadIdx.x; t < x_factor; t += blockDim.x) {
                parent_x_id[t] = t; // Makes the parents of first generation unique
                current_x_id[t] = t + x_factor; // Must not overlap with parents
                traceback_x[t] = 0; // Initialize

                if(t == 0){
                    beamlist_x_score[t] = logf(nn_prior[init_primer_kmer + n * total_kmers]);
                    beamlist_x_kmer[t] = init_primer_kmer;
                    kmer_seq_len_x[t] = 1;
                    syndrome_state_x[t] = 0;

                    for (int d = 0; d < duration_length; d++) {
                        beamlist_x_duration[t + d * x_factor] = beamlist_x_score[t] + logf(duration_probability[d]); // changed from uniform
                    }
                }
                else{
                    beamlist_x_score[t] = -flt_large;
                    beamlist_x_kmer[t] = 0;
                    kmer_seq_len_x[t] = 0;
                    syndrome_state_x[t] = -1;
                    for (int d = 0; d < duration_length; d++) {
                        beamlist_x_duration[t + d * x_factor] = -flt_large;
                    }
                }
            }
        }
        else { // Regular beam expansion
            // Initialize buffers used for sorting
            for (int t = threadIdx.x; t < x_factor; t += blockDim.x) {
                beamlist_x_score[t] = -flt_large; // Make sure unused entries end up last
                merge_id[t] = -1; // Make sure unused entries end up last
                kmer_seq_len_x[t] = 0;
                syndrome_state_x[t] = -1;
            }

            // create child beams
            for (int t = threadIdx.x; t < beamlist_length; t += blockDim.x) {
                float dur_sum;

                //  ========================= Continue parent without expanding ================================
                current_x_id[t] = current_id[t];
                parent_x_id[t] = parent_id[t];

                int kp = beamlist_kmer[t + (n - 1) * beamlist_length]; // Parent (non-expanded) kmer
                beamlist_x_kmer[t] = kp;
                dur_sum = -flt_large;

                float obs = logf(nn_prior[kp + n * total_kmers]);
                for (int d = 0; d < duration_length - 2; d++) {
                    log_prob = obs + beamlist_duration[t + (d + 1) * beamlist_length];
                    beamlist_x_duration[t + d * x_factor] = log_prob;
                    dur_sum = lse(dur_sum, log_prob); // dur_sum accumulates total probability of durations in [1, duration_length - 2].
                    num_scores[batch_item] += 1;
                }

                // for penultimate duration
                log_prob = obs + logf(1 - tail) + beamlist_duration[t + (duration_length - 1) * beamlist_length];
                beamlist_x_duration[t + (duration_length - 2) * x_factor] = log_prob;
                num_scores[batch_item] += 1;
                
                // for final duration
                dur_sum = lse(dur_sum, log_prob);
                log_prob = obs + logf(tail) + beamlist_duration[t + (duration_length - 1) * beamlist_length];
                beamlist_x_duration[t + (duration_length - 1) * x_factor] = log_prob;
                num_scores[batch_item] += 1;
                
                // what now
                dur_sum = lse(dur_sum, log_prob);
                beamlist_x_score[t] = dur_sum; // sums up all duration contributions (i.e., likelihood of beam surviving the next step)

                merge_id[t] = (parent_x_id[t] << 2) + (kp >> (2 * (kmer_length - 1))); // Unique ID for merge
                //merge_id[t] += ((int64_t) syndrome_state[t] << (25 + 8));

                traceback_x[t] = t;

                kmer_seq_len_x[t] = kmer_seq_len[t]; // length of sequence hypothesized by this beam
                syndrome_state_x[t] = syndrome_state[t];

                // =========================== Expand all children ===============================================
                for (int b = 0; b < 4; b++) {
                    int kt = kp + b * total_kmers; // K-mer transion
                    int kc = kt >> 2; // Child k-mer
                    int tt = t + (b + 1) * beamlist_length; // Place in expanded list
                    obs = logf(nn_prior[kc + n * total_kmers]);
                    current_x_id[tt] = tt + (n + 1) * x_factor; // New unique ID for beam
                    parent_x_id[tt] = current_id[t];
                    beamlist_x_kmer[tt] = kc;
                    dur_sum = -flt_large;
                    //merge_id[tt] = (parent_x_id[tt] << 2) + b; // Unique ID for merge decision
                    kmer_seq_len_x[tt] = (kmer_seq_len[t] > 0) ? (kmer_seq_len[t] + 1) : 0;

                    if(kmer_seq_len[t] == 0){ // ignore, do nothing

                    }
                    // CASE 1: The next base to be extended is still part of the fwd primer
                    else if(kmer_seq_len[t] > 0 && kmer_seq_len[t] < (primer_length - kmer_length + 1) && b == fwd_primer[kmer_seq_len[t] + kmer_length - 1]){
                        syndrome_state_x[tt] = 0;

                        merge_id[tt] = (parent_x_id[tt] << 2) + b; // Unique ID for merge decision
                        //merge_id[tt] += ((int64_t)kmer_seq_len_x[tt] << 25) + ((int64_t)syndrome_state_x[tt] << (25 + 8));

                        // added condition
                        for (int d = 0; d < duration_length; d++) { // removed transition probability
                            log_prob = obs + beamlist_duration[t + 0 * beamlist_length] + logf(duration_probability[d]);
                            beamlist_x_duration[tt + d * x_factor] = log_prob;
                            dur_sum = lse(dur_sum, log_prob);
                            num_scores[batch_item] += 1;
                        }
                    }
                    // CASE 2: next base is part of payload
                    else if(kmer_seq_len[t] >= (primer_length - kmer_length + 1) &&
                            kmer_seq_len[t] < (primer_length + cw_length - kmer_length + 1)){

                        int cw_idx = kmer_seq_len[t] - (primer_length - kmer_length + 1);
                        bool marker_region = ((cw_idx % marker_block_length) >= k_marker_block);
                        if(cw_idx == 0) assert(syndrome_state[t] == 0);

                        // next base is in marker region
                        if(marker_region){
                            int b_cw = (b + 4 - offset[cw_idx]) % 4;
                            syndrome_state_x[tt] = syndrome_state[t]; // carry forward the syndrome state (DO NOT ASSIGN 0)

                            if(b_cw == marker[(cw_idx % marker_block_length) - k_marker_block]) {

                                merge_id[tt] = (parent_x_id[tt] << 2) + b; // Unique ID for merge decision
                                //merge_id[tt] +=((int64_t)kmer_seq_len_x[tt] << 25) + ((int64_t)syndrome_state_x[tt] << (25 + 8));

                                //printf("marker region: cw_idx: %d, syndrome_state: %u, b_cw: %d, ns: %u\n", cw_idx, syndrome_state[t], b_cw, syndrome_state_x[tt]);
                                for (int d = 0; d < duration_length; d++) { // removed transition probability
                                    log_prob = obs + beamlist_duration[t + 0 * beamlist_length] + logf(duration_probability[d]);
                                    beamlist_x_duration[tt + d * x_factor] = log_prob;
                                    dur_sum = lse(dur_sum, log_prob);
                                    num_scores[batch_item] += 1;
                                }
                            }
                        }
                        else{ // next base is in convolutional code region
                            int ind_map_cw = ind_to_conv_tree_map[cw_idx];
                            if(ind_map_cw < conv_cw_length - num_term_code_symbols){ // next base in non-terminating part of trellis [INCORPORATE OFFSET]
                                int dec_tree_level = ind_map_cw % c;
                                int b_cw = (b + 4 - offset[cw_idx]) % 4;
                                int index = dec_tree_level * total_states * 8 + syndrome_state[t] * 8 + b_cw * 2;
                                uint32_t has_edge = allowedEdges[index];

                                if(has_edge == 1){
                                    // update syndrome state
                                    syndrome_state_x[tt] = allowedEdges[index + 1];

                                    merge_id[tt] = ((int64_t)parent_x_id[tt] << 2) + b;

                                    for (int d = 0; d < duration_length; d++) {
                                        log_prob = obs + logf(1/(float)num_inputs[dec_tree_level]) + beamlist_duration[t + 0 * beamlist_length] + logf(duration_probability[d]);
                                        beamlist_x_duration[tt + d * x_factor] = log_prob;
                                        dur_sum = lse(dur_sum, log_prob);
                                        num_scores[batch_item] += 1;
                                    }
                                }
                            }
                            else{ // terminating part of trellis [INCORPORATE OFFSET]
                                int dec_tree_level = ind_map_cw - (conv_cw_length - num_term_code_symbols);
                                // locate that entry in range term_offsets[dec_tree_level] and term_offsets[dec_tree_level + 1] - 1, in the array term_cs, that equals syndrome_state[t]
                                int left = term_offsets[dec_tree_level], right = term_offsets[dec_tree_level + 1] - 1;
                                int cs_index = -1;

                                while (left <= right) {
                                    int mid = left + (right - left) / 2;
                                    if (term_cs[mid] == syndrome_state[t]) {
                                        cs_index = mid;
                                        break;
                                    }
                                    if (term_cs[mid] < syndrome_state[t]) left = mid + 1;
                                    else right = mid - 1;
                                }

                                assert(cs_index != -1);
                                int b_cw = (b + 4 - offset[cw_idx]) % 4;

                                if(term_inp[cs_index] == b_cw){
                                    // update syndrome state
                                    syndrome_state_x[tt] = term_ns[cs_index];

                                    merge_id[tt] = ((int64_t)parent_x_id[tt] << 2) + b;

                                    for (int d = 0; d < duration_length; d++) { // removed transition probability
                                        log_prob = obs + beamlist_duration[t + 0 * beamlist_length] + logf(duration_probability[d]);
                                        beamlist_x_duration[tt + d * x_factor] = log_prob;
                                        dur_sum = lse(dur_sum, log_prob);
                                        num_scores[batch_item] += 1;
                                    }
                                }
                            }
                        }
                    }
                    // CASE 3: next base is part of backward primer
                    else if(kmer_seq_len[t] >= (primer_length + cw_length - kmer_length + 1) &&
                            kmer_seq_len[t] < (2 * primer_length + cw_length - kmer_length + 1) &&
                            b == bck_primer[kmer_seq_len[t] - (primer_length + cw_length - kmer_length + 1)]){
                        syndrome_state_x[tt] = 0; // carry forward the syndrome state

                        merge_id[tt] = ((int64_t)parent_x_id[tt] << 2) + b;

                        for (int d = 0; d < duration_length; d++) { // removed transition probability
                            log_prob = obs + beamlist_duration[t + 0 * beamlist_length] +
                                       logf(duration_probability[d]);
                            beamlist_x_duration[tt + d * x_factor] = log_prob;
                            dur_sum = lse(dur_sum, log_prob);
                            num_scores[batch_item] += 1;
                        }
                    }
                    beamlist_x_score[tt] = dur_sum;
                    traceback_x[tt] = t - beamlist_length; // Negative index for new base
                }
            }

            // Merge
            sort(merge_id, list_pos, sortlist_length);
            for (int t = threadIdx.x; t < (4 + 1) * beamlist_length; t += blockDim.x) {
                if (merge_id[t] == merge_id[t + 1]) { // Found two elements to merge

                    // parent id and k-mer are already the same
                    int t1 = list_pos[t];
                    int t2 = list_pos[t + 1];

                    if (merge_id[t] != -1 && ((parent_x_id[t1] != parent_x_id[t2]) | (beamlist_x_kmer[t1] != beamlist_x_kmer[t2]) | (kmer_seq_len_x[t1] != kmer_seq_len_x[t2]) | (syndrome_state_x[t1] != syndrome_state_x[t2]))) {
                        printf("Found an error in the code (batch_id=%d, n=%d, t1=%d, t2=%d, t=%d)!\n",blockIdx.x,n,t1,t2,t);
                        printf("  parent_x_id[t1] = %d)!\n", parent_x_id[t1]);
                        printf("  parent_x_id[t2] = %d)!\n", parent_x_id[t2]);
                        printf("  beamlist_x_kmer[t1] = %d)!\n", beamlist_x_kmer[t1]);
                        printf("  beamlist_x_kmer[t2] = %d)!\n", beamlist_x_kmer[t2]);
                        printf("  merge_id[t] = %d)!\n", merge_id[t]);
                        printf("  merge_id[t + 1] = %d)!\n", merge_id[t + 1]);
                        printf("  syndrome_state_x[t1] = %d)!\n", syndrome_state_x[t1]);
                        printf("  syndrome_state_x[t2] = %d)!\n", syndrome_state_x[t2]);
                        printf("  kmer_seq_len_x[t1] = %d)!\n", kmer_seq_len_x[t1]);
                        printf("  kmer_seq_len_x[t2] = %d)!\n", kmer_seq_len_x[t2]);
                    }
                    /*for (int d = 0; d < duration_length; d++) {
                        beamlist_x_duration[t1 + d * x_factor] = lse(beamlist_x_duration[t1 + d * x_factor], beamlist_x_duration[t2 + d * x_factor]);
                    }
                    if (beamlist_x_score[t2] > beamlist_score[t1]) {
                        traceback_x[t1] = traceback_x[t2]; // Keep the highest scoring path in traceback
                    }
                    beamlist_x_score[t1] = lse(beamlist_x_score[t1], beamlist_x_score[t2]);*/
                    // ==================== two kinds of merging depending on syndrome states ========================
                    // sum up scores if same syndrome state, else take max
                    if(syndrome_state_x[t1] == syndrome_state_x[t2] && kmer_seq_len_x[t1] == kmer_seq_len_x[t2]){
                        for (int d = 0; d < duration_length; d++) {
                            beamlist_x_duration[t1 + d * x_factor] = lse(beamlist_x_duration[t1 + d * x_factor], beamlist_x_duration[t2 + d * x_factor]);
                        }
                        if (beamlist_x_score[t2] > beamlist_score[t1]) {
                            traceback_x[t1] = traceback_x[t2]; // Keep the highest scoring path in traceback
                        }
                        beamlist_x_score[t1] = lse(beamlist_x_score[t1], beamlist_x_score[t2]);
                        if (current_x_id[t1] > current_x_id[t2]) current_x_id[t1] = current_x_id[t2]; // Always keep the lower id
                    }
                    else{
                        if(beamlist_x_score[t1] < beamlist_x_score[t2]){
                            syndrome_state_x[t1] = syndrome_state_x[t2];
                            kmer_seq_len_x[t1] = kmer_seq_len_x[t2];
                            for (int d = 0; d < duration_length; d++) {
                                beamlist_x_duration[t1 + d * x_factor] = beamlist_x_duration[t2 + d * x_factor];
                            }
                            beamlist_x_score[t1] = beamlist_x_score[t2];
                            current_x_id[t1] = current_x_id[t2];
                            traceback_x[t1] = traceback_x[t2];
                        }
                    }
                    beamlist_x_score[t2] = -flt_large; // Null out left over beam
                    if (current_x_id[t1] > current_x_id[t2]) current_x_id[t1] = current_x_id[t2]; // Always keep the lower id
                    // ================================================================================================
                }

            }

        }

        // Sort beam list to allow for pruning for the beamlist_length best beams
        sort(beamlist_x_score, list_pos, x_factor);

        // pruning: keep top beamlist-length beams
        for (int t = threadIdx.x; t < beamlist_length; t += blockDim.x) {
            int tt = list_pos[t];
            current_id[t] = current_x_id[tt];
            parent_id[t] = parent_x_id[tt];
            kmer_seq_len[t] = kmer_seq_len_x[tt];
            syndrome_state[t] = syndrome_state_x[tt];

            for (int d = 0; d < duration_length; d++) {
                beamlist_duration[t + d * beamlist_length] = beamlist_x_duration[tt + d * x_factor];
            }

            beamlist_score[t] = beamlist_x_score[t]; // Not tt because this list is already sorted
            beamlist_kmer[t + n * beamlist_length] = beamlist_x_kmer[tt];
            traceback[t + n * beamlist_length] = traceback_x[tt];

        }

       __syncthreads(); // synchronize aftre pruning
       // find best score among valid candidates
       if(threadIdx.x == 0){
           for (int t = 0; t < beamlist_length; t++) {
               if(beamlist_score[t] < best_score)
                   break;
               else if(kmer_seq_len[t] == target_kmer_length && best_score < beamlist_score[t]){
                   best_score = beamlist_score[t];
                   best_idx = t;
                   break;
               }
           }
       }
        __syncthreads();

        // thread 0 will update final output
        if(threadIdx.x == 0 && best_idx >= 0 && best_score > codeword_score[batch_item]){

            // update score
            codeword_score[batch_item] = best_score;

            // update output
            int ti = best_idx;
            int len = 0;
            for(int ni = n; ni >= 0; ni--){
                int tn = traceback[ti + ni * beamlist_length];
                if(tn < 0){
                    output[len++] = beamlist_kmer[ti + ni * beamlist_length]; // Return kmers
                    ti = tn + beamlist_length; // Restore index
                }
                else    ti = tn;
            }
            output[len++] = init_primer_kmer;
            // pad with stop symbols
            for (int ni = len; ni < target_kmer_length; ni++) {
                output[ni] = -1;
            }
            // reverse sequence
            for (int ni = 0; ni < (len >> 1); ni++) {
                int32_t tmp = output[ni];
                output[ni] = output[len - ni - 1];
                output[len - ni - 1] = tmp;
            }
        }

        // Synchronize
        __syncthreads();
    }

    __syncthreads();
}


__global__
void dnaseq_beam_decoder_base_kernel(const float* __restrict__ nn_prior, int32_t* __restrict__ output,
                                     float* __restrict__ codeword_score,  uint64_t* __restrict__ num_scores, float* __restrict__ duration_probability,
                                     const float* __restrict__ tail_factor, const float* __restrict__ transition_probability,
                                     const int32_t* fwd_primer, const int32_t* bck_primer, const int primer_length, const int32_t* offset, const int cw_length,
                                     int32_t* __restrict__ current_id, int32_t* __restrict__ current_x_id, int32_t* __restrict__ parent_id, int32_t* __restrict__ parent_x_id,
                                     int32_t* __restrict__ kmer_seq_len, int32_t* __restrict__ kmer_seq_len_x,
                                     int32_t* __restrict__ beamlist_kmer, int32_t* __restrict__ beamlist_x_kmer,
                                     float* __restrict__ beamlist_duration, float* __restrict__ beamlist_x_duration, float* __restrict__ beamlist_score, float* __restrict__ beamlist_x_score,
                                     int32_t* __restrict__ merge_id, int32_t* __restrict__ list_pos,
                                     int32_t* __restrict__ traceback, int32_t* __restrict__ traceback_x,
                                     int block_length, int kmer_length, int beamlist_length, int batch_size, int duration_length) {

    __shared__ float best_score;
    __shared__ int best_idx;

    // Constant
    int target_kmer_length = cw_length + 2 * primer_length - kmer_length + 1;

    int batch_item = blockIdx.x;
    int total_kmers = 1 << (2 * kmer_length);
    float tail = tail_factor[batch_item];
    int sortlist_length = 1;
    for (int k = 5 * beamlist_length - 1; k > 0; k >>= 1) { // Find minimum length for sorting expanded beam list
        sortlist_length <<= 1;
    }
    int x_factor = sortlist_length;

    // Position buffers appropriately for current batch item
    nn_prior += total_kmers * block_length * batch_item;
    output += target_kmer_length * batch_item;
    duration_probability += duration_length * batch_item;

    fwd_primer += primer_length * batch_item;
    bck_primer += primer_length * batch_item;
    offset += cw_length * batch_item;

    current_id += beamlist_length * batch_item;
    current_x_id += x_factor * batch_item;
    parent_id += beamlist_length * batch_item;
    parent_x_id += x_factor * batch_item;
    beamlist_kmer += beamlist_length * block_length * batch_item;
    beamlist_x_kmer += x_factor * batch_item;
    beamlist_duration += beamlist_length * duration_length * batch_item;
    beamlist_x_duration += x_factor * duration_length * batch_item;
    beamlist_score += beamlist_length * batch_item;
    beamlist_x_score += x_factor * batch_item;

    traceback += beamlist_length * block_length * batch_item;
    traceback_x += x_factor * batch_item;

    merge_id += x_factor * batch_item;
    list_pos += x_factor * batch_item;

    kmer_seq_len += beamlist_length * batch_item;
    kmer_seq_len_x += x_factor * batch_item;

    // Temporary storage
    float log_prob;
    int init_primer_kmer = 0;
    for(int i = 0; i < kmer_length; i++){
        init_primer_kmer <<= 2;
        init_primer_kmer += fwd_primer[kmer_length - i - 1];//primer[i];
    }
    if (threadIdx.x == 0) {
        codeword_score[batch_item] = -flt_large;
        num_scores[batch_item] = 0;
        for (int ni = 0; ni < target_kmer_length; ni++) {
            output[ni] = -1;
        }
    }
    __syncthreads();

    // Compute forward step
    for (int n = 0; n < block_length; n++) {

        if (threadIdx.x == 0) {
            best_score = codeword_score[batch_item];
            best_idx = -1;
        }
        __syncthreads();

        if (n == 0) { // Initialize beams
            for (int t = threadIdx.x; t < x_factor; t += blockDim.x) {
                parent_x_id[t] = t; // Makes the parents of first generation unique
                current_x_id[t] = t + x_factor; // Must not overlap with parents
                traceback_x[t] = 0; // Initialize

                beamlist_x_score[t] = (t == init_primer_kmer) ? logf(nn_prior[t + n * total_kmers]) : -flt_large;
                beamlist_x_kmer[t] = t;

                kmer_seq_len_x[t] = (t == init_primer_kmer) ? 1 : 0;

                for (int d = 0; d < duration_length; d++) {
                    beamlist_x_duration[t + d * x_factor] = beamlist_x_score[t] + logf(1 / (float)duration_length);
                }
            }
        }
        else { // Regular beam expansion
            // Initialize buffers used for sorting
            for (int t = threadIdx.x; t < sortlist_length; t += blockDim.x) {
                beamlist_x_score[t] = -flt_large; // Make sure unused entries end up last
                merge_id[t] = -1; // Make sure unused entries end up last
            }

            // create child beams
            for (int t = threadIdx.x; t < beamlist_length; t += blockDim.x) {
                float dur_sum;

                //  ========================= Continue parent without expanding ================================
                current_x_id[t] = current_id[t];
                parent_x_id[t] = parent_id[t];

                int kp = beamlist_kmer[t + (n - 1) * beamlist_length]; // Parent (non-expanded) kmer
                beamlist_x_kmer[t] = kp;
                dur_sum = -flt_large;

                float obs = logf(nn_prior[kp + n * total_kmers]);
                for (int d = 0; d < duration_length - 2; d++) {
                    log_prob = obs + beamlist_duration[t + (d + 1) * beamlist_length];
                    beamlist_x_duration[t + d * x_factor] = log_prob;
                    dur_sum = lse(dur_sum, log_prob); // dur_sum accumulates total probability of durations in [1, duration_length - 2].
                    num_scores[batch_item] += 1;
                }

                // for penultimate duration
                log_prob = obs + logf(1 - tail) + beamlist_duration[t + (duration_length - 1) * beamlist_length];
                beamlist_x_duration[t + (duration_length - 2) * x_factor] = log_prob;
                num_scores[batch_item] += 1;
                // for final duration
                dur_sum = lse(dur_sum, log_prob);
                log_prob = obs + logf(tail) + beamlist_duration[t + (duration_length - 1) * beamlist_length];
                beamlist_x_duration[t + (duration_length - 1) * x_factor] = log_prob;
                num_scores[batch_item] += 1;
                
                // what now
                dur_sum = lse(dur_sum, log_prob);
                beamlist_x_score[t] = dur_sum; // sums up all duration contributions (i.e., likelihood of beam surviving the next step)

                merge_id[t] = (parent_x_id[t] << 2) + (kp >> (2 * (kmer_length - 1))); // Unique ID for merge decision
                traceback_x[t] = t;

                kmer_seq_len_x[t] = kmer_seq_len[t]; // length of sequence hypothesized by this beam

                // =========================== Expand all children ===============================================
                for (int b = 0; b < 4; b++) {
                    int kt = kp + b * total_kmers; // K-mer transion
                    int kc = kt >> 2; // Child k-mer
                    int tt = t + (b + 1) * beamlist_length; // Place in expanded list
                    obs = logf(nn_prior[kc + n * total_kmers]);
                    current_x_id[tt] = tt + (n + 1) * x_factor; // New unique ID for beam
                    parent_x_id[tt] = current_id[t];
                    beamlist_x_kmer[tt] = kc;
                    dur_sum = -flt_large;

                    kmer_seq_len_x[tt] = (kmer_seq_len[t] > 0) ? (kmer_seq_len[t] + 1) : 0;

                    // CASE 1: The next base to be extended is still part of the primer
                    if(kmer_seq_len[t] > 0 && kmer_seq_len[t] < (primer_length - kmer_length + 1) && b == fwd_primer[kmer_seq_len[t] + kmer_length - 1]){
                        merge_id[tt] = (parent_x_id[tt] << 2) + b; // Unique ID for merge decision

                        // added condition
                        for (int d = 0; d < duration_length; d++) {
                            log_prob = obs + logf(transition_probability[kt]) + beamlist_duration[t + 0 * beamlist_length] + logf(duration_probability[d]);
                            beamlist_x_duration[tt + d * x_factor] = log_prob;
                            dur_sum = lse(dur_sum, log_prob);
                            num_scores[batch_item] += 1;
                        }
                    }
                        // CASE 3: payload
                    else if(kmer_seq_len[t] >= (primer_length - kmer_length + 1) && kmer_seq_len[t] <= (primer_length + cw_length - kmer_length)){
                        merge_id[tt] = (parent_x_id[tt] << 2) + b; // Unique ID for merge decision
                        // added condition
                        for (int d = 0; d < duration_length; d++) {
                            log_prob = obs + logf(transition_probability[kt]) + beamlist_duration[t + 0 * beamlist_length] + logf(duration_probability[d]);
                            beamlist_x_duration[tt + d * x_factor] = log_prob;
                            dur_sum = lse(dur_sum, log_prob);
                            num_scores[batch_item] += 1;
                        }
                    }
                    // CASE 3: terminate with backward primer
                    else if(kmer_seq_len[t] > (primer_length + cw_length - kmer_length) && kmer_seq_len[t] <= (2 * primer_length + cw_length - kmer_length) && b == bck_primer[kmer_seq_len[t] - (primer_length + cw_length - kmer_length) - 1]){
                        merge_id[tt] = (parent_x_id[tt] << 2) + b; // Unique ID for merge decision
                        for (int d = 0; d < duration_length; d++) {
                            log_prob = obs + logf(transition_probability[kt]) + beamlist_duration[t + 0 * beamlist_length] + logf(duration_probability[d]);
                            beamlist_x_duration[tt + d * x_factor] = log_prob;
                            dur_sum = lse(dur_sum, log_prob);
                            num_scores[batch_item] += 1;
                        }
                    }

                    beamlist_x_score[tt] = dur_sum;
                    traceback_x[tt] = t - beamlist_length; // Negative index for new base
                }
            }

            // Merge
            sort(merge_id, list_pos, sortlist_length);
            for (int t = threadIdx.x; t < (4 + 1) * beamlist_length; t += blockDim.x) {
                if (merge_id[t] == merge_id[t + 1] && merge_id[t] != -1) { // Found two elements to merge

                    // parent id and k-mer are already the same
                    int t1 = list_pos[t];
                    int t2 = list_pos[t + 1];

                    if ((parent_x_id[t1] != parent_x_id[t2]) | (beamlist_x_kmer[t1] != beamlist_x_kmer[t2])) {
                        printf("Found an error in the code (batch_id=%d, n=%d, t1=%d, t2=%d, t=%d)!\n",blockIdx.x,n,t1,t2,t);
                        printf("  parent_x_id[t1] = %d)!\n", parent_x_id[t1]);
                        printf("  parent_x_id[t2] = %d)!\n", parent_x_id[t2]);
                        printf("  beamlist_x_kmer[t1] = %d)!\n", beamlist_x_kmer[t1]);
                        printf("  beamlist_x_kmer[t2] = %d)!\n", beamlist_x_kmer[t2]);
                        printf("  merge_id[t] = %d)!\n", merge_id[t]);
                        printf("  merge_id[t + 1] = %d)!\n", merge_id[t + 1]);
                        printf("  kmer_seq_len_x[t1] = %d)!\n", kmer_seq_len_x[t1]);
                        printf("  kmer_seq_len_x[t2] = %d)!\n", kmer_seq_len_x[t2]);
                    }

                    // sum up scores
                    for (int d = 0; d < duration_length; d++) {
                        beamlist_x_duration[t1 + d * x_factor] = lse(beamlist_x_duration[t1 + d * x_factor], beamlist_x_duration[t2 + d * x_factor]);
                    }
                    if (beamlist_x_score[t2] > beamlist_score[t1]) {
                        traceback_x[t1] = traceback_x[t2]; // Keep the highest scoring path in traceback
                    }
                    beamlist_x_score[t1] = lse(beamlist_x_score[t1], beamlist_x_score[t2]);
                    if (current_x_id[t1] > current_x_id[t2]) current_x_id[t1] = current_x_id[t2]; // Always keep the lower id

                    beamlist_x_score[t2] = -flt_large; // Null out left over beam
                }

            }

        }

        // Sort beam list to allow for pruning for the beamlist_length best beams
        sort(beamlist_x_score, list_pos, sortlist_length);

        // pruning
        for (int t = threadIdx.x; t < beamlist_length; t += blockDim.x) {
            int tt = list_pos[t];
            current_id[t] = current_x_id[tt];
            parent_id[t] = parent_x_id[tt];
            kmer_seq_len[t] = kmer_seq_len_x[tt];

            for (int d = 0; d < duration_length; d++) {
                beamlist_duration[t + d * beamlist_length] = beamlist_x_duration[tt + d * x_factor];
            }

            beamlist_score[t] = beamlist_x_score[t]; // Not tt because this list is allready sorted
            beamlist_kmer[t + n * beamlist_length] = beamlist_x_kmer[tt];
            traceback[t + n * beamlist_length] = traceback_x[tt];

        }

        __syncthreads();

        // find best score among valid candidates
        if(threadIdx.x == 0){
            for (int t = 0; t < beamlist_length; t++) {
                if(beamlist_score[t] < best_score)
                    break;
                else if(kmer_seq_len[t] == target_kmer_length && best_score < beamlist_score[t]){
                    best_score = beamlist_score[t];
                    best_idx = t;
                    break;
                }
            }
        }

        __syncthreads();

        // thread 0 will update final output
        if(threadIdx.x == 0 && best_idx >= 0 && best_score > codeword_score[batch_item]){

            //  update score
            codeword_score[batch_item] = best_score;
            //printf("score[%d] = %f\n", batch_item, best_score);
            // update output
            int ti = best_idx;
            int len = 0;
            for(int ni = n; ni >= 0; ni--){
                int tn = traceback[ti + ni * beamlist_length];
                if(tn < 0){
                    output[len++] = beamlist_kmer[ti + ni * beamlist_length]; // Return kmers
                    ti = tn + beamlist_length; // Restore index
                }
                else    ti = tn;
            }
            output[len++] = init_primer_kmer;
            // pad with stop symbols
            for (int ni = len; ni < target_kmer_length; ni++) {
                output[ni] = -1;
            }
            // reverse sequence
            for (int ni = 0; ni < (len >> 1); ni++) {
                int32_t tmp = output[ni];
                output[ni] = output[len - ni - 1];
                output[len - ni - 1] = tmp;
            }
        }
        // Synchronize after pruning
        __syncthreads();
    }
    __syncthreads();
}



__global__
void dnaseq_viterbi_kernel(const float* __restrict__ nn_prior, int32_t* __restrict__ output, const float* __restrict__ duration_probability, const float* __restrict__ tail_factor, const float* __restrict__ transition_probability,
                           float* __restrict__ alpha_buffer, int32_t* __restrict__ traceback,
                           int block_length, int kmer_length, int batch_size, int duration_length) {

    static __shared__ float sdata[max_threads_per_block + 16];
    sdata[threadIdx.x + 16] = -flt_large; // Clear list for bondary free reduction

    // Constants
    int batch_item = blockIdx.x;
    int total_kmers = 1 << (2 * kmer_length);
    int kmer_mask = total_kmers - 1;
    float tail = tail_factor[batch_item];

    // Position bufferes appropriately for current batch item
    nn_prior += total_kmers * block_length * batch_item;
    output += block_length * batch_item;
    alpha_buffer += total_kmers * duration_length * block_length * batch_item;
    traceback += total_kmers * duration_length * block_length * batch_item;
    duration_probability += duration_length * batch_item;

    // Compute forward selection step
    for (int n = 0; n < block_length; n++) {
        float alpha_sum = -flt_large;
        for (int k = threadIdx.x; k < total_kmers; k += blockDim.x) {
            float nn_value = nn_prior[n * total_kmers + k];
            for (int d = 0; d < duration_length; d++) {
                int tpos_best = -1;
                float score_best = -flt_large;
                if (n == 0) {
                    score_best = logf(nn_value);
                }
                else { // n > 0
                    for (int k0 = 0; k0 < 4; k0++) {
                        int kt = (k << 2) + k0; // Transition probability entry
                        int kp = kt & kmer_mask; // Prior kmer
                        int tpos = 0 * total_kmers + kp;
                        float score = alpha_buffer[(n - 1) * total_kmers * duration_length + tpos] + logf(transition_probability[kt]) + logf(duration_probability[d]) + logf(nn_value);
                        if (score > score_best) {
                            score_best = score;
                            tpos_best = tpos;
                        }
                    }
                    if (d < duration_length - 2) {
                        int tpos = (d + 1) * total_kmers + k;
                        float score = alpha_buffer[(n - 1) * total_kmers * duration_length + tpos] + logf(nn_value);
                        if (score > score_best) {
                            score_best = score;
                            tpos_best = tpos;
                        }
                    }
                    if (d == duration_length - 2) {
                        int tpos = (d + 1) * total_kmers + k;
                        float score = alpha_buffer[(n - 1) * total_kmers * duration_length + tpos] + logf(1 - tail) + logf(nn_value);
                        if (score > score_best) {
                            score_best = score;
                            tpos_best = tpos;
                        }
                    }
                    if (d == duration_length - 1) {
                        int tpos = d * total_kmers + k;
                        float score = alpha_buffer[(n - 1) * total_kmers * duration_length + tpos] + logf(tail) + logf(nn_value);
                        if (score > score_best) {
                            score_best = score;
                            tpos_best = tpos;
                        }
                    }
                }
                alpha_buffer[n * total_kmers * duration_length + d * total_kmers + k] = score_best;
                traceback[n * total_kmers * duration_length + d * total_kmers + k] = tpos_best;
                alpha_sum = lse(alpha_sum, score_best);
            }
        }
        // Normalize using shared memory (could provide some stability)
        sdata[threadIdx.x] = alpha_sum;
        listReduce(sdata, threadIdx.x);
        alpha_sum = sdata[0];
        for (int k = threadIdx.x; k < total_kmers; k += blockDim.x) {
            for (int d = 0; d < duration_length; d++) {
                alpha_buffer[n * total_kmers * duration_length + d * total_kmers + k] -= alpha_sum;
            }
        }
    }

    // Find the best path at the end of the trellis
    // Use memory space allocated for first column of alpha and traceback
    int n = block_length - 1;
    for (int k = threadIdx.x; k < total_kmers; k += blockDim.x) {
        float score_best = -flt_large;
        int tpos_best;
        for (int d = 0; d < duration_length; d++) {
            int tpos = d * total_kmers + k;
            float score = alpha_buffer[n * total_kmers * duration_length + tpos];
            if (score > score_best) { // Search over durations
                score_best = score;
                tpos_best = tpos;
            }
        }
        alpha_buffer[k] = score_best;
        traceback[k] = tpos_best;
    }
    sort(alpha_buffer, traceback, total_kmers);

    // Backtracking (single thread)
    __syncthreads();
    if (threadIdx.x == 0) {
        int tpos = traceback[0]; // Get best beam from sorted list
        int len = 0;
        for (int n = block_length - 1; n >= 0; n--) {
            if (tpos < total_kmers) { // State with d = 0, tpos = kmer, output valye
                output[len++] = tpos;
            }
            //if (batch_item == 0) printf("tpos value %d at pos n=%d\n", tpos, n);
            tpos = traceback[n * total_kmers * duration_length + tpos]; // Follow traceback path
        }
        // Pad with stop symbols
        for (int n = len; n < block_length; n++) {
            output[n] = -1;
        }
        // Reverse sequence
        for (int n = 0; n < (len >> 1); n++) {
            int32_t tmp = output[n];
            output[n] = output[len - n - 1];
            output[len - n - 1] = tmp;
        }
    }
}

// Wrappers for cpp call

void dnaseq_lfbs_gpu(cudaStream_t& stream, float* nn_prior, int32_t* output, float* duration_probability, float* tail_factor, float* transition_probability,
                     int32_t* current_id, int32_t* parent_id, int32_t* parent_x_id, float* beamlist_duration, float* beamlist_x_duration, float* beamlist_score, float* beamlist_x_score,
                     int32_t* traceback,
                     int block_length, int kmer_length, int beamtail_length, int batch_size, int duration_length) {

    cudaError_t status;

    int total_beamtails = 1 << (2 * beamtail_length);
    int threads_per_block = total_beamtails;
    int min_grid_size;
    int max_threads_per_block;
    cudaOccupancyMaxPotentialBlockSize(&min_grid_size, &max_threads_per_block, dnaseq_lfbs_kernel, 0, 0);
    if (threads_per_block > max_threads_per_block) threads_per_block = max_threads_per_block;


    clock_t begin = clock();


    dnaseq_lfbs_kernel <<< batch_size, threads_per_block, 0, stream >>> (nn_prior, output, duration_probability, tail_factor, transition_probability,
                                                                         current_id, parent_id, parent_x_id, beamlist_duration, beamlist_x_duration, beamlist_score, beamlist_x_score,
                                                                         traceback, block_length, kmer_length, beamtail_length, batch_size, duration_length);


    cudaDeviceSynchronize();
    clock_t end = clock();
    double time_spent = (double)(end - begin) / CLOCKS_PER_SEC;


    status = cudaGetLastError();
    if (status) {
        std::cout << "CUDA Error: " << cudaGetErrorString(status) << std::endl;
    }
}


void dnaseq_beam_gpu(cudaStream_t& stream, float* nn_prior, int32_t* output, float* duration_probability, float* tail_factor, float* transition_probability,
                     int32_t* current_id, int32_t* current_x_id, int32_t* parent_id, int32_t* parent_x_id,
                     int32_t* __restrict__ beamlist_kmer, int32_t* __restrict__ beamlist_x_kmer,
                     float* beamlist_duration, float* beamlist_x_duration, float* beamlist_score, float* beamlist_x_score,
                     int32_t* merge_id, int32_t* list_pos,
                     int32_t* traceback, int32_t* traceback_x,
                     int block_length, int kmer_length, int beamlist_length, int batch_size, int duration_length) {

    cudaError_t status;

    int sortlist_length = 1;
    for (int k = 5 * beamlist_length - 1; k > 0; k >>= 1) { // Find minimum length for sorting expanded beam list
        sortlist_length <<= 1;
    }
    int threads_per_block = sortlist_length;
    int min_grid_size;
    int max_threads_per_block;
    cudaOccupancyMaxPotentialBlockSize(&min_grid_size, &max_threads_per_block, dnaseq_beam_kernel, 0, 0);
    if (threads_per_block > max_threads_per_block) threads_per_block = max_threads_per_block;

    clock_t begin = clock();

    dnaseq_beam_kernel <<< batch_size, threads_per_block, 0, stream >>> (nn_prior, output, duration_probability, tail_factor, transition_probability,
                                                                         current_id, current_x_id, parent_id, parent_x_id,
                                                                         beamlist_kmer, beamlist_x_kmer,
                                                                         beamlist_duration, beamlist_x_duration, beamlist_score, beamlist_x_score,
                                                                         merge_id, list_pos, traceback, traceback_x,
                                                                         block_length, kmer_length, beamlist_length, batch_size, duration_length);

    cudaDeviceSynchronize();
    clock_t end = clock();
    double time_spent = (double)(end - begin) / CLOCKS_PER_SEC;

    status = cudaGetLastError();
    if (status) {
        std::cout << "CUDA Error: " << cudaGetErrorString(status) << std::endl;
    }
}


void dnaseq_beam_primer_search_brute_gpu(cudaStream_t& stream, float* nn_prior, float* scores,
                                         float* duration_probability, float* tail_factor, float* transition_probability,
                                         int32_t* primer, int primer_length, int32_t* current_id, int32_t* current_x_id, int32_t* parent_id, int32_t* parent_x_id,
                                         int32_t* kmer_seq_len, int32_t* kmer_seq_len_x, int32_t* start_pos, int32_t* start_pos_x,
                                         bool* is_root, bool* is_root_x,
                                         int32_t* __restrict__ beamlist_kmer, int32_t* __restrict__ beamlist_x_kmer,
                                         float* beamlist_duration, float* beamlist_x_duration, float* beamlist_score, float* beamlist_x_score,
                                         float* beamlist_score_norm, float* beamlist_x_score_norm,
                                         int32_t* merge_id, int32_t* list_pos,
                                         int block_length, int kmer_length, int beamlist_length, int batch_size, int duration_length){

    cudaError_t status;

    int sortlist_length = 1;
    for (int k = 5 * beamlist_length - 1; k > 0; k >>= 1) { // Find minimum length for sorting expanded beam list
        sortlist_length <<= 1;
    }
    int threads_per_block = sortlist_length;
    int min_grid_size;
    int max_threads_per_block;
    cudaOccupancyMaxPotentialBlockSize(&min_grid_size, &max_threads_per_block, dnaseq_beam_primer_search_brute_kernel, 0, 0);
    if (threads_per_block > max_threads_per_block) threads_per_block = max_threads_per_block;


    clock_t begin = clock();

    dnaseq_beam_primer_search_brute_kernel <<< batch_size, threads_per_block, 0, stream >>> (nn_prior, scores, duration_probability, tail_factor, transition_probability,
                                                                                             primer, primer_length,
                                                                                             current_id, current_x_id, parent_id, parent_x_id, kmer_seq_len, kmer_seq_len_x,
                                                                                             start_pos, start_pos_x, is_root, is_root_x,
                                                                                             beamlist_kmer, beamlist_x_kmer,
                                                                                             beamlist_duration, beamlist_x_duration, beamlist_score, beamlist_x_score,
                                                                                             beamlist_score_norm, beamlist_x_score_norm, merge_id, list_pos,
                                                                                             block_length, kmer_length, beamlist_length, batch_size, duration_length);

    cudaDeviceSynchronize();
    clock_t end = clock();
    double time_spent = (double)(end - begin) / CLOCKS_PER_SEC;

    status = cudaGetLastError();
    if (status) {
        std::cout << "CUDA Error: " << cudaGetErrorString(status) << std::endl;
    }
}

void dnaseq_beam_primer_search_gpu(cudaStream_t& stream, float* nn_prior, float* scores,
                                   float* duration_probability, float* tail_factor, float* transition_probability,
                                   int32_t* primer, int primer_length, int32_t* current_id, int32_t* current_x_id, int32_t* parent_id, int32_t* parent_x_id,
                                   int32_t* kmer_seq_len, int32_t* kmer_seq_len_x, int32_t* start_pos, int32_t* start_pos_x,
                                   int32_t* __restrict__ beamlist_kmer, int32_t* __restrict__ beamlist_x_kmer,
                                   float* beamlist_duration, float* beamlist_x_duration, float* beamlist_score, float* beamlist_x_score,
                                   float* beamlist_score_norm, float* beamlist_x_score_norm,
                                   int32_t* merge_id, int32_t* list_pos,
                                   int block_length, int kmer_length, int beamlist_length, int batch_size, int duration_length){

    cudaError_t status;

    int sortlist_length = 1;
    for (int k = 2 * beamlist_length - 1; k > 0; k >>= 1) { // Find minimum length for sorting expanded beam list
        sortlist_length <<= 1;
    }
    int threads_per_block = sortlist_length;
    int min_grid_size;
    int max_threads_per_block;
    cudaOccupancyMaxPotentialBlockSize(&min_grid_size, &max_threads_per_block, dnaseq_beam_primer_search_kernel, 0, 0);
    if (threads_per_block > max_threads_per_block) threads_per_block = max_threads_per_block;


    clock_t begin = clock();

    dnaseq_beam_primer_search_kernel <<< batch_size, threads_per_block, 0, stream >>> (nn_prior, scores, duration_probability, tail_factor, transition_probability,
                                                                                       primer, primer_length, current_id, current_x_id, parent_id, parent_x_id, kmer_seq_len, kmer_seq_len_x,
                                                                                       start_pos, start_pos_x, beamlist_kmer, beamlist_x_kmer,
                                                                                       beamlist_duration, beamlist_x_duration, beamlist_score, beamlist_x_score,
                                                                                       beamlist_score_norm, beamlist_x_score_norm, merge_id, list_pos,
                                                                                       block_length, kmer_length, beamlist_length, batch_size, duration_length);

    cudaDeviceSynchronize();
    clock_t end = clock();
    double time_spent = (double)(end - begin) / CLOCKS_PER_SEC;

    status = cudaGetLastError();
    if (status) {
        std::cout << "CUDA Error: " << cudaGetErrorString(status) << std::endl;
    }
}


// Full
void dnaseq_beam_decoder_conv_gpu(cudaStream_t& stream, float* nn_prior, int32_t* output, float* codeword_score,uint64_t* num_scores,
                                  float* duration_probability, float* tail_factor, float* transition_probability,
                                  int32_t* fwd_primer, int32_t* bck_primer, int primer_length, int32_t* offset, int cw_length,
                                  int32_t* current_id, int32_t* current_x_id, int32_t* parent_id, int32_t* parent_x_id,
                                  int32_t* kmer_seq_len, int32_t* kmer_seq_len_x,
                                  uint32_t* syndrome_state, uint32_t* syndrome_state_x,
                                  int32_t* params, int32_t* num_inputs,
                                  uint32_t* allowedEdges, uint32_t* term_cs, uint8_t* term_inp, uint32_t* term_ns, int32_t* term_offsets,
                                  int32_t* __restrict__ beamlist_kmer, int32_t* __restrict__ beamlist_x_kmer,
                                  float* beamlist_duration, float* beamlist_x_duration, float* beamlist_score, float* beamlist_x_score,
                                  int32_t* merge_id, int32_t* list_pos, int32_t* traceback, int32_t* traceback_x,
                                  int block_length, int kmer_length, int beamlist_length, int batch_size, int duration_length){

    cudaError_t status;

    int sortlist_length = 1;
    for (int k = 5 * beamlist_length - 1; k > 0; k >>= 1) { // Find minimum length for sorting expanded beam list
        sortlist_length <<= 1;
    }
    int threads_per_block = sortlist_length;
    int min_grid_size;
    int max_threads_per_block;
    cudaOccupancyMaxPotentialBlockSize(&min_grid_size, &max_threads_per_block, dnaseq_beam_decoder_conv_kernel, 0, 0);
    if (threads_per_block > max_threads_per_block) threads_per_block = max_threads_per_block;


    clock_t begin = clock();

    dnaseq_beam_decoder_conv_kernel <<< batch_size, threads_per_block, 0, stream >>> (nn_prior, output, codeword_score,num_scores,
                                                                                      duration_probability, tail_factor, transition_probability,
                                                                                      fwd_primer, bck_primer, primer_length, offset, cw_length,
                                                                                      current_id, current_x_id, parent_id, parent_x_id,
                                                                                      kmer_seq_len, kmer_seq_len_x, syndrome_state, syndrome_state_x,
                                                                                      params, num_inputs,
                                                                                      allowedEdges, term_cs, term_inp, term_ns, term_offsets,
                                                                                      beamlist_kmer, beamlist_x_kmer,
                                                                                      beamlist_duration, beamlist_x_duration, beamlist_score, beamlist_x_score,
                                                                                      merge_id, list_pos, traceback, traceback_x,
                                                                                      block_length, kmer_length, beamlist_length, batch_size, duration_length);

    cudaDeviceSynchronize();
    clock_t end = clock();
    double time_spent = (double)(end - begin) / CLOCKS_PER_SEC;

    status = cudaGetLastError();
    if (status) {
        std::cout << "CUDA Error: " << cudaGetErrorString(status) << std::endl;
    }
}

void dnaseq_beam_decoder_marker_gpu(cudaStream_t& stream, float* nn_prior, int32_t* output, float* codeword_score,uint64_t* num_scores,
                                    float* duration_probability, float* tail_factor, float* transition_probability,
                                    int32_t* fwd_primer, int32_t* bck_primer, int primer_length, int32_t* offset, int cw_length,
                                    int* n_block,  int marker_length, int32_t* marker,
                                    int32_t* current_id, int32_t* current_x_id, int32_t* parent_id, int32_t* parent_x_id,
                                    int32_t* kmer_seq_len, int32_t* kmer_seq_len_x,
                                    int32_t* __restrict__ beamlist_kmer, int32_t* __restrict__ beamlist_x_kmer,
                                    float* beamlist_duration, float* beamlist_x_duration, float* beamlist_score, float* beamlist_x_score,
                                    int32_t* merge_id, int32_t* list_pos, int32_t* traceback, int32_t* traceback_x,
                                    int block_length, int kmer_length, int beamlist_length, int batch_size, int duration_length){

    cudaError_t status;

    int sortlist_length = 1;
    for (int k = 5 * beamlist_length - 1; k > 0; k >>= 1) { // Find minimum length for sorting expanded beam list
        sortlist_length <<= 1;
    }
    int threads_per_block = sortlist_length;
    int min_grid_size;
    int max_threads_per_block;
    cudaOccupancyMaxPotentialBlockSize(&min_grid_size, &max_threads_per_block, dnaseq_beam_decoder_marker_kernel, 0, 0);
    if (threads_per_block > max_threads_per_block) threads_per_block = max_threads_per_block;

    clock_t begin = clock();

    dnaseq_beam_decoder_marker_kernel <<< batch_size, threads_per_block, 0, stream >>> (nn_prior, output, codeword_score, num_scores,
                                                                                        duration_probability, tail_factor, transition_probability,
                                                                                        fwd_primer, bck_primer, primer_length, offset, cw_length,
                                                                                        n_block, marker_length, marker,
                                                                                        current_id, current_x_id, parent_id, parent_x_id,
                                                                                        kmer_seq_len, kmer_seq_len_x,
                                                                                        beamlist_kmer, beamlist_x_kmer,
                                                                                        beamlist_duration, beamlist_x_duration, beamlist_score, beamlist_x_score,
                                                                                        merge_id, list_pos, traceback, traceback_x,
                                                                                        block_length, kmer_length, beamlist_length, batch_size, duration_length);

    cudaDeviceSynchronize();
    clock_t end = clock();
    double time_spent = (double)(end - begin) / CLOCKS_PER_SEC;

    status = cudaGetLastError();
    if (status) {
        std::cout << "CUDA Error: " << cudaGetErrorString(status) << std::endl;
    }
}

void dnaseq_beam_decoder_conv_marker_gpu(cudaStream_t& stream, float* nn_prior, int32_t* output, float* codeword_score,uint64_t* num_scores,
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
                                         int block_length, int kmer_length, int beamlist_length, int batch_size, int duration_length){

    cudaError_t status;

    int sortlist_length = 1;
    for (int k = 5 * beamlist_length - 1; k > 0; k >>= 1) { // Find minimum length for sorting expanded beam list
        sortlist_length <<= 1;
    }
    int threads_per_block = sortlist_length;
    int min_grid_size;
    int max_threads_per_block;
    cudaOccupancyMaxPotentialBlockSize(&min_grid_size, &max_threads_per_block, dnaseq_beam_decoder_conv_marker_kernel, 0, 0);
    if (threads_per_block > max_threads_per_block) threads_per_block = max_threads_per_block;


    clock_t begin = clock();

    dnaseq_beam_decoder_conv_marker_kernel <<< batch_size, threads_per_block, 0, stream >>> (nn_prior, output, codeword_score,num_scores,
                                                                                             duration_probability, tail_factor, transition_probability,
                                                                                             fwd_primer, bck_primer, primer_length, offset, cw_length,
                                                                                             n_block, marker_length, marker,
                                                                                             current_id, current_x_id, parent_id, parent_x_id,
                                                                                             kmer_seq_len, kmer_seq_len_x, syndrome_state, syndrome_state_x,
                                                                                             params, num_inputs,
                                                                                             allowedEdges, term_cs, term_inp, term_ns, term_offsets,
                                                                                             beamlist_kmer, beamlist_x_kmer,
                                                                                             beamlist_duration, beamlist_x_duration, beamlist_score, beamlist_x_score,
                                                                                             merge_id, list_pos, traceback, traceback_x,
                                                                                             block_length, kmer_length, beamlist_length, batch_size, duration_length);

    cudaDeviceSynchronize();
    clock_t end = clock();
    double time_spent = (double)(end - begin) / CLOCKS_PER_SEC;

    status = cudaGetLastError();
    if (status) {
        std::cout << "CUDA Error: " << cudaGetErrorString(status) << std::endl;
    }
}


void dnaseq_beam_decoder_base_gpu(cudaStream_t& stream, float* nn_prior, int32_t* output, float* codeword_score, uint64_t* num_scores,
                                  float* duration_probability, float* tail_factor, float* transition_probability,
                                  int32_t* fwd_primer, int32_t* bck_primer, int primer_length, int32_t* offset, int cw_length,
                                  int32_t* current_id, int32_t* current_x_id, int32_t* parent_id, int32_t* parent_x_id,
                                  int32_t* kmer_seq_len, int32_t* kmer_seq_len_x,
                                  int32_t* __restrict__ beamlist_kmer, int32_t* __restrict__ beamlist_x_kmer,
                                  float* beamlist_duration, float* beamlist_x_duration, float* beamlist_score, float* beamlist_x_score,
                                  int32_t* merge_id, int32_t* list_pos, int32_t* traceback, int32_t* traceback_x,
                                  int block_length, int kmer_length, int beamlist_length, int batch_size, int duration_length){

    cudaError_t status;

    int sortlist_length = 1;
    for (int k = 5 * beamlist_length - 1; k > 0; k >>= 1) { // Find minimum length for sorting expanded beam list
        sortlist_length <<= 1;
    }
    int threads_per_block = sortlist_length;
    int min_grid_size;
    int max_threads_per_block;
    cudaOccupancyMaxPotentialBlockSize(&min_grid_size, &max_threads_per_block, dnaseq_beam_decoder_base_kernel, 0, 0);
    if (threads_per_block > max_threads_per_block) threads_per_block = max_threads_per_block;


    clock_t begin = clock();

    dnaseq_beam_decoder_base_kernel <<< batch_size, threads_per_block, 0, stream >>> (nn_prior, output, codeword_score, num_scores,
                                                                                      duration_probability, tail_factor, transition_probability,
                                                                                      fwd_primer, bck_primer, primer_length, offset, cw_length,
                                                                                      current_id, current_x_id, parent_id, parent_x_id,
                                                                                      kmer_seq_len, kmer_seq_len_x,
                                                                                      beamlist_kmer, beamlist_x_kmer,
                                                                                      beamlist_duration, beamlist_x_duration, beamlist_score, beamlist_x_score,
                                                                                      merge_id, list_pos, traceback, traceback_x,
                                                                                      block_length, kmer_length, beamlist_length, batch_size, duration_length);

    cudaDeviceSynchronize();
    clock_t end = clock();
    double time_spent = (double)(end - begin) / CLOCKS_PER_SEC;

    status = cudaGetLastError();
    if (status) {
        std::cout << "CUDA Error: " << cudaGetErrorString(status) << std::endl;
    }
}


void dnaseq_viterbi_gpu(cudaStream_t& stream, float* nn_prior, int32_t* output, float* duration_probability, float* tail_factor, float* transition_probability,
                        float *alpha_buffer, int32_t * traceback,
                        int block_length, int kmer_length, int batch_size, int duration_length) {

    cudaError_t status;

    int total_kmers = 1 << (2 * kmer_length);
    int threads_per_block = total_kmers;
    int min_grid_size;
    int max_threads_per_block;
    cudaOccupancyMaxPotentialBlockSize(&min_grid_size, &max_threads_per_block, dnaseq_viterbi_kernel, 0, 0);
    if (threads_per_block > max_threads_per_block) threads_per_block = max_threads_per_block;

    clock_t begin = clock();

    dnaseq_viterbi_kernel <<< batch_size, threads_per_block, 0, stream >>> (nn_prior, output, duration_probability, tail_factor, transition_probability,
                                                                            alpha_buffer, traceback,
                                                                            block_length, kmer_length, batch_size, duration_length);

    cudaDeviceSynchronize();
    clock_t end = clock();
    double time_spent = (double)(end - begin) / CLOCKS_PER_SEC;

    status = cudaGetLastError();
    if (status) {
        std::cout << "CUDA Error: " << cudaGetErrorString(status) << std::endl;
    }
}
