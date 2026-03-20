#define EIGEN_USE_GPU
#include "third_party/eigen3/unsupported/Eigen/CXX11/Tensor"
#include "tensorflow/core/framework/op.h"
#include "tensorflow/core/framework/op_kernel.h"
#include "tensorflow/core/framework/shape_inference.h"
#include "tensorflow/core/util/gpu_kernel_helper.h"
#include "tensorflow/core/platform/types.h"
#include <typeinfo>
#include "dnaseq_beam.h"



using namespace tensorflow;

using GPUDevice = Eigen::GpuDevice;

REGISTER_OP("DnaseqLFBS")
    .Attr("beamtail_length: int = 0")
    .Input("nn_prior: float32")
    .Input("duration_probability: float32")
    .Input("tail_factor: float32")
    .Input("transition_probability: float32")
    .Output("seqence: int32")
    .SetShapeFn([](::tensorflow::shape_inference::InferenceContext* c) {
        shape_inference::ShapeHandle nn_prior_shape;
            TF_RETURN_IF_ERROR(c->WithRank(c->input(0), 3, &nn_prior_shape));
        shape_inference::DimensionHandle batch_size = c->Dim(nn_prior_shape, 0);
        return tensorflow::Status();
    });

REGISTER_OP("DnaseqBeam")
.Attr("number_of_beams: int = 64")
.Input("nn_prior: float32")
.Input("duration_probability: float32")
.Input("tail_factor: float32")
.Input("transition_probability: float32")
.Output("sequence: int32")
.SetShapeFn([](::tensorflow::shape_inference::InferenceContext* c) {
    shape_inference::ShapeHandle nn_prior_shape;
    TF_RETURN_IF_ERROR(c->WithRank(c->input(0), 3, &nn_prior_shape));
    shape_inference::DimensionHandle batch_size = c->Dim(nn_prior_shape, 0);
    //c->set_output(0, c->Vector(batch_size));
    return tensorflow::Status();
    });

// Brute force primer search
REGISTER_OP("DnaseqBeamPrimerSearchBrute")
.Attr("number_of_beams: int = 64")
.Input("nn_prior: float32")
.Input("duration_probability: float32")
.Input("tail_factor: float32")
.Input("transition_probability: float32")
.Input("primer: int32")
.Output("indices: int32")
.Output("scores: float32")
.SetShapeFn([](::tensorflow::shape_inference::InferenceContext* c) {
  shape_inference::ShapeHandle nn_prior_shape;
  TF_RETURN_IF_ERROR(c->WithRank(c->input(0), 3, &nn_prior_shape));
  shape_inference::DimensionHandle batch_size = c->Dim(nn_prior_shape, 0);
  //c->set_output(0, c->Vector(batch_size));
  return tensorflow::Status();
});

// Optimized primer search
REGISTER_OP("DnaseqBeamPrimerSearch")
.Attr("number_of_beams: int = 64")
.Input("nn_prior: float32")
.Input("duration_probability: float32")
.Input("tail_factor: float32")
.Input("transition_probability: float32")
.Input("primer: int32")
.Output("scores: float32")
//.Output("indices: int32")
.SetShapeFn([](::tensorflow::shape_inference::InferenceContext* c) {
shape_inference::ShapeHandle nn_prior_shape;
TF_RETURN_IF_ERROR(c->WithRank(c->input(0), 3, &nn_prior_shape));
shape_inference::DimensionHandle batch_size = c->Dim(nn_prior_shape, 0);
return tensorflow::Status();
});

REGISTER_OP("DnaseqBeamDecoderConv")
  .Attr("number_of_beams: int = 64")
  .Input("nn_prior: float32")
  .Input("duration_probability: float32")
  .Input("tail_factor: float32")
  .Input("transition_probability: float32")
  .Input("forward_primer: int32")
  .Input("backward_primer: int32")
  .Input("offset: int32")
  .Input("params: int32")
  .Input("num_inputs: int32")
  .Input("allowed_edges: uint32")
  .Input("term_cs: uint32")
  .Input("term_inp: uint8")
  .Input("term_ns: uint32")
  .Input("term_offsets: int32")
  .Output("sequence: int32") // decoded sequence
  .Output("score: float32") // score of decoded sequence
  .Output("total_score_computations: uint64")
  .SetShapeFn([](::tensorflow::shape_inference::InferenceContext* c) {
    shape_inference::ShapeHandle nn_prior_shape;
    TF_RETURN_IF_ERROR(c->WithRank(c->input(0), 3, &nn_prior_shape));
    shape_inference::DimensionHandle batch_size = c->Dim(nn_prior_shape, 0);
    return tensorflow::Status();
  });

REGISTER_OP("DnaseqBeamDecoderMarker")
.Attr("number_of_beams: int = 64")
.Input("nn_prior: float32")
.Input("duration_probability: float32")
.Input("tail_factor: float32")
.Input("transition_probability: float32")
.Input("forward_primer: int32")
.Input("backward_primer: int32")
.Input("offset: int32")
.Input("n_block: int32") // marker appears after every n_block symbols
.Input("marker: int32") // marker sequence (must be shorter than n_block_marker symbols)
.Output("sequence: int32") // decoded sequence
.Output("score: float32") // score of decoded sequence
.Output("total_score_computations: uint64")
.SetShapeFn([](::tensorflow::shape_inference::InferenceContext* c) {
shape_inference::ShapeHandle nn_prior_shape;
TF_RETURN_IF_ERROR(c->WithRank(c->input(0), 3, &nn_prior_shape));
shape_inference::DimensionHandle batch_size = c->Dim(nn_prior_shape, 0);
return tensorflow::Status();
});

REGISTER_OP("DnaseqBeamDecoderConvMarker")
.Attr("number_of_beams: int = 64")
.Input("nn_prior: float32")
.Input("duration_probability: float32")
.Input("tail_factor: float32")
.Input("transition_probability: float32")
.Input("forward_primer: int32")
.Input("backward_primer: int32")
.Input("offset: int32")
// conv code params
.Input("params: int32")
.Input("num_inputs: int32")
.Input("allowed_edges: uint32")
.Input("term_cs: uint32")
.Input("term_inp: uint8")
.Input("term_ns: uint32")
.Input("term_offsets: int32")
// marker code params
.Input("n_block: int32") // marker appears after every n_block symbols
.Input("marker: int32") // marker sequence (must be shorter than n_block_marker symbols)
.Output("sequence: int32") // decoded sequence
.Output("score: float32") // score of decoded sequence
.Output("total_score_computations: uint64")
.SetShapeFn([](::tensorflow::shape_inference::InferenceContext* c) {
shape_inference::ShapeHandle nn_prior_shape;
TF_RETURN_IF_ERROR(c->WithRank(c->input(0), 3, &nn_prior_shape));
shape_inference::DimensionHandle batch_size = c->Dim(nn_prior_shape, 0);
return tensorflow::Status();
});

REGISTER_OP("DnaseqBeamDecoderBase")
.Attr("number_of_beams: int = 64")
.Input("nn_prior: float32")
.Input("duration_probability: float32")
.Input("tail_factor: float32")
.Input("transition_probability: float32")
.Input("forward_primer: int32")
.Input("backward_primer: int32")
.Input("offset: int32")
.Output("sequence: int32") // decoded sequence
.Output("score: float32") // score of decoded sequence
.Output("total_score_computations: uint64")
.SetShapeFn([](::tensorflow::shape_inference::InferenceContext* c) {
shape_inference::ShapeHandle nn_prior_shape;
TF_RETURN_IF_ERROR(c->WithRank(c->input(0), 3, &nn_prior_shape));
shape_inference::DimensionHandle batch_size = c->Dim(nn_prior_shape, 0);
return tensorflow::Status();
});


REGISTER_OP("DnaseqViterbi")
.Input("nn_prior: float32")
.Input("duration_probability: float32")
.Input("tail_factor: float32")
.Input("transition_probability: float32")
.Output("seqence: int32")
.SetShapeFn([](::tensorflow::shape_inference::InferenceContext* c) {
    shape_inference::ShapeHandle nn_prior_shape;
    TF_RETURN_IF_ERROR(c->WithRank(c->input(0), 3, &nn_prior_shape));
    shape_inference::DimensionHandle batch_size = c->Dim(nn_prior_shape, 0);
    //c->set_output(0, c->Vector(batch_size));
    return tensorflow::Status();
    });


class DnaseqLFBS : public OpKernel {
 public:
  explicit DnaseqLFBS(OpKernelConstruction* context) : OpKernel(context) {
      OP_REQUIRES_OK(context, context->GetAttr("beamtail_length", &beamtail_length_));
  }

  void Compute(OpKernelContext* context) override {
      // Check the number of input vectors
      DCHECK_EQ(4, context->num_inputs());

      // Obtain input tensors
      const Tensor& nn_prior_t = context->input(0);
      const Tensor& duration_probability_t = context->input(1);
      const Tensor& tail_factor_t = context->input(2);
      const Tensor& transition_probability_t = context->input(3);

      // kmer dependent dimension sizes
      int kmer_length = 5;
      // OP_REQUIRES_OK(context, context->GetAttr("kmer_length", &kmer_length));
      int num_kmers = 1 << (2*kmer_length);
      int beamtail_length = beamtail_length_; // Should be picked from attribute and not hard coded
      if (beamtail_length < kmer_length) beamtail_length = kmer_length; // Make sure that beamtail_length is at lest kmer_length
      int num_beamtails = 1 << (2*beamtail_length);

      // Input tensor shape verifications
      TensorShape nn_prior_shape = nn_prior_t.shape();
      DCHECK_EQ(nn_prior_shape.dims(), 3);
      TensorShape duration_probability_shape = duration_probability_t.shape();
      DCHECK_EQ(duration_probability_shape.dims(), 2);
      TensorShape tail_factor_shape = tail_factor_t.shape();
      DCHECK_EQ(tail_factor_shape.dims(), 1);
      TensorShape transition_probability_shape = transition_probability_t.shape();
      DCHECK_EQ(transition_probability_shape.dims(), 2);

      int batch_size = nn_prior_shape.dim_size(0);
      DCHECK_EQ(batch_size, duration_probability_shape.dim_size(0));
      DCHECK_EQ(batch_size, tail_factor_shape.dim_size(0));

      DCHECK_EQ(4, transition_probability_shape.dim_size(0));
      DCHECK_EQ(num_kmers, transition_probability_shape.dim_size(1));

      int block_length = nn_prior_shape.dim_size(1);
      int duration_length = duration_probability_shape.dim_size(1);

      // Let user know we are here
      //printf("LFBS search got called\n");
      //printf(" batch size : %d\n", batch_size);
      //printf(" block length : %d\n", block_length);
      //printf(" duration length : %d\n", duration_length);

      // Create output tensor
      TensorShape output_shape;
      output_shape.AddDim(batch_size);
      output_shape.AddDim(block_length);
      Tensor* output_t = nullptr;
      OP_REQUIRES_OK(context, context->allocate_output(0, output_shape, &output_t));

      // Create temporary tensors for calculations
      TensorShape beamlist_current_id_shape;
      beamlist_current_id_shape.AddDim(batch_size);
      beamlist_current_id_shape.AddDim(num_beamtails);
      Tensor beamlist_current_id_t;
      OP_REQUIRES_OK(context, context->allocate_temp(DT_INT32, beamlist_current_id_shape, &beamlist_current_id_t));

      TensorShape beamlist_parent_id_shape;
      beamlist_parent_id_shape.AddDim(batch_size);
      beamlist_parent_id_shape.AddDim(num_beamtails);
      Tensor beamlist_parent_id_t;
      OP_REQUIRES_OK(context, context->allocate_temp(DT_INT32, beamlist_parent_id_shape, &beamlist_parent_id_t));

      TensorShape beamlist_x_parent_id_shape;
      beamlist_x_parent_id_shape.AddDim(batch_size);
      beamlist_x_parent_id_shape.AddDim(4 * num_beamtails);
      Tensor beamlist_x_parent_id_t;
      OP_REQUIRES_OK(context, context->allocate_temp(DT_INT32, beamlist_x_parent_id_shape, &beamlist_x_parent_id_t));

      TensorShape beamlist_duration_shape;
      beamlist_duration_shape.AddDim(batch_size);
      beamlist_duration_shape.AddDim(duration_length);
      beamlist_duration_shape.AddDim(num_beamtails);
      Tensor beamlist_duration_t;
      OP_REQUIRES_OK(context, context->allocate_temp(DT_FLOAT, beamlist_duration_shape, &beamlist_duration_t));

      TensorShape beamlist_x_duration_shape;
      beamlist_x_duration_shape.AddDim(batch_size);
      beamlist_x_duration_shape.AddDim(duration_length);
      beamlist_x_duration_shape.AddDim(4 * num_beamtails);
      Tensor beamlist_x_duration_t;
      OP_REQUIRES_OK(context, context->allocate_temp(DT_FLOAT, beamlist_x_duration_shape, &beamlist_x_duration_t));

      TensorShape beamlist_score_shape;
      beamlist_score_shape.AddDim(batch_size);
      beamlist_score_shape.AddDim(num_beamtails);
      Tensor beamlist_score_t;
      OP_REQUIRES_OK(context, context->allocate_temp(DT_FLOAT, beamlist_score_shape, &beamlist_score_t));

      TensorShape beamlist_x_score_shape;
      beamlist_x_score_shape.AddDim(batch_size);
      beamlist_x_score_shape.AddDim(4 * num_beamtails);
      Tensor beamlist_x_score_t;
      OP_REQUIRES_OK(context, context->allocate_temp(DT_FLOAT, beamlist_x_score_shape, &beamlist_x_score_t));

      TensorShape traceback_shape;
      traceback_shape.AddDim(batch_size);
      traceback_shape.AddDim(block_length);
      traceback_shape.AddDim(num_beamtails);
      Tensor traceback_t;
      OP_REQUIRES_OK(context, context->allocate_temp(DT_INT32, traceback_shape, &traceback_t));

      //The next complies, so it will be the base for moving forward
      auto dev = context->eigen_device<Eigen::GpuDevice>();
      auto stream = dev.stream();

      dnaseq_lfbs_gpu(stream,
                         (float *) nn_prior_t.data(), (int32_t *) output_t->data(),
                         (float *) duration_probability_t.data(), (float *) tail_factor_t.data(), (float*) transition_probability_t.data(),
                         (int32_t *) beamlist_current_id_t.data(), (int32_t *) beamlist_parent_id_t.data(),
                         (int32_t *) beamlist_x_parent_id_t.data(),
                         (float *) beamlist_duration_t.data(), (float *) beamlist_x_duration_t.data(),
                         (float *) beamlist_score_t.data(), (float *) beamlist_x_score_t.data(),
                         (int32_t *) traceback_t.data(),
                         block_length, kmer_length, beamtail_length, batch_size, duration_length);
   }
   private:
       int beamtail_length_;
};

class DnaseqBeam : public OpKernel {
public:
    explicit DnaseqBeam(OpKernelConstruction* context) : OpKernel(context) {
        OP_REQUIRES_OK(context, context->GetAttr("number_of_beams", &number_of_beams_));
    }

    void Compute(OpKernelContext* context) override {
        // Check the number of input vectors
        DCHECK_EQ(4, context->num_inputs());

        // Obtain input tensors
        const Tensor& nn_prior_t = context->input(0);
        const Tensor& duration_probability_t = context->input(1);
        const Tensor& tail_factor_t = context->input(2);
        const Tensor& transition_probability_t = context->input(3);

        // kmer dependent dimension sizes
        int kmer_length = 5;
        // OP_REQUIRES_OK(context, context->GetAttr("kmer_length", &kmer_length));
        int num_kmers = 1 << (2 * kmer_length);
        int beamlist_length = number_of_beams_;
        int sortlist_length = 1;
        for (int k = 5 * beamlist_length - 1; k > 0; k >>= 1) { // Find minimum length for sorting expanded beam list
            sortlist_length <<= 1;
        }
        int x_factor = sortlist_length > num_kmers ? sortlist_length : num_kmers;

        // Input tensor shape verifications
        TensorShape nn_prior_shape = nn_prior_t.shape();
        DCHECK_EQ(nn_prior_shape.dims(), 3);
        TensorShape duration_probability_shape = duration_probability_t.shape();
        DCHECK_EQ(duration_probability_shape.dims(), 2);
        TensorShape tail_factor_shape = tail_factor_t.shape();
        DCHECK_EQ(tail_factor_shape.dims(), 1);
        TensorShape transition_probability_shape = transition_probability_t.shape();
        DCHECK_EQ(transition_probability_shape.dims(), 2);

        int batch_size = nn_prior_shape.dim_size(0);
        DCHECK_EQ(batch_size, duration_probability_shape.dim_size(0));
        DCHECK_EQ(batch_size, tail_factor_shape.dim_size(0));

        DCHECK_EQ(4, transition_probability_shape.dim_size(0));
        DCHECK_EQ(num_kmers, transition_probability_shape.dim_size(1));

        int block_length = nn_prior_shape.dim_size(1);
        int duration_length = duration_probability_shape.dim_size(1);

        // Let user know we are here
        //printf("Beam search got called\n");
        //printf(" batch size : %d\n", batch_size);
        //printf(" block length : %d\n", block_length);
        //printf(" duration length : %d\n", duration_length);

        // Create output tensor
        TensorShape output_shape;
        output_shape.AddDim(batch_size);
        output_shape.AddDim(block_length);
        Tensor* output_t = nullptr;
        OP_REQUIRES_OK(context, context->allocate_output(0, output_shape, &output_t));

        // Create temporary tensors for calculations
        TensorShape beamlist_current_id_shape;
        beamlist_current_id_shape.AddDim(batch_size);
        beamlist_current_id_shape.AddDim(beamlist_length);
        Tensor beamlist_current_id_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_INT32, beamlist_current_id_shape, &beamlist_current_id_t));

        TensorShape beamlist_x_current_id_shape;
        beamlist_x_current_id_shape.AddDim(batch_size);
        beamlist_x_current_id_shape.AddDim(x_factor);
        Tensor beamlist_x_current_id_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_INT32, beamlist_x_current_id_shape, &beamlist_x_current_id_t));

        TensorShape beamlist_parent_id_shape;
        beamlist_parent_id_shape.AddDim(batch_size);
        beamlist_parent_id_shape.AddDim(beamlist_length);
        Tensor beamlist_parent_id_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_INT32, beamlist_parent_id_shape, &beamlist_parent_id_t));

        TensorShape beamlist_x_parent_id_shape;
        beamlist_x_parent_id_shape.AddDim(batch_size);
        beamlist_x_parent_id_shape.AddDim(x_factor);
        Tensor beamlist_x_parent_id_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_INT32, beamlist_x_parent_id_shape, &beamlist_x_parent_id_t));

        TensorShape beamlist_duration_shape;
        beamlist_duration_shape.AddDim(batch_size);
        beamlist_duration_shape.AddDim(duration_length);
        beamlist_duration_shape.AddDim(beamlist_length);
        Tensor beamlist_duration_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_FLOAT, beamlist_duration_shape, &beamlist_duration_t));

        TensorShape beamlist_x_duration_shape;
        beamlist_x_duration_shape.AddDim(batch_size);
        beamlist_x_duration_shape.AddDim(duration_length);
        beamlist_x_duration_shape.AddDim(x_factor);
        Tensor beamlist_x_duration_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_FLOAT, beamlist_x_duration_shape, &beamlist_x_duration_t));

        TensorShape beamlist_score_shape;
        beamlist_score_shape.AddDim(batch_size);
        beamlist_score_shape.AddDim(beamlist_length);
        Tensor beamlist_score_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_FLOAT, beamlist_score_shape, &beamlist_score_t));

        TensorShape beamlist_x_score_shape;
        beamlist_x_score_shape.AddDim(batch_size);
        beamlist_x_score_shape.AddDim(x_factor);
        Tensor beamlist_x_score_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_FLOAT, beamlist_x_score_shape, &beamlist_x_score_t));

        TensorShape beamlist_kmer_shape;
        beamlist_kmer_shape.AddDim(batch_size);
        beamlist_kmer_shape.AddDim(block_length);
        beamlist_kmer_shape.AddDim(beamlist_length);
        Tensor beamlist_kmer_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_INT32, beamlist_kmer_shape, &beamlist_kmer_t));

        TensorShape beamlist_x_kmer_shape;
        beamlist_x_kmer_shape.AddDim(batch_size);
        beamlist_x_kmer_shape.AddDim(x_factor);
        Tensor beamlist_x_kmer_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_INT32, beamlist_x_kmer_shape, &beamlist_x_kmer_t));

        TensorShape merge_id_shape;
        merge_id_shape.AddDim(batch_size);
        merge_id_shape.AddDim(x_factor);
        Tensor merge_id_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_INT32, merge_id_shape, &merge_id_t));

        TensorShape list_pos_shape;
        list_pos_shape.AddDim(batch_size);
        list_pos_shape.AddDim(x_factor);
        Tensor list_pos_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_INT32, list_pos_shape, &list_pos_t));

        TensorShape traceback_shape;
        traceback_shape.AddDim(batch_size);
        traceback_shape.AddDim(block_length);
        traceback_shape.AddDim(beamlist_length);
        Tensor traceback_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_INT32, traceback_shape, &traceback_t));

        TensorShape traceback_x_shape;
        traceback_x_shape.AddDim(batch_size);
        traceback_x_shape.AddDim(x_factor);
        Tensor traceback_x_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_INT32, traceback_x_shape, &traceback_x_t));

        //The next complies, so it will be the base for moving forward
        auto dev = context->eigen_device<Eigen::GpuDevice>();
        auto stream = dev.stream();

        dnaseq_beam_gpu(stream,
            (float*)nn_prior_t.data(), (int32_t*)output_t->data(),
            (float*)duration_probability_t.data(), (float*)tail_factor_t.data(), (float*)transition_probability_t.data(),
            (int32_t*)beamlist_current_id_t.data(), (int32_t*)beamlist_x_current_id_t.data(),
            (int32_t*)beamlist_parent_id_t.data(), (int32_t*)beamlist_x_parent_id_t.data(),
            (int32_t*)beamlist_kmer_t.data(), (int32_t*)beamlist_x_kmer_t.data(),
            (float*)beamlist_duration_t.data(), (float*)beamlist_x_duration_t.data(),
            (float*)beamlist_score_t.data(), (float*)beamlist_x_score_t.data(),
            (int32_t*)merge_id_t.data(), (int32_t*)list_pos_t.data(),
            (int32_t*)traceback_t.data(), (int32_t*)traceback_x_t.data(),
            block_length, kmer_length, beamlist_length, batch_size, duration_length);
    }
    private:
        int number_of_beams_;
};

// This is the brute-force primer search kernel.
// Given an entire read (normalized), it should output a single score.
class DnaseqBeamPrimerSearchBrute : public OpKernel {
public:
    explicit DnaseqBeamPrimerSearchBrute(OpKernelConstruction* context) : OpKernel(context) {
        OP_REQUIRES_OK(context, context->GetAttr("number_of_beams", &number_of_beams_));
    }

    void Compute(OpKernelContext* context) override {
        // Check the number of input vectors
        DCHECK_EQ(5, context->num_inputs());

        // Obtain input tensors
        const Tensor& nn_prior_t = context->input(0);
        const Tensor& duration_probability_t = context->input(1);
        const Tensor& tail_factor_t = context->input(2);
        const Tensor& transition_probability_t = context->input(3);
        const Tensor& primer_t = context->input(4); // primer input

        // kmer dependent dimension sizes
        int kmer_length = 5;
        int num_kmers = 1 << (2 * kmer_length);
        int beamlist_length = number_of_beams_;
        int sortlist_length = 1;

        // altered 5 * beamlist_length to 3 * beamlist_length (either dwell, or transition to next primer, or new primer starting location)
        for (int k = 2 * beamlist_length - 1; k > 0; k >>= 1) { // Find minimum length for sorting expanded beam list
            sortlist_length <<= 1;
        }
        int x_factor = sortlist_length > num_kmers ? sortlist_length : num_kmers; //AB

        // Input tensor shape verifications
        TensorShape nn_prior_shape = nn_prior_t.shape();
        DCHECK_EQ(nn_prior_shape.dims(), 3);
        TensorShape duration_probability_shape = duration_probability_t.shape();
        DCHECK_EQ(duration_probability_shape.dims(), 2);
        TensorShape tail_factor_shape = tail_factor_t.shape();
        DCHECK_EQ(tail_factor_shape.dims(), 1);
        TensorShape transition_probability_shape = transition_probability_t.shape();
        DCHECK_EQ(transition_probability_shape.dims(), 2);
        TensorShape primer_shape = primer_t.shape(); // checking primer_t shape
        DCHECK_EQ(primer_shape.dims(), 1);

        int batch_size = nn_prior_shape.dim_size(0);
        DCHECK_EQ(batch_size, duration_probability_shape.dim_size(0));
        DCHECK_EQ(batch_size, tail_factor_shape.dim_size(0));

        DCHECK_EQ(4, transition_probability_shape.dim_size(0));
        DCHECK_EQ(num_kmers, transition_probability_shape.dim_size(1));

        int block_length = nn_prior_shape.dim_size(1);
        int duration_length = duration_probability_shape.dim_size(1);
        int primer_length = primer_shape.dim_size(0); // get length of primer

        // Let user know we are here
        //printf("Primer search called\n");
        //printf(" batch size : %d\n", batch_size);
        //printf(" block length : %d\n", block_length);
        //printf(" duration length : %d\n", duration_length);
        //printf(" primer length : %d\n", primer_length);

        // Create output tensor
        TensorShape output_shape; // changed so the output is a single float32 (no extra dimensions)
        output_shape.AddDim(batch_size);
        output_shape.AddDim(block_length); // AB changed beamlist_length to block_length (should be -kmer_length+1)

        Tensor* scores_t = nullptr;
        OP_REQUIRES_OK(context, context->allocate_output(1, output_shape, &scores_t));

        // Create temporary tensors for calculations
        TensorShape beamlist_current_id_shape;
        beamlist_current_id_shape.AddDim(batch_size);
        beamlist_current_id_shape.AddDim(beamlist_length);
        Tensor beamlist_current_id_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_INT32, beamlist_current_id_shape, &beamlist_current_id_t));

        TensorShape beamlist_x_current_id_shape;
        beamlist_x_current_id_shape.AddDim(batch_size);
        beamlist_x_current_id_shape.AddDim(x_factor);
        Tensor beamlist_x_current_id_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_INT32, beamlist_x_current_id_shape, &beamlist_x_current_id_t));

        TensorShape beamlist_parent_id_shape;
        beamlist_parent_id_shape.AddDim(batch_size);
        beamlist_parent_id_shape.AddDim(beamlist_length);
        Tensor beamlist_parent_id_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_INT32, beamlist_parent_id_shape, &beamlist_parent_id_t));

        TensorShape beamlist_x_parent_id_shape;
        beamlist_x_parent_id_shape.AddDim(batch_size);
        beamlist_x_parent_id_shape.AddDim(x_factor);
        Tensor beamlist_x_parent_id_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_INT32, beamlist_x_parent_id_shape, &beamlist_x_parent_id_t));

        // AB: Creating tensors for outer-state-seq length of each beam
        TensorShape beamlist_kmer_seq_len_shape;
        beamlist_kmer_seq_len_shape.AddDim(batch_size);
        beamlist_kmer_seq_len_shape.AddDim(beamlist_length);
        Tensor beamlist_kmer_seq_len_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_UINT32, beamlist_kmer_seq_len_shape, &beamlist_kmer_seq_len_t));

        TensorShape beamlist_kmer_seq_len_x_shape;
        beamlist_kmer_seq_len_x_shape.AddDim(batch_size);
        beamlist_kmer_seq_len_x_shape.AddDim(x_factor);
        Tensor beamlist_kmer_seq_len_x_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_UINT32, beamlist_kmer_seq_len_x_shape, &beamlist_kmer_seq_len_x_t));

        // AB: Creating tensors for storing starting positions of the primer sequence of each beam
        TensorShape beamlist_start_pos_shape;
        beamlist_start_pos_shape.AddDim(batch_size);
        beamlist_start_pos_shape.AddDim(beamlist_length);
        Tensor beamlist_start_pos_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_UINT32, beamlist_start_pos_shape, &beamlist_start_pos_t));

        TensorShape beamlist_start_pos_x_shape;
        beamlist_start_pos_x_shape.AddDim(batch_size);
        beamlist_start_pos_x_shape.AddDim(x_factor);
        Tensor beamlist_start_pos_x_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_UINT32, beamlist_start_pos_x_shape, &beamlist_start_pos_x_t));

        // AB: Creating tensors for identifying if a beam is a fresh root or not
        TensorShape beamlist_is_root_shape;
        beamlist_is_root_shape.AddDim(batch_size);
        beamlist_is_root_shape.AddDim(beamlist_length);
        Tensor beamlist_is_root_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_BOOL, beamlist_is_root_shape, &beamlist_is_root_t));

        TensorShape beamlist_is_root_x_shape;
        beamlist_is_root_x_shape.AddDim(batch_size);
        beamlist_is_root_x_shape.AddDim(x_factor);
        Tensor beamlist_is_root_x_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_BOOL, beamlist_is_root_x_shape, &beamlist_is_root_x_t));

        TensorShape beamlist_duration_shape;
        beamlist_duration_shape.AddDim(batch_size);
        beamlist_duration_shape.AddDim(duration_length);
        beamlist_duration_shape.AddDim(beamlist_length);
        Tensor beamlist_duration_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_FLOAT, beamlist_duration_shape, &beamlist_duration_t));

        TensorShape beamlist_x_duration_shape;
        beamlist_x_duration_shape.AddDim(batch_size); // AB change batch_size to beamlist_length????
        beamlist_x_duration_shape.AddDim(duration_length);
        beamlist_x_duration_shape.AddDim(x_factor);
        Tensor beamlist_x_duration_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_FLOAT, beamlist_x_duration_shape, &beamlist_x_duration_t));

        TensorShape beamlist_score_shape;
        beamlist_score_shape.AddDim(batch_size);
        beamlist_score_shape.AddDim(beamlist_length);
        Tensor beamlist_score_t, beamlist_score_norm_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_FLOAT, beamlist_score_shape, &beamlist_score_t));
        OP_REQUIRES_OK(context, context->allocate_temp(DT_FLOAT, beamlist_score_shape, &beamlist_score_norm_t));

        TensorShape beamlist_x_score_shape;
        beamlist_x_score_shape.AddDim(batch_size);
        beamlist_x_score_shape.AddDim(x_factor);
        Tensor beamlist_x_score_t, beamlist_x_score_norm_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_FLOAT, beamlist_x_score_shape, &beamlist_x_score_t));
        OP_REQUIRES_OK(context, context->allocate_temp(DT_FLOAT, beamlist_x_score_shape, &beamlist_x_score_norm_t));

        TensorShape beamlist_kmer_shape;
        beamlist_kmer_shape.AddDim(batch_size);
        beamlist_kmer_shape.AddDim(block_length);
        beamlist_kmer_shape.AddDim(beamlist_length);
        Tensor beamlist_kmer_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_INT32, beamlist_kmer_shape, &beamlist_kmer_t));

        TensorShape beamlist_x_kmer_shape;
        beamlist_x_kmer_shape.AddDim(batch_size);
        beamlist_x_kmer_shape.AddDim(x_factor);
        Tensor beamlist_x_kmer_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_INT32, beamlist_x_kmer_shape, &beamlist_x_kmer_t));

        TensorShape merge_id_shape;
        merge_id_shape.AddDim(batch_size);
        merge_id_shape.AddDim(x_factor);
        Tensor merge_id_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_INT32, merge_id_shape, &merge_id_t));

        TensorShape list_pos_shape;
        list_pos_shape.AddDim(batch_size);
        list_pos_shape.AddDim(x_factor);
        Tensor list_pos_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_INT32, list_pos_shape, &list_pos_t));

        //The next complies, so it will be the base for moving forward
        auto dev = context->eigen_device<Eigen::GpuDevice>();
        auto stream = dev.stream();

        // changes made: passed primer_t and changed output type
        // indices_t & scores_t will contain the outputs.
        dnaseq_beam_primer_search_brute_gpu(stream,
            (float*)nn_prior_t.data(), (float*)scores_t->data(),
            (float*)duration_probability_t.data(), (float*)tail_factor_t.data(), (float*)transition_probability_t.data(),
            (int32_t*)primer_t.data(), primer_length,
            (int32_t*)beamlist_current_id_t.data(), (int32_t*)beamlist_x_current_id_t.data(),
            (int32_t*)beamlist_parent_id_t.data(), (int32_t*)beamlist_x_parent_id_t.data(),
            (int32_t*)beamlist_kmer_seq_len_t.data(), (int32_t*) beamlist_kmer_seq_len_x_t.data(),
            (int32_t*)beamlist_start_pos_t.data(), (int32_t*) beamlist_start_pos_x_t.data(),
            (bool*)beamlist_is_root_t.data(), (bool*) beamlist_is_root_x_t.data(),
            (int32_t*)beamlist_kmer_t.data(), (int32_t*)beamlist_x_kmer_t.data(),
            (float*)beamlist_duration_t.data(), (float*)beamlist_x_duration_t.data(),
            (float*)beamlist_score_t.data(), (float*)beamlist_x_score_t.data(),
            (float*)beamlist_score_norm_t.data(), (float*)beamlist_x_score_norm_t.data(),
            (int32_t*)merge_id_t.data(), (int32_t*)list_pos_t.data(),
            block_length, kmer_length, beamlist_length, batch_size, duration_length);
    }
    private:
        int number_of_beams_;
};


// This is the class for the primer search algorithm, that accepts a signal (normalized)
// of length `segment_length + max_num_primer_samples`, and starts computing probability
// that a given primer starts at a specific starting position, which  is in the range
// (0, segment_length - 1). These starting positions will be examined in parallel.
// Each beam entry will comprise a starting position and a log-probability score.
// Output: two vectors of length = number of beams.
// The first is a vector of starting positions, the second being a vector of primer search scores.
// indices_t & scores_t will hold these outputs.
class DnaseqBeamPrimerSearch : public OpKernel {
public:
    explicit DnaseqBeamPrimerSearch(OpKernelConstruction* context) : OpKernel(context) {
        OP_REQUIRES_OK(context, context->GetAttr("number_of_beams", &number_of_beams_));
    }

    void Compute(OpKernelContext* context) override {
        // Check the number of input vectors
        DCHECK_EQ(5, context->num_inputs());

        // Obtain input tensors
        const Tensor& nn_prior_t = context->input(0);
        const Tensor& duration_probability_t = context->input(1);
        const Tensor& tail_factor_t = context->input(2);
        const Tensor& transition_probability_t = context->input(3);
        const Tensor& primer_t = context->input(4); // primer input

        // kmer dependent dimension sizes
        int kmer_length = 5;
        int num_kmers = 1 << (2 * kmer_length);
        int beamlist_length = number_of_beams_;
        int sortlist_length = 1;

        // 2 * beamlist_length (either dwell, or transition to next primer)
        for (int k = 2 * beamlist_length - 1; k > 0; k >>= 1) {
            // Find minimum length for sorting expanded beam list
            sortlist_length <<= 1;
        }
        int x_factor = sortlist_length;

        // Input tensor shape verifications
        TensorShape nn_prior_shape = nn_prior_t.shape();
        DCHECK_EQ(nn_prior_shape.dims(), 3);
        TensorShape duration_probability_shape = duration_probability_t.shape();
        DCHECK_EQ(duration_probability_shape.dims(), 2);
        TensorShape tail_factor_shape = tail_factor_t.shape();
        DCHECK_EQ(tail_factor_shape.dims(), 1);
        TensorShape transition_probability_shape = transition_probability_t.shape();
        DCHECK_EQ(transition_probability_shape.dims(), 2);
        TensorShape primer_shape = primer_t.shape(); // checking primer_t shape
        DCHECK_EQ(primer_shape.dims(), 2);

        int batch_size = nn_prior_shape.dim_size(0);
        DCHECK_EQ(batch_size, duration_probability_shape.dim_size(0));
        DCHECK_EQ(batch_size, tail_factor_shape.dim_size(0));
        DCHECK_EQ(batch_size, primer_shape.dim_size(0));

        DCHECK_EQ(4, transition_probability_shape.dim_size(0));
        DCHECK_EQ(num_kmers, transition_probability_shape.dim_size(1));

        int block_length = nn_prior_shape.dim_size(1);
        int duration_length = duration_probability_shape.dim_size(1);
        int primer_length = primer_shape.dim_size(1); // get length of primer

        // Let user know we are here
        //printf("Primer search called\n");
        //printf(" batch size : %d\n", batch_size);
        //printf(" block length : %d\n", block_length);
        //printf(" duration length : %d\n", duration_length);
        //printf(" primer length : %d\n", primer_length);

        // -------------------- Create output tensors -----------------------
        TensorShape output_shape;
        output_shape.AddDim(batch_size);
        output_shape.AddDim(block_length);

        Tensor* scores_t = nullptr;
        OP_REQUIRES_OK(context, context->allocate_output(0, output_shape, &scores_t));

        //-------------------------------------------------------------------

        // Create temporary tensors for calculations
        TensorShape beamlist_current_id_shape;
        beamlist_current_id_shape.AddDim(batch_size);
        beamlist_current_id_shape.AddDim(beamlist_length);
        Tensor beamlist_current_id_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_INT32, beamlist_current_id_shape, &beamlist_current_id_t));

        TensorShape beamlist_x_current_id_shape;
        beamlist_x_current_id_shape.AddDim(batch_size);
        beamlist_x_current_id_shape.AddDim(x_factor);
        Tensor beamlist_x_current_id_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_INT32, beamlist_x_current_id_shape, &beamlist_x_current_id_t));

        TensorShape beamlist_parent_id_shape;
        beamlist_parent_id_shape.AddDim(batch_size);
        beamlist_parent_id_shape.AddDim(beamlist_length);
        Tensor beamlist_parent_id_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_INT32, beamlist_parent_id_shape, &beamlist_parent_id_t));

        TensorShape beamlist_x_parent_id_shape;
        beamlist_x_parent_id_shape.AddDim(batch_size);
        beamlist_x_parent_id_shape.AddDim(x_factor);
        Tensor beamlist_x_parent_id_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_INT32, beamlist_x_parent_id_shape, &beamlist_x_parent_id_t));

        // AB: Creating tensors for outer-state-seq length of each beam
        TensorShape beamlist_kmer_seq_len_shape;
        beamlist_kmer_seq_len_shape.AddDim(batch_size);
        beamlist_kmer_seq_len_shape.AddDim(beamlist_length);
        Tensor beamlist_kmer_seq_len_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_UINT32, beamlist_kmer_seq_len_shape, &beamlist_kmer_seq_len_t));

        TensorShape beamlist_kmer_seq_len_x_shape;
        beamlist_kmer_seq_len_x_shape.AddDim(batch_size);
        beamlist_kmer_seq_len_x_shape.AddDim(x_factor);
        Tensor beamlist_kmer_seq_len_x_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_UINT32, beamlist_kmer_seq_len_x_shape, &beamlist_kmer_seq_len_x_t));

        // AB: Creating tensors for storing starting positions of the primer sequence of each beam
        TensorShape beamlist_start_pos_shape;
        beamlist_start_pos_shape.AddDim(batch_size);
        beamlist_start_pos_shape.AddDim(beamlist_length);
        Tensor beamlist_start_pos_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_UINT32, beamlist_start_pos_shape, &beamlist_start_pos_t));

        TensorShape beamlist_start_pos_x_shape;
        beamlist_start_pos_x_shape.AddDim(batch_size);
        beamlist_start_pos_x_shape.AddDim(x_factor);
        Tensor beamlist_start_pos_x_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_UINT32, beamlist_start_pos_x_shape, &beamlist_start_pos_x_t));

        TensorShape beamlist_duration_shape;
        beamlist_duration_shape.AddDim(batch_size);
        beamlist_duration_shape.AddDim(duration_length);
        beamlist_duration_shape.AddDim(beamlist_length);
        Tensor beamlist_duration_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_FLOAT, beamlist_duration_shape, &beamlist_duration_t));

        TensorShape beamlist_x_duration_shape;
        beamlist_x_duration_shape.AddDim(batch_size); // change batch_size to beamlist_length????
        beamlist_x_duration_shape.AddDim(duration_length);
        beamlist_x_duration_shape.AddDim(x_factor);
        Tensor beamlist_x_duration_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_FLOAT, beamlist_x_duration_shape, &beamlist_x_duration_t));

        TensorShape beamlist_score_shape;
        beamlist_score_shape.AddDim(batch_size);
        beamlist_score_shape.AddDim(beamlist_length);
        Tensor beamlist_score_t, beamlist_score_norm_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_FLOAT, beamlist_score_shape, &beamlist_score_t));
        OP_REQUIRES_OK(context, context->allocate_temp(DT_FLOAT, beamlist_score_shape, &beamlist_score_norm_t));

        TensorShape beamlist_x_score_shape;
        beamlist_x_score_shape.AddDim(batch_size);
        beamlist_x_score_shape.AddDim(x_factor);
        Tensor beamlist_x_score_t, beamlist_x_score_norm_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_FLOAT, beamlist_x_score_shape, &beamlist_x_score_t));
        OP_REQUIRES_OK(context, context->allocate_temp(DT_FLOAT, beamlist_x_score_shape, &beamlist_x_score_norm_t));

        TensorShape beamlist_kmer_shape;
        beamlist_kmer_shape.AddDim(batch_size);
        beamlist_kmer_shape.AddDim(block_length);
        beamlist_kmer_shape.AddDim(beamlist_length);
        Tensor beamlist_kmer_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_INT32, beamlist_kmer_shape, &beamlist_kmer_t));

        TensorShape beamlist_x_kmer_shape;
        beamlist_x_kmer_shape.AddDim(batch_size);
        beamlist_x_kmer_shape.AddDim(x_factor);
        Tensor beamlist_x_kmer_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_INT32, beamlist_x_kmer_shape, &beamlist_x_kmer_t));

        TensorShape merge_id_shape;
        merge_id_shape.AddDim(batch_size);
        merge_id_shape.AddDim(x_factor);
        Tensor merge_id_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_INT32, merge_id_shape, &merge_id_t));

        TensorShape list_pos_shape;
        list_pos_shape.AddDim(batch_size);
        list_pos_shape.AddDim(x_factor);
        Tensor list_pos_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_INT32, list_pos_shape, &list_pos_t));

        //The next complies, so it will be the base for moving forward
        auto dev = context->eigen_device<Eigen::GpuDevice>();
        auto stream = dev.stream();

        // changes made: passed primer_t and changed output type
        // indices_t & scores_t will contain the outputs.
        dnaseq_beam_primer_search_gpu(stream,
                                          (float*)nn_prior_t.data(), (float*)scores_t->data(),
                                          (float*)duration_probability_t.data(), (float*)tail_factor_t.data(),
                                          (float*)transition_probability_t.data(),
                                          (int32_t*)primer_t.data(), primer_length,
                                          (int32_t*)beamlist_current_id_t.data(), (int32_t*)beamlist_x_current_id_t.data(),
                                          (int32_t*)beamlist_parent_id_t.data(), (int32_t*)beamlist_x_parent_id_t.data(),
                                          (int32_t*)beamlist_kmer_seq_len_t.data(), (int32_t*) beamlist_kmer_seq_len_x_t.data(),
                                          (int32_t*)beamlist_start_pos_t.data(), (int32_t*) beamlist_start_pos_x_t.data(),
                                          (int32_t*)beamlist_kmer_t.data(), (int32_t*)beamlist_x_kmer_t.data(),
                                          (float*)beamlist_duration_t.data(), (float*)beamlist_x_duration_t.data(),
                                          (float*)beamlist_score_t.data(), (float*)beamlist_x_score_t.data(),
                                          (float*)beamlist_score_norm_t.data(), (float*)beamlist_x_score_norm_t.data(),
                                          (int32_t*)merge_id_t.data(), (int32_t*)list_pos_t.data(),
                                          block_length, kmer_length, beamlist_length, batch_size, duration_length);
    }
private:
    int number_of_beams_;
};

class DnaseqBeamDecoderConv : public OpKernel {
public:
    explicit DnaseqBeamDecoderConv(OpKernelConstruction* context) : OpKernel(context) {
        OP_REQUIRES_OK(context, context->GetAttr("number_of_beams", &number_of_beams_));
    }

    void Compute(OpKernelContext* context) override {

        // Check the number of input vectors
       DCHECK_EQ(14, context->num_inputs());

        // Obtain input tensors
        const Tensor& nn_prior_t = context->input(0);
        const Tensor& duration_probability_t = context->input(1);
        const Tensor& tail_factor_t = context->input(2);
        const Tensor& transition_probability_t = context->input(3);
        const Tensor& fwd_primer_t = context->input(4); // primer input
        const Tensor& bck_primer_t = context->input(5); // primer input
        const Tensor& offset_t = context->input(6); // offset input

        const Tensor& params_t = context->input(7); // contains c, num_states, num_term_symbols
        const Tensor& numInputs_t = context->input(8); // number of inputs at each trellis section

        const Tensor& allowed_edges_t = context->input(9);
        const Tensor& term_cs_t = context->input(10);
        const Tensor& term_inp_t = context->input(11);
        const Tensor& term_ns_t = context->input(12);
        const Tensor& term_offsets_t = context->input(13);

        // kmer dependent dimension sizes
        int kmer_length = 5;
        int num_kmers = 1 << (2 * kmer_length);
        int beamlist_length = number_of_beams_;
        int sortlist_length = 1;
        for (int k = 5 * beamlist_length - 1; k > 0; k >>= 1) { // Find minimum length for sorting expanded beam list
            sortlist_length <<= 1;
        }
        int x_factor = sortlist_length;

        // ------------ Input tensor shape verifications ---------------------
        TensorShape nn_prior_shape = nn_prior_t.shape();
        DCHECK_EQ(nn_prior_shape.dims(), 3);

        TensorShape duration_probability_shape = duration_probability_t.shape();
        DCHECK_EQ(duration_probability_shape.dims(), 2);

        TensorShape tail_factor_shape = tail_factor_t.shape();
        DCHECK_EQ(tail_factor_shape.dims(), 1);

        TensorShape transition_probability_shape = transition_probability_t.shape();
        DCHECK_EQ(transition_probability_shape.dims(), 2);

        TensorShape fwd_primer_shape = fwd_primer_t.shape(); // checking primer_t shape
        DCHECK_EQ(fwd_primer_shape.dims(), 2);

        TensorShape bck_primer_shape = bck_primer_t.shape(); // checking primer_t shape
        DCHECK_EQ(bck_primer_shape.dims(), 2);

        TensorShape offset_shape = offset_t.shape(); // checking offset_t shape
        DCHECK_EQ(offset_shape.dims(), 2);

        TensorShape params_shape = params_t.shape(); // checking offset_t shape
        DCHECK_EQ(params_shape.dims(), 1);

        TensorShape num_inputs_shape = numInputs_t.shape();
        DCHECK_EQ(num_inputs_shape.dims(), 1);

        TensorShape allowed_edges_shape = allowed_edges_t.shape();
        DCHECK_EQ(allowed_edges_shape.dims(), 1);

        TensorShape term_cs_shape = term_cs_t.shape();
        DCHECK_EQ(term_cs_shape.dims(), 1);

        TensorShape term_inp_shape = term_inp_t.shape();
        DCHECK_EQ(term_inp_shape.dims(), 1);

        TensorShape term_ns_shape = term_ns_t.shape();
        DCHECK_EQ(term_ns_shape.dims(), 1);

        TensorShape term_offsets_shape = term_offsets_t.shape();
        DCHECK_EQ(term_offsets_shape.dims(), 1);

        // --------------------------------------------------------------------------

        int batch_size = nn_prior_shape.dim_size(0);
        DCHECK_EQ(batch_size, duration_probability_shape.dim_size(0));
        DCHECK_EQ(batch_size, tail_factor_shape.dim_size(0));
        DCHECK_EQ(batch_size, fwd_primer_shape.dim_size(0));
        DCHECK_EQ(batch_size, bck_primer_shape.dim_size(0));
        DCHECK_EQ(batch_size, offset_shape.dim_size(0));

        DCHECK_EQ(fwd_primer_shape.dim_size(1), bck_primer_shape.dim_size(1));
        DCHECK_EQ(4, transition_probability_shape.dim_size(0));
        DCHECK_EQ(num_kmers, transition_probability_shape.dim_size(1));
        //DCHECK_EQ(c, num_inputs_shape.dim_size(0));

        int block_length = nn_prior_shape.dim_size(1);
        int duration_length = duration_probability_shape.dim_size(1);
        int primer_length = fwd_primer_shape.dim_size(1); // get length of primer
        int cw_length = offset_shape.dim_size(1); // get length of offset to codeword
        int target_kmer_length = cw_length + 2 * primer_length - kmer_length + 1;

        // Let user know we are here
        /*printf("Decoder called\n");
        printf(" batch size : %d\n", batch_size);
        printf(" block length : %d\n", block_length);
        printf(" primer length : %d\n", primer_length);
        printf(" cw length : %d\n", cw_length);*/
        //printf(" duration length : %d\n", duration_length);

        // Create output tensor
        TensorShape output_shape;
        output_shape.AddDim(batch_size);
        output_shape.AddDim(target_kmer_length);
        Tensor* output_t = nullptr;
        OP_REQUIRES_OK(context, context->allocate_output(0, output_shape, &output_t));

        TensorShape output_score_shape; // codeword probability scores
        output_score_shape.AddDim(batch_size);
        Tensor* output_score_t = nullptr;
        OP_REQUIRES_OK(context, context->allocate_output(1, output_score_shape, &output_score_t));

        TensorShape output_num_scores_shape; // number of computations performed
        output_num_scores_shape.AddDim(batch_size);
        Tensor* output_num_scores_t = nullptr;
        OP_REQUIRES_OK(context, context->allocate_output(2, output_num_scores_shape, &output_num_scores_t));
        
        // Create temporary tensors for calculations
        TensorShape beamlist_current_id_shape;
        beamlist_current_id_shape.AddDim(batch_size);
        beamlist_current_id_shape.AddDim(beamlist_length);
        Tensor beamlist_current_id_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_INT32, beamlist_current_id_shape, &beamlist_current_id_t));

        TensorShape beamlist_x_current_id_shape;
        beamlist_x_current_id_shape.AddDim(batch_size);
        beamlist_x_current_id_shape.AddDim(x_factor);
        Tensor beamlist_x_current_id_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_INT32, beamlist_x_current_id_shape, &beamlist_x_current_id_t));

        TensorShape beamlist_parent_id_shape;
        beamlist_parent_id_shape.AddDim(batch_size);
        beamlist_parent_id_shape.AddDim(beamlist_length);
        Tensor beamlist_parent_id_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_INT32, beamlist_parent_id_shape, &beamlist_parent_id_t));

        TensorShape beamlist_x_parent_id_shape;
        beamlist_x_parent_id_shape.AddDim(batch_size);
        beamlist_x_parent_id_shape.AddDim(x_factor);
        Tensor beamlist_x_parent_id_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_INT32, beamlist_x_parent_id_shape, &beamlist_x_parent_id_t));

        // AB: Creating tensors for storing length of each beam
        TensorShape beamlist_kmer_seq_len_shape;
        beamlist_kmer_seq_len_shape.AddDim(batch_size);
        beamlist_kmer_seq_len_shape.AddDim(beamlist_length);
        Tensor beamlist_kmer_seq_len_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_UINT32, beamlist_kmer_seq_len_shape, &beamlist_kmer_seq_len_t));

        TensorShape beamlist_kmer_seq_len_x_shape;
        beamlist_kmer_seq_len_x_shape.AddDim(batch_size);
        beamlist_kmer_seq_len_x_shape.AddDim(x_factor);
        Tensor beamlist_kmer_seq_len_x_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_UINT32, beamlist_kmer_seq_len_x_shape, &beamlist_kmer_seq_len_x_t));

        // Creating tensors for syndrome_state
        TensorShape beamlist_syndrome_state_shape;
        beamlist_syndrome_state_shape.AddDim(batch_size);
        beamlist_syndrome_state_shape.AddDim(beamlist_length);
        Tensor beamlist_syndrome_state_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_UINT32, beamlist_syndrome_state_shape, &beamlist_syndrome_state_t));

        TensorShape beamlist_syndrome_state_x_shape;
        beamlist_syndrome_state_x_shape.AddDim(batch_size);
        beamlist_syndrome_state_x_shape.AddDim(x_factor);
        Tensor beamlist_syndrome_state_x_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_UINT32, beamlist_syndrome_state_x_shape, &beamlist_syndrome_state_x_t));

        TensorShape beamlist_duration_shape;
        beamlist_duration_shape.AddDim(batch_size);
        beamlist_duration_shape.AddDim(duration_length);
        beamlist_duration_shape.AddDim(beamlist_length);
        Tensor beamlist_duration_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_FLOAT, beamlist_duration_shape, &beamlist_duration_t));

        TensorShape beamlist_x_duration_shape;
        beamlist_x_duration_shape.AddDim(batch_size);
        beamlist_x_duration_shape.AddDim(duration_length);
        beamlist_x_duration_shape.AddDim(x_factor);
        Tensor beamlist_x_duration_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_FLOAT, beamlist_x_duration_shape, &beamlist_x_duration_t));

        TensorShape beamlist_score_shape;
        beamlist_score_shape.AddDim(batch_size);
        beamlist_score_shape.AddDim(beamlist_length);
        Tensor beamlist_score_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_FLOAT, beamlist_score_shape, &beamlist_score_t));

        TensorShape beamlist_x_score_shape;
        beamlist_x_score_shape.AddDim(batch_size);
        beamlist_x_score_shape.AddDim(x_factor);
        Tensor beamlist_x_score_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_FLOAT, beamlist_x_score_shape, &beamlist_x_score_t));

        TensorShape beamlist_kmer_shape;
        beamlist_kmer_shape.AddDim(batch_size);
        beamlist_kmer_shape.AddDim(block_length);
        beamlist_kmer_shape.AddDim(beamlist_length);
        Tensor beamlist_kmer_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_INT32, beamlist_kmer_shape, &beamlist_kmer_t));

        TensorShape beamlist_x_kmer_shape;
        beamlist_x_kmer_shape.AddDim(batch_size);
        beamlist_x_kmer_shape.AddDim(x_factor);
        Tensor beamlist_x_kmer_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_INT32, beamlist_x_kmer_shape, &beamlist_x_kmer_t));

        TensorShape merge_id_shape;
        merge_id_shape.AddDim(batch_size);
        merge_id_shape.AddDim(x_factor);
        Tensor merge_id_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_INT32, merge_id_shape, &merge_id_t));

        TensorShape list_pos_shape;
        list_pos_shape.AddDim(batch_size);
        list_pos_shape.AddDim(x_factor);
        Tensor list_pos_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_INT32, list_pos_shape, &list_pos_t));

        TensorShape traceback_shape;
        traceback_shape.AddDim(batch_size);
        traceback_shape.AddDim(block_length);
        traceback_shape.AddDim(beamlist_length);
        Tensor traceback_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_INT32, traceback_shape, &traceback_t));

        TensorShape traceback_x_shape;
        traceback_x_shape.AddDim(batch_size);
        traceback_x_shape.AddDim(x_factor);
        Tensor traceback_x_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_INT32, traceback_x_shape, &traceback_x_t));

        //The next complies, so it will be the base for moving forward
        auto dev = context->eigen_device<Eigen::GpuDevice>();
        auto stream = dev.stream();

        //printf("entering gpu kernel");
        // ----------- full ----------
        dnaseq_beam_decoder_conv_gpu(stream,
            (float*)nn_prior_t.data(), (int32_t*)output_t->data(), (float*) output_score_t->data(), (uint64_t*) output_num_scores_t->data(),
            (float*)duration_probability_t.data(), (float*)tail_factor_t.data(), (float*)transition_probability_t.data(),
            (int32_t*)fwd_primer_t.data(), (int32_t*)bck_primer_t.data(), primer_length, (int32_t*)offset_t.data(), cw_length,
            (int32_t*)beamlist_current_id_t.data(), (int32_t*)beamlist_x_current_id_t.data(),
            (int32_t*)beamlist_parent_id_t.data(), (int32_t*)beamlist_x_parent_id_t.data(),
            (int32_t*)beamlist_kmer_seq_len_t.data(), (int32_t*) beamlist_kmer_seq_len_x_t.data(), // tracking beam path lengths
            (uint32_t*) beamlist_syndrome_state_t.data(), (uint32_t*) beamlist_syndrome_state_x_t.data(), // tracking syndrome states
            (int32_t*)params_t.data(), (int32_t*)numInputs_t.data(),
            (uint32_t*) allowed_edges_t.data(), (uint32_t*)term_cs_t.data(), (uint8_t*) term_inp_t.data(), 
            (uint32_t*) term_ns_t.data(), (int32_t*) term_offsets_t.data(),
            (int32_t*)beamlist_kmer_t.data(), (int32_t*)beamlist_x_kmer_t.data(),
            (float*)beamlist_duration_t.data(), (float*)beamlist_x_duration_t.data(),
            (float*)beamlist_score_t.data(), (float*)beamlist_x_score_t.data(),
            (int32_t*)merge_id_t.data(), (int32_t*)list_pos_t.data(),
            (int32_t*)traceback_t.data(), (int32_t*)traceback_x_t.data(),
            block_length, kmer_length, beamlist_length, batch_size, duration_length);
    }
    private:
        int number_of_beams_;
};

class DnaseqBeamDecoderMarker : public OpKernel {
public:
    explicit DnaseqBeamDecoderMarker(OpKernelConstruction* context) : OpKernel(context) {
        OP_REQUIRES_OK(context, context->GetAttr("number_of_beams", &number_of_beams_));
    }

    void Compute(OpKernelContext* context) override {

        // Check the number of input vectors
        DCHECK_EQ(9, context->num_inputs());

        // Obtain input tensors
        const Tensor& nn_prior_t = context->input(0);
        const Tensor& duration_probability_t = context->input(1);
        const Tensor& tail_factor_t = context->input(2);
        const Tensor& transition_probability_t = context->input(3);
        const Tensor& fwd_primer_t = context->input(4);
        const Tensor& bck_primer_t = context->input(5);
        const Tensor& offset_t = context->input(6);

        const Tensor& n_block_t = context->input(7);
        const Tensor& marker_t = context->input(8);

        // kmer dependent dimension sizes
        int kmer_length = 5;
        int num_kmers = 1 << (2 * kmer_length);
        int beamlist_length = number_of_beams_;
        int sortlist_length = 1;
        for (int k = 5 * beamlist_length - 1; k > 0; k >>= 1) {
            // Find minimum length for sorting expanded beam list
            sortlist_length <<= 1;
        }
        int x_factor = sortlist_length;

        // ------------ Input tensor shape verifications ---------------------
        TensorShape nn_prior_shape = nn_prior_t.shape();
        DCHECK_EQ(nn_prior_shape.dims(), 3);

        TensorShape duration_probability_shape = duration_probability_t.shape();
        DCHECK_EQ(duration_probability_shape.dims(), 2);

        TensorShape tail_factor_shape = tail_factor_t.shape();
        DCHECK_EQ(tail_factor_shape.dims(), 1);

        TensorShape transition_probability_shape = transition_probability_t.shape();
        DCHECK_EQ(transition_probability_shape.dims(), 2);

        TensorShape fwd_primer_shape = fwd_primer_t.shape(); // checking primer_t shape
        DCHECK_EQ(fwd_primer_shape.dims(), 2);

        TensorShape bck_primer_shape = bck_primer_t.shape(); // checking primer_t shape
        DCHECK_EQ(bck_primer_shape.dims(), 2);
        DCHECK_EQ(fwd_primer_shape.dim_size(1), bck_primer_shape.dim_size(1));

        TensorShape offset_shape = offset_t.shape(); // checking offset_t shape
        DCHECK_EQ(offset_shape.dims(), 2);

        TensorShape n_block_shape = n_block_t.shape();
        DCHECK_EQ(n_block_shape.dims(), 0);

        TensorShape marker_shape = marker_t.shape();
        DCHECK_EQ(marker_shape.dims(), 1);

        // --------------------------------------------------------------------------

        int batch_size = nn_prior_shape.dim_size(0);
        DCHECK_EQ(batch_size, duration_probability_shape.dim_size(0));
        DCHECK_EQ(batch_size, tail_factor_shape.dim_size(0));
        DCHECK_EQ(batch_size, fwd_primer_shape.dim_size(0));
        DCHECK_EQ(batch_size, bck_primer_shape.dim_size(0));
        DCHECK_EQ(batch_size, offset_shape.dim_size(0));

        DCHECK_EQ(4, transition_probability_shape.dim_size(0));
        DCHECK_EQ(num_kmers, transition_probability_shape.dim_size(1));

        int block_length = nn_prior_shape.dim_size(1);
        int duration_length = duration_probability_shape.dim_size(1);
        int primer_length = fwd_primer_shape.dim_size(1); // get length of primer
        int cw_length = offset_shape.dim_size(1); // get length of offset to codeword (which equals codeword length)
        int target_kmer_length = cw_length + 2 * primer_length - kmer_length + 1;
        int marker_length = marker_shape.dim_size(0); // get length of marker

        // Let user know we are here
        /*printf("Decoder called\n");
        printf(" batch size : %d\n", batch_size);
        printf(" block length : %d\n", block_length);
        printf(" primer length : %d\n", primer_length);
        printf(" cw length : %d\n", cw_length);*/
        //printf(" duration length : %d\n", duration_length);

        // Create output tensor
        TensorShape output_shape;
        output_shape.AddDim(batch_size);
        output_shape.AddDim(target_kmer_length);
        Tensor* output_t = nullptr;
        OP_REQUIRES_OK(context, context->allocate_output(0, output_shape, &output_t));

        TensorShape output_score_shape; // codeword probability scores
        output_score_shape.AddDim(batch_size);
        Tensor* output_score_t = nullptr;
        OP_REQUIRES_OK(context, context->allocate_output(1, output_score_shape, &output_score_t));
        
        TensorShape output_num_scores_shape; // number of computations performed
        output_num_scores_shape.AddDim(batch_size);
        Tensor* output_num_scores_t = nullptr;
        OP_REQUIRES_OK(context, context->allocate_output(2, output_num_scores_shape, &output_num_scores_t));

        // Create temporary tensors for calculations
        TensorShape beamlist_current_id_shape;
        beamlist_current_id_shape.AddDim(batch_size);
        beamlist_current_id_shape.AddDim(beamlist_length);
        Tensor beamlist_current_id_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_INT32, beamlist_current_id_shape, &beamlist_current_id_t));

        TensorShape beamlist_x_current_id_shape;
        beamlist_x_current_id_shape.AddDim(batch_size);
        beamlist_x_current_id_shape.AddDim(x_factor);
        Tensor beamlist_x_current_id_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_INT32, beamlist_x_current_id_shape, &beamlist_x_current_id_t));

        TensorShape beamlist_parent_id_shape;
        beamlist_parent_id_shape.AddDim(batch_size);
        beamlist_parent_id_shape.AddDim(beamlist_length);
        Tensor beamlist_parent_id_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_INT32, beamlist_parent_id_shape, &beamlist_parent_id_t));

        TensorShape beamlist_x_parent_id_shape;
        beamlist_x_parent_id_shape.AddDim(batch_size);
        beamlist_x_parent_id_shape.AddDim(x_factor);
        Tensor beamlist_x_parent_id_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_INT32, beamlist_x_parent_id_shape, &beamlist_x_parent_id_t));

        // AB: Creating tensors for storing length of each beam
        TensorShape beamlist_kmer_seq_len_shape;
        beamlist_kmer_seq_len_shape.AddDim(batch_size);
        beamlist_kmer_seq_len_shape.AddDim(beamlist_length);
        Tensor beamlist_kmer_seq_len_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_UINT32, beamlist_kmer_seq_len_shape, &beamlist_kmer_seq_len_t));

        TensorShape beamlist_kmer_seq_len_x_shape;
        beamlist_kmer_seq_len_x_shape.AddDim(batch_size);
        beamlist_kmer_seq_len_x_shape.AddDim(x_factor);
        Tensor beamlist_kmer_seq_len_x_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_UINT32, beamlist_kmer_seq_len_x_shape, &beamlist_kmer_seq_len_x_t));

        TensorShape beamlist_duration_shape;
        beamlist_duration_shape.AddDim(batch_size);
        beamlist_duration_shape.AddDim(duration_length);
        beamlist_duration_shape.AddDim(beamlist_length);
        Tensor beamlist_duration_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_FLOAT, beamlist_duration_shape, &beamlist_duration_t));

        TensorShape beamlist_x_duration_shape;
        beamlist_x_duration_shape.AddDim(batch_size);
        beamlist_x_duration_shape.AddDim(duration_length);
        beamlist_x_duration_shape.AddDim(x_factor);
        Tensor beamlist_x_duration_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_FLOAT, beamlist_x_duration_shape, &beamlist_x_duration_t));

        TensorShape beamlist_score_shape;
        beamlist_score_shape.AddDim(batch_size);
        beamlist_score_shape.AddDim(beamlist_length);
        Tensor beamlist_score_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_FLOAT, beamlist_score_shape, &beamlist_score_t));

        TensorShape beamlist_x_score_shape;
        beamlist_x_score_shape.AddDim(batch_size);
        beamlist_x_score_shape.AddDim(x_factor);
        Tensor beamlist_x_score_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_FLOAT, beamlist_x_score_shape, &beamlist_x_score_t));

        TensorShape beamlist_kmer_shape;
        beamlist_kmer_shape.AddDim(batch_size);
        beamlist_kmer_shape.AddDim(block_length);
        beamlist_kmer_shape.AddDim(beamlist_length);
        Tensor beamlist_kmer_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_INT32, beamlist_kmer_shape, &beamlist_kmer_t));

        TensorShape beamlist_x_kmer_shape;
        beamlist_x_kmer_shape.AddDim(batch_size);
        beamlist_x_kmer_shape.AddDim(x_factor);
        Tensor beamlist_x_kmer_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_INT32, beamlist_x_kmer_shape, &beamlist_x_kmer_t));

        TensorShape merge_id_shape;
        merge_id_shape.AddDim(batch_size);
        merge_id_shape.AddDim(x_factor);
        Tensor merge_id_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_INT32, merge_id_shape, &merge_id_t));

        TensorShape list_pos_shape;
        list_pos_shape.AddDim(batch_size);
        list_pos_shape.AddDim(x_factor);
        Tensor list_pos_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_INT32, list_pos_shape, &list_pos_t));

        TensorShape traceback_shape;
        traceback_shape.AddDim(batch_size);
        traceback_shape.AddDim(block_length);
        traceback_shape.AddDim(beamlist_length);
        Tensor traceback_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_INT32, traceback_shape, &traceback_t));

        TensorShape traceback_x_shape;
        traceback_x_shape.AddDim(batch_size);
        traceback_x_shape.AddDim(x_factor);
        Tensor traceback_x_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_INT32, traceback_x_shape, &traceback_x_t));

        //The next complies, so it will be the base for moving forward
        auto dev = context->eigen_device<Eigen::GpuDevice>();
        auto stream = dev.stream();

        //printf("entering gpu kernel");
        // ----------- full ----------
        dnaseq_beam_decoder_marker_gpu(stream,
                                     (float*)nn_prior_t.data(), (int32_t*)output_t->data(), (float*) output_score_t->data(), (uint64_t*) output_num_scores_t->data(),
                                     (float*)duration_probability_t.data(), (float*)tail_factor_t.data(), (float*)transition_probability_t.data(),
                                     (int32_t*)fwd_primer_t.data(), (int32_t*)bck_primer_t.data(), primer_length, (int32_t*)offset_t.data(),
                                     cw_length, (int*) n_block_t.data(), marker_length, (int32_t*)marker_t.data(),
                                     (int32_t*)beamlist_current_id_t.data(), (int32_t*)beamlist_x_current_id_t.data(),
                                     (int32_t*)beamlist_parent_id_t.data(), (int32_t*)beamlist_x_parent_id_t.data(),
                                     (int32_t*)beamlist_kmer_seq_len_t.data(), (int32_t*) beamlist_kmer_seq_len_x_t.data(), // tracking beam path lengths
                                     (int32_t*)beamlist_kmer_t.data(), (int32_t*)beamlist_x_kmer_t.data(),
                                     (float*)beamlist_duration_t.data(), (float*)beamlist_x_duration_t.data(),
                                     (float*)beamlist_score_t.data(), (float*)beamlist_x_score_t.data(),
                                     (int32_t*)merge_id_t.data(), (int32_t*)list_pos_t.data(),
                                     (int32_t*)traceback_t.data(), (int32_t*)traceback_x_t.data(),
                                     block_length, kmer_length, beamlist_length, batch_size, duration_length);
    }
private:
    int number_of_beams_;
};

class DnaseqBeamDecoderConvMarker : public OpKernel {
public:
    explicit DnaseqBeamDecoderConvMarker(OpKernelConstruction* context) : OpKernel(context) {
        OP_REQUIRES_OK(context, context->GetAttr("number_of_beams", &number_of_beams_));
    }

    void Compute(OpKernelContext* context) override {

        // Check the number of input vectors
        DCHECK_EQ(16, context->num_inputs());

        // Obtain input tensors
        const Tensor& nn_prior_t = context->input(0);
        const Tensor& duration_probability_t = context->input(1);
        const Tensor& tail_factor_t = context->input(2);
        const Tensor& transition_probability_t = context->input(3);
        const Tensor& fwd_primer_t = context->input(4); // primer input
        const Tensor& bck_primer_t = context->input(5); // primer input
        const Tensor& offset_t = context->input(6); // offset input

        const Tensor& params_t = context->input(7); // contains c, num_states, num_term_symbols
        const Tensor& numInputs_t = context->input(8); // number of inputs at each trellis section

        const Tensor& allowed_edges_t = context->input(9);
        const Tensor& term_cs_t = context->input(10);
        const Tensor& term_inp_t = context->input(11);
        const Tensor& term_ns_t = context->input(12);
        const Tensor& term_offsets_t = context->input(13);

        const Tensor& n_block_t = context->input(14);
        const Tensor& marker_t = context->input(15);

        // kmer dependent dimension sizes
        int kmer_length = 5;
        int num_kmers = 1 << (2 * kmer_length);
        int beamlist_length = number_of_beams_;
        int sortlist_length = 1;
        for (int k = 5 * beamlist_length - 1; k > 0; k >>= 1) { // Find minimum length for sorting expanded beam list
            sortlist_length <<= 1;
        }
        int x_factor = sortlist_length;

        // ------------ Input tensor shape verifications ---------------------
        TensorShape nn_prior_shape = nn_prior_t.shape();
        DCHECK_EQ(nn_prior_shape.dims(), 3);

        TensorShape duration_probability_shape = duration_probability_t.shape();
        DCHECK_EQ(duration_probability_shape.dims(), 2);

        TensorShape tail_factor_shape = tail_factor_t.shape();
        DCHECK_EQ(tail_factor_shape.dims(), 1);

        TensorShape transition_probability_shape = transition_probability_t.shape();
        DCHECK_EQ(transition_probability_shape.dims(), 2);

        TensorShape fwd_primer_shape = fwd_primer_t.shape(); // checking primer_t shape
        DCHECK_EQ(fwd_primer_shape.dims(), 2);

        TensorShape bck_primer_shape = bck_primer_t.shape(); // checking primer_t shape
        DCHECK_EQ(bck_primer_shape.dims(), 2);

        TensorShape offset_shape = offset_t.shape(); // checking offset_t shape
        DCHECK_EQ(offset_shape.dims(), 2);

        TensorShape params_shape = params_t.shape(); // checking offset_t shape
        DCHECK_EQ(params_shape.dims(), 1);

        TensorShape num_inputs_shape = numInputs_t.shape();
        DCHECK_EQ(num_inputs_shape.dims(), 1);

        TensorShape allowed_edges_shape = allowed_edges_t.shape();
        DCHECK_EQ(allowed_edges_shape.dims(), 1);

        TensorShape term_cs_shape = term_cs_t.shape();
        DCHECK_EQ(term_cs_shape.dims(), 1);

        TensorShape term_inp_shape = term_inp_t.shape();
        DCHECK_EQ(term_inp_shape.dims(), 1);

        TensorShape term_ns_shape = term_ns_t.shape();
        DCHECK_EQ(term_ns_shape.dims(), 1);

        TensorShape term_offsets_shape = term_offsets_t.shape();
        DCHECK_EQ(term_offsets_shape.dims(), 1);

        TensorShape n_block_shape = n_block_t.shape();
        DCHECK_EQ(n_block_shape.dims(), 0);

        TensorShape marker_shape = marker_t.shape();
        DCHECK_EQ(marker_shape.dims(), 1);

        // --------------------------------------------------------------------------

        int batch_size = nn_prior_shape.dim_size(0);
        DCHECK_EQ(batch_size, duration_probability_shape.dim_size(0));
        DCHECK_EQ(batch_size, tail_factor_shape.dim_size(0));
        DCHECK_EQ(batch_size, fwd_primer_shape.dim_size(0));
        DCHECK_EQ(batch_size, bck_primer_shape.dim_size(0));
        DCHECK_EQ(batch_size, offset_shape.dim_size(0));

        DCHECK_EQ(fwd_primer_shape.dim_size(1), bck_primer_shape.dim_size(1));
        DCHECK_EQ(4, transition_probability_shape.dim_size(0));
        DCHECK_EQ(num_kmers, transition_probability_shape.dim_size(1));
        //DCHECK_EQ(c, num_inputs_shape.dim_size(0));

        int block_length = nn_prior_shape.dim_size(1);
        int duration_length = duration_probability_shape.dim_size(1);
        int primer_length = fwd_primer_shape.dim_size(1); // get length of primer
        int cw_length = offset_shape.dim_size(1); // get length of offset to codeword
        int target_kmer_length = cw_length + 2 * primer_length - kmer_length + 1;
        int marker_length = marker_shape.dim_size(0); // get length of marker

        // Let user know we are here
        /*printf("Decoder called\n");
        printf(" batch size : %d\n", batch_size);
        printf(" block length : %d\n", block_length);
        printf(" primer length : %d\n", primer_length);
        printf(" cw length : %d\n", cw_length);*/
        //printf(" duration length : %d\n", duration_length);

        // Create output tensor
        TensorShape output_shape;
        output_shape.AddDim(batch_size);
        output_shape.AddDim(target_kmer_length);
        Tensor* output_t = nullptr;
        OP_REQUIRES_OK(context, context->allocate_output(0, output_shape, &output_t));

        TensorShape output_score_shape; // codeword probability scores
        output_score_shape.AddDim(batch_size);
        Tensor* output_score_t = nullptr;
        OP_REQUIRES_OK(context, context->allocate_output(1, output_score_shape, &output_score_t));
        
        TensorShape output_num_scores_shape; // number of computations performed
        output_num_scores_shape.AddDim(batch_size);
        Tensor* output_num_scores_t = nullptr;
        OP_REQUIRES_OK(context, context->allocate_output(2, output_num_scores_shape, &output_num_scores_t));

        // Create temporary tensors for calculations
        TensorShape beamlist_current_id_shape;
        beamlist_current_id_shape.AddDim(batch_size);
        beamlist_current_id_shape.AddDim(beamlist_length);
        Tensor beamlist_current_id_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_INT32, beamlist_current_id_shape, &beamlist_current_id_t));

        TensorShape beamlist_x_current_id_shape;
        beamlist_x_current_id_shape.AddDim(batch_size);
        beamlist_x_current_id_shape.AddDim(x_factor);
        Tensor beamlist_x_current_id_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_INT32, beamlist_x_current_id_shape, &beamlist_x_current_id_t));

        TensorShape beamlist_parent_id_shape;
        beamlist_parent_id_shape.AddDim(batch_size);
        beamlist_parent_id_shape.AddDim(beamlist_length);
        Tensor beamlist_parent_id_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_INT32, beamlist_parent_id_shape, &beamlist_parent_id_t));

        TensorShape beamlist_x_parent_id_shape;
        beamlist_x_parent_id_shape.AddDim(batch_size);
        beamlist_x_parent_id_shape.AddDim(x_factor);
        Tensor beamlist_x_parent_id_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_INT32, beamlist_x_parent_id_shape, &beamlist_x_parent_id_t));

        // AB: Creating tensors for storing length of each beam
        TensorShape beamlist_kmer_seq_len_shape;
        beamlist_kmer_seq_len_shape.AddDim(batch_size);
        beamlist_kmer_seq_len_shape.AddDim(beamlist_length);
        Tensor beamlist_kmer_seq_len_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_UINT32, beamlist_kmer_seq_len_shape, &beamlist_kmer_seq_len_t));

        TensorShape beamlist_kmer_seq_len_x_shape;
        beamlist_kmer_seq_len_x_shape.AddDim(batch_size);
        beamlist_kmer_seq_len_x_shape.AddDim(x_factor);
        Tensor beamlist_kmer_seq_len_x_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_UINT32, beamlist_kmer_seq_len_x_shape, &beamlist_kmer_seq_len_x_t));

        // Creating tensors for syndrome_state
        TensorShape beamlist_syndrome_state_shape;
        beamlist_syndrome_state_shape.AddDim(batch_size);
        beamlist_syndrome_state_shape.AddDim(beamlist_length);
        Tensor beamlist_syndrome_state_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_UINT32, beamlist_syndrome_state_shape, &beamlist_syndrome_state_t));

        TensorShape beamlist_syndrome_state_x_shape;
        beamlist_syndrome_state_x_shape.AddDim(batch_size);
        beamlist_syndrome_state_x_shape.AddDim(x_factor);
        Tensor beamlist_syndrome_state_x_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_UINT32, beamlist_syndrome_state_x_shape, &beamlist_syndrome_state_x_t));

        TensorShape beamlist_duration_shape;
        beamlist_duration_shape.AddDim(batch_size);
        beamlist_duration_shape.AddDim(duration_length);
        beamlist_duration_shape.AddDim(beamlist_length);
        Tensor beamlist_duration_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_FLOAT, beamlist_duration_shape, &beamlist_duration_t));

        TensorShape beamlist_x_duration_shape;
        beamlist_x_duration_shape.AddDim(batch_size);
        beamlist_x_duration_shape.AddDim(duration_length);
        beamlist_x_duration_shape.AddDim(x_factor);
        Tensor beamlist_x_duration_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_FLOAT, beamlist_x_duration_shape, &beamlist_x_duration_t));

        TensorShape beamlist_score_shape;
        beamlist_score_shape.AddDim(batch_size);
        beamlist_score_shape.AddDim(beamlist_length);
        Tensor beamlist_score_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_FLOAT, beamlist_score_shape, &beamlist_score_t));

        TensorShape beamlist_x_score_shape;
        beamlist_x_score_shape.AddDim(batch_size);
        beamlist_x_score_shape.AddDim(x_factor);
        Tensor beamlist_x_score_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_FLOAT, beamlist_x_score_shape, &beamlist_x_score_t));

        TensorShape beamlist_kmer_shape;
        beamlist_kmer_shape.AddDim(batch_size);
        beamlist_kmer_shape.AddDim(block_length);
        beamlist_kmer_shape.AddDim(beamlist_length);
        Tensor beamlist_kmer_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_INT32, beamlist_kmer_shape, &beamlist_kmer_t));

        TensorShape beamlist_x_kmer_shape;
        beamlist_x_kmer_shape.AddDim(batch_size);
        beamlist_x_kmer_shape.AddDim(x_factor);
        Tensor beamlist_x_kmer_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_INT32, beamlist_x_kmer_shape, &beamlist_x_kmer_t));

        TensorShape merge_id_shape;
        merge_id_shape.AddDim(batch_size);
        merge_id_shape.AddDim(x_factor);
        Tensor merge_id_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_INT64, merge_id_shape, &merge_id_t));

        TensorShape list_pos_shape;
        list_pos_shape.AddDim(batch_size);
        list_pos_shape.AddDim(x_factor);
        Tensor list_pos_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_INT32, list_pos_shape, &list_pos_t));

        TensorShape traceback_shape;
        traceback_shape.AddDim(batch_size);
        traceback_shape.AddDim(block_length);
        traceback_shape.AddDim(beamlist_length);
        Tensor traceback_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_INT32, traceback_shape, &traceback_t));

        TensorShape traceback_x_shape;
        traceback_x_shape.AddDim(batch_size);
        traceback_x_shape.AddDim(x_factor);
        Tensor traceback_x_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_INT32, traceback_x_shape, &traceback_x_t));

        //The next complies, so it will be the base for moving forward
        auto dev = context->eigen_device<Eigen::GpuDevice>();
        auto stream = dev.stream();

        //printf("entering gpu kernel");
        // ----------- full ----------
        dnaseq_beam_decoder_conv_marker_gpu(stream,
                                     (float*)nn_prior_t.data(), (int32_t*)output_t->data(), (float*) output_score_t->data(), (uint64_t*) output_num_scores_t->data(),
                                     (float*)duration_probability_t.data(), (float*)tail_factor_t.data(), (float*)transition_probability_t.data(),
                                     (int32_t*)fwd_primer_t.data(), (int32_t*)bck_primer_t.data(), primer_length,
                                     (int32_t*)offset_t.data(), cw_length,
                                     (int*) n_block_t.data(), marker_length, (int32_t*)marker_t.data(),
                                     (int32_t*)beamlist_current_id_t.data(), (int32_t*)beamlist_x_current_id_t.data(),
                                     (int32_t*)beamlist_parent_id_t.data(), (int32_t*)beamlist_x_parent_id_t.data(),
                                     (int32_t*)beamlist_kmer_seq_len_t.data(), (int32_t*) beamlist_kmer_seq_len_x_t.data(), // tracking beam path lengths
                                     (uint32_t*) beamlist_syndrome_state_t.data(), (uint32_t*) beamlist_syndrome_state_x_t.data(), // tracking syndrome states
                                     (int32_t*)params_t.data(), (int32_t*)numInputs_t.data(),
                                     (uint32_t*) allowed_edges_t.data(), (uint32_t*)term_cs_t.data(), (uint8_t*) term_inp_t.data(), (uint32_t*) term_ns_t.data(), (int32_t*) term_offsets_t.data(),
                                     (int32_t*)beamlist_kmer_t.data(), (int32_t*)beamlist_x_kmer_t.data(),
                                     (float*)beamlist_duration_t.data(), (float*)beamlist_x_duration_t.data(),
                                     (float*)beamlist_score_t.data(), (float*)beamlist_x_score_t.data(),
                                     (int64_t*)merge_id_t.data(), (int32_t*)list_pos_t.data(),
                                     (int32_t*)traceback_t.data(), (int32_t*)traceback_x_t.data(),
                                     block_length, kmer_length, beamlist_length, batch_size, duration_length);
    }
private:
    int number_of_beams_;
};


class DnaseqBeamDecoderBase : public OpKernel {
public:
    explicit DnaseqBeamDecoderBase(OpKernelConstruction* context) : OpKernel(context) {
            OP_REQUIRES_OK(context, context->GetAttr("number_of_beams", &number_of_beams_));
    }

    void Compute(OpKernelContext* context) override {

        // Check the number of input vectors
        DCHECK_EQ(7, context->num_inputs());

        // Obtain input tensors
        const Tensor& nn_prior_t = context->input(0);
        const Tensor& duration_probability_t = context->input(1);
        const Tensor& tail_factor_t = context->input(2);
        const Tensor& transition_probability_t = context->input(3);
        const Tensor& fwd_primer_t = context->input(4); // primer input
        const Tensor& bck_primer_t = context->input(5); // primer input
        const Tensor& offset_t = context->input(6); // offset input

        // kmer dependent dimension sizes
        int kmer_length = 5;
        int num_kmers = 1 << (2 * kmer_length);
        int beamlist_length = number_of_beams_;
        int sortlist_length = 1;
        for (int k = 5 * beamlist_length - 1; k > 0; k >>= 1) { // Find minimum length for sorting expanded beam list
            sortlist_length <<= 1;
        }
        int x_factor = sortlist_length;

        // ------------ Input tensor shape verifications ---------------------
        TensorShape nn_prior_shape = nn_prior_t.shape();
        DCHECK_EQ(nn_prior_shape.dims(), 3);

        TensorShape duration_probability_shape = duration_probability_t.shape();
        DCHECK_EQ(duration_probability_shape.dims(), 2);

        TensorShape tail_factor_shape = tail_factor_t.shape();
        DCHECK_EQ(tail_factor_shape.dims(), 1);

        TensorShape transition_probability_shape = transition_probability_t.shape();
        DCHECK_EQ(transition_probability_shape.dims(), 2);

        TensorShape fwd_primer_shape = fwd_primer_t.shape(); // checking primer_t shape
        DCHECK_EQ(fwd_primer_shape.dims(), 2);

        TensorShape bck_primer_shape = bck_primer_t.shape(); // checking primer_t shape
        DCHECK_EQ(bck_primer_shape.dims(), 2);

        TensorShape offset_shape = offset_t.shape(); // checking offset_t shape
        DCHECK_EQ(offset_shape.dims(), 2);
        // --------------------------------------------------------------------------

        int batch_size = nn_prior_shape.dim_size(0);
        DCHECK_EQ(batch_size, duration_probability_shape.dim_size(0));
        DCHECK_EQ(batch_size, tail_factor_shape.dim_size(0));
        DCHECK_EQ(batch_size, fwd_primer_shape.dim_size(0));
        DCHECK_EQ(batch_size, bck_primer_shape.dim_size(0));
        DCHECK_EQ(batch_size, offset_shape.dim_size(0));

        DCHECK_EQ(fwd_primer_shape.dim_size(1), bck_primer_shape.dim_size(1));
        DCHECK_EQ(4, transition_probability_shape.dim_size(0));
        DCHECK_EQ(num_kmers, transition_probability_shape.dim_size(1));

        int block_length = nn_prior_shape.dim_size(1);
        int duration_length = duration_probability_shape.dim_size(1);
        int primer_length = fwd_primer_shape.dim_size(1); // get length of primer
        int cw_length = offset_shape.dim_size(1); // get length of offset to codeword
        int target_kmer_length = cw_length + 2 * primer_length - kmer_length + 1;

        // Let user know we are here
        /*printf("Decoder called\n");
        printf(" batch size : %d\n", batch_size);
        printf(" block length : %d\n", block_length);
        printf(" primer length : %d\n", primer_length);
        printf(" cw length : %d\n", cw_length);*/
        //printf(" duration length : %d\n", duration_length);

        // Create output tensor for sequence
        TensorShape output_shape;
        output_shape.AddDim(batch_size);
        output_shape.AddDim(target_kmer_length);
        Tensor* output_t = nullptr;
        OP_REQUIRES_OK(context, context->allocate_output(0, output_shape, &output_t));

        TensorShape output_score_shape;
        output_score_shape.AddDim(batch_size);
        Tensor* output_score_t = nullptr;
        OP_REQUIRES_OK(context, context->allocate_output(1, output_score_shape, &output_score_t));
        
        TensorShape output_num_scores_shape;
        output_num_scores_shape.AddDim(batch_size);
        Tensor* output_num_scores_t = nullptr;
        OP_REQUIRES_OK(context, context->allocate_output(2, output_num_scores_shape, &output_num_scores_t));

        // Create temporary tensors for calculations
        TensorShape beamlist_current_id_shape;
        beamlist_current_id_shape.AddDim(batch_size);
        beamlist_current_id_shape.AddDim(beamlist_length);
        Tensor beamlist_current_id_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_INT32, beamlist_current_id_shape, &beamlist_current_id_t));

        TensorShape beamlist_x_current_id_shape;
        beamlist_x_current_id_shape.AddDim(batch_size);
        beamlist_x_current_id_shape.AddDim(x_factor);
        Tensor beamlist_x_current_id_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_INT32, beamlist_x_current_id_shape, &beamlist_x_current_id_t));

        TensorShape beamlist_parent_id_shape;
        beamlist_parent_id_shape.AddDim(batch_size);
        beamlist_parent_id_shape.AddDim(beamlist_length);
        Tensor beamlist_parent_id_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_INT32, beamlist_parent_id_shape, &beamlist_parent_id_t));

        TensorShape beamlist_x_parent_id_shape;
        beamlist_x_parent_id_shape.AddDim(batch_size);
        beamlist_x_parent_id_shape.AddDim(x_factor);
        Tensor beamlist_x_parent_id_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_INT32, beamlist_x_parent_id_shape, &beamlist_x_parent_id_t));

        // AB: Creating tensors for storing length of each beam
        TensorShape beamlist_kmer_seq_len_shape;
        beamlist_kmer_seq_len_shape.AddDim(batch_size);
        beamlist_kmer_seq_len_shape.AddDim(beamlist_length);
        Tensor beamlist_kmer_seq_len_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_UINT32, beamlist_kmer_seq_len_shape, &beamlist_kmer_seq_len_t));

        TensorShape beamlist_kmer_seq_len_x_shape;
        beamlist_kmer_seq_len_x_shape.AddDim(batch_size);
        beamlist_kmer_seq_len_x_shape.AddDim(x_factor);
        Tensor beamlist_kmer_seq_len_x_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_UINT32, beamlist_kmer_seq_len_x_shape, &beamlist_kmer_seq_len_x_t));

        TensorShape beamlist_duration_shape;
        beamlist_duration_shape.AddDim(batch_size);
        beamlist_duration_shape.AddDim(duration_length);
        beamlist_duration_shape.AddDim(beamlist_length);
        Tensor beamlist_duration_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_FLOAT, beamlist_duration_shape, &beamlist_duration_t));

        TensorShape beamlist_x_duration_shape;
        beamlist_x_duration_shape.AddDim(batch_size);
        beamlist_x_duration_shape.AddDim(duration_length);
        beamlist_x_duration_shape.AddDim(x_factor);
        Tensor beamlist_x_duration_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_FLOAT, beamlist_x_duration_shape, &beamlist_x_duration_t));

        TensorShape beamlist_score_shape;
        beamlist_score_shape.AddDim(batch_size);
        beamlist_score_shape.AddDim(beamlist_length);
        Tensor beamlist_score_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_FLOAT, beamlist_score_shape, &beamlist_score_t));

        TensorShape beamlist_x_score_shape;
        beamlist_x_score_shape.AddDim(batch_size);
        beamlist_x_score_shape.AddDim(x_factor);
        Tensor beamlist_x_score_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_FLOAT, beamlist_x_score_shape, &beamlist_x_score_t));

        TensorShape beamlist_kmer_shape;
        beamlist_kmer_shape.AddDim(batch_size);
        beamlist_kmer_shape.AddDim(block_length);
        beamlist_kmer_shape.AddDim(beamlist_length);
        Tensor beamlist_kmer_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_INT32, beamlist_kmer_shape, &beamlist_kmer_t));

        TensorShape beamlist_x_kmer_shape;
        beamlist_x_kmer_shape.AddDim(batch_size);
        beamlist_x_kmer_shape.AddDim(x_factor);
        Tensor beamlist_x_kmer_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_INT32, beamlist_x_kmer_shape, &beamlist_x_kmer_t));

        TensorShape merge_id_shape;
        merge_id_shape.AddDim(batch_size);
        merge_id_shape.AddDim(x_factor);
        Tensor merge_id_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_INT32, merge_id_shape, &merge_id_t));

        TensorShape list_pos_shape;
        list_pos_shape.AddDim(batch_size);
        list_pos_shape.AddDim(x_factor);
        Tensor list_pos_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_INT32, list_pos_shape, &list_pos_t));

        TensorShape traceback_shape;
        traceback_shape.AddDim(batch_size);
        traceback_shape.AddDim(block_length);
        traceback_shape.AddDim(beamlist_length);
        Tensor traceback_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_INT32, traceback_shape, &traceback_t));

        TensorShape traceback_x_shape;
        traceback_x_shape.AddDim(batch_size);
        traceback_x_shape.AddDim(x_factor);
        Tensor traceback_x_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_INT32, traceback_x_shape, &traceback_x_t));

        //The next complies, so it will be the base for moving forward
        auto dev = context->eigen_device<Eigen::GpuDevice>();
        auto stream = dev.stream();

        //printf("entering gpu kernel");
        // ----------- full ----------
        dnaseq_beam_decoder_base_gpu(stream,
                                (float*)nn_prior_t.data(), (int32_t*)output_t->data(), (float*) output_score_t->data(), (uint64_t*) output_num_scores_t->data(),
                                (float*)duration_probability_t.data(), (float*)tail_factor_t.data(), (float*)transition_probability_t.data(),
                                (int32_t*)fwd_primer_t.data(), (int32_t*)bck_primer_t.data(), primer_length, (int32_t*)offset_t.data(), cw_length,
                                (int32_t*)beamlist_current_id_t.data(), (int32_t*)beamlist_x_current_id_t.data(),
                                (int32_t*)beamlist_parent_id_t.data(), (int32_t*)beamlist_x_parent_id_t.data(),
                                (int32_t*)beamlist_kmer_seq_len_t.data(), (int32_t*) beamlist_kmer_seq_len_x_t.data(), // tracking beam path lengths
                                (int32_t*)beamlist_kmer_t.data(), (int32_t*)beamlist_x_kmer_t.data(),
                                (float*)beamlist_duration_t.data(), (float*)beamlist_x_duration_t.data(),
                                (float*)beamlist_score_t.data(), (float*)beamlist_x_score_t.data(),
                                (int32_t*)merge_id_t.data(), (int32_t*)list_pos_t.data(),
                                (int32_t*)traceback_t.data(), (int32_t*)traceback_x_t.data(),
                                block_length, kmer_length, beamlist_length, batch_size, duration_length);
    }
private:
    int number_of_beams_;
};


class DnaseqViterbi : public OpKernel {
public:
    explicit DnaseqViterbi(OpKernelConstruction* context) : OpKernel(context) {}

    void Compute(OpKernelContext* context) override {
        // Check the number of input vectors
        DCHECK_EQ(4, context->num_inputs());

        // Obtain input tensors
        const Tensor& nn_prior_t = context->input(0);
        const Tensor& duration_probability_t = context->input(1);
        const Tensor& tail_factor_t = context->input(2);
        const Tensor& transition_probability_t = context->input(3);

        // kmer dependent dimension sizes
        int kmer_length = 5;
        // OP_REQUIRES_OK(context, context->GetAttr("kmer_length", &kmer_length));
        int num_kmers = 1 << (2 * kmer_length);

        // Input tensor shape verifications
        TensorShape nn_prior_shape = nn_prior_t.shape();
        DCHECK_EQ(nn_prior_shape.dims(), 3);
        TensorShape duration_probability_shape = duration_probability_t.shape();
        DCHECK_EQ(duration_probability_shape.dims(), 2);
        TensorShape tail_factor_shape = tail_factor_t.shape();
        DCHECK_EQ(tail_factor_shape.dims(), 1);
        TensorShape transition_probability_shape = transition_probability_t.shape();
        DCHECK_EQ(transition_probability_shape.dims(), 2);

        int batch_size = nn_prior_shape.dim_size(0);
        DCHECK_EQ(batch_size, duration_probability_shape.dim_size(0));
        DCHECK_EQ(batch_size, tail_factor_shape.dim_size(0));

        DCHECK_EQ(4, transition_probability_shape.dim_size(0));
        DCHECK_EQ(num_kmers, transition_probability_shape.dim_size(1));

        int block_length = nn_prior_shape.dim_size(1);
        int duration_length = duration_probability_shape.dim_size(1);

        // Let user know we are here
        //printf("Viterbi got called\n");
        //printf(" batch size : %d\n", batch_size);
        //printf(" block length : %d\n", block_length);
        //printf(" duration length : %d\n", duration_length);

        // Create output tensor
        TensorShape output_shape;
        output_shape.AddDim(batch_size);
        output_shape.AddDim(block_length);
        Tensor* output_t = nullptr;
        OP_REQUIRES_OK(context, context->allocate_output(0, output_shape, &output_t));

        // Create temporary tensors for calculations

        TensorShape alpha_shape;
        alpha_shape.AddDim(batch_size);
        alpha_shape.AddDim(block_length);
        alpha_shape.AddDim(num_kmers * duration_length);
        Tensor alpha_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_FLOAT, alpha_shape, &alpha_t));

        TensorShape traceback_shape;
        traceback_shape.AddDim(batch_size);
        traceback_shape.AddDim(block_length);
        traceback_shape.AddDim(num_kmers * duration_length);
        Tensor traceback_t;
        OP_REQUIRES_OK(context, context->allocate_temp(DT_INT32, traceback_shape, &traceback_t));

        //The next complies, so it will be the base for moving forward
        auto dev = context->eigen_device<Eigen::GpuDevice>();
        auto stream = dev.stream();

        dnaseq_viterbi_gpu(stream,
            (float*)nn_prior_t.data(), (int32_t*)output_t->data(),
            (float*)duration_probability_t.data(), (float*)tail_factor_t.data(), (float*)transition_probability_t.data(),
            (float*)alpha_t.data(), (int32_t*)traceback_t.data(),
            block_length, kmer_length, batch_size, duration_length);
    }
};

REGISTER_KERNEL_BUILDER(Name("DnaseqLFBS").Device(DEVICE_GPU), DnaseqLFBS);
REGISTER_KERNEL_BUILDER(Name("DnaseqBeam").Device(DEVICE_GPU), DnaseqBeam);
REGISTER_KERNEL_BUILDER(Name("DnaseqViterbi").Device(DEVICE_GPU), DnaseqViterbi);

REGISTER_KERNEL_BUILDER(Name("DnaseqBeamPrimerSearchBrute").Device(DEVICE_GPU), DnaseqBeamPrimerSearchBrute); // brute force
REGISTER_KERNEL_BUILDER(Name("DnaseqBeamPrimerSearch").Device(DEVICE_GPU), DnaseqBeamPrimerSearch); // optimized

REGISTER_KERNEL_BUILDER(Name("DnaseqBeamDecoderConv").Device(DEVICE_GPU), DnaseqBeamDecoderConv);
REGISTER_KERNEL_BUILDER(Name("DnaseqBeamDecoderMarker").Device(DEVICE_GPU), DnaseqBeamDecoderMarker);
REGISTER_KERNEL_BUILDER(Name("DnaseqBeamDecoderConvMarker").Device(DEVICE_GPU), DnaseqBeamDecoderConvMarker);
REGISTER_KERNEL_BUILDER(Name("DnaseqBeamDecoderBase").Device(DEVICE_GPU), DnaseqBeamDecoderBase);

