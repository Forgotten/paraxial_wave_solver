/* Standalone macOS experiment. Not a production JAX binding.
   Complex interleaved input/output, split-complex scratch, cached FFT setup.
   Each iteration computes ifft2(fft2(x)*multiplier), normalized like NumPy.
   Include layout conversion in every iteration to model an interleaved ABI. */
#include <Accelerate/Accelerate.h>
#include <stdlib.h>

typedef struct {
  int logn;
  size_t n;
  FFTSetup single;
  FFTSetupD dual;
  float *r, *i, *tr, *ti;
  double *rd, *id, *trd, *tid;
} Plan;

void *make_plan(int logn) {
  if (logn < 1 || logn > 13) return NULL;
  Plan *p = calloc(1, sizeof(Plan));
  if (!p) return NULL;
  p->logn = logn;
  p->n = (size_t)1 << logn;
  size_t count = p->n*p->n;
  p->single = vDSP_create_fftsetup(logn, kFFTRadix2);
  p->dual = vDSP_create_fftsetupD(logn, kFFTRadix2);
  p->r = malloc(count*sizeof(float)); p->i = malloc(count*sizeof(float));
  p->rd = malloc(count*sizeof(double)); p->id = malloc(count*sizeof(double));
  p->tr = malloc(count*sizeof(float)); p->ti = malloc(count*sizeof(float));
  p->trd = malloc(count*sizeof(double)); p->tid = malloc(count*sizeof(double));
  if (!p->tr || !p->ti || !p->trd || !p->tid) abort();
  if (!p->single || !p->dual || !p->r || !p->i || !p->rd || !p->id) abort();
  return p;
}

void run32(void *opaque, const float *input, const float *multiplier,
           float *output, int repetitions) {
  Plan *p = opaque;
  size_t count = p->n*p->n;
  DSPSplitComplex data = {p->r, p->i};
  DSPSplitComplex scratch = {p->tr, p->ti};
  const float *source = input;
  for (int step=0; step<repetitions; ++step) {
    vDSP_ctoz((const DSPComplex *)source, 2, &data, 1, count);
#ifdef USE_SCRATCH
    vDSP_fft2d_zipt(p->single, &data, 1, p->n, &scratch, p->logn, p->logn, FFT_FORWARD);
#else
    vDSP_fft2d_zip(p->single, &data, 1, p->n, p->logn, p->logn, FFT_FORWARD);
#endif
    for (size_t j=0; j<count; ++j) {
      float a=p->r[j], b=p->i[j], c=multiplier[2*j], d=multiplier[2*j+1];
      p->r[j]=a*c-b*d; p->i[j]=a*d+b*c;
    }
#ifdef USE_SCRATCH
    vDSP_fft2d_zipt(p->single, &data, 1, p->n, &scratch, p->logn, p->logn, FFT_INVERSE);
#else
    vDSP_fft2d_zip(p->single, &data, 1, p->n, p->logn, p->logn, FFT_INVERSE);
#endif
    float scale=1.f/count;
    vDSP_vsmul(p->r, 1, &scale, p->r, 1, count);
    vDSP_vsmul(p->i, 1, &scale, p->i, 1, count);
    vDSP_ztoc(&data, 1, (DSPComplex *)output, 2, count);
    source=output;
  }
}

void run64(void *opaque, const double *input, const double *multiplier,
           double *output, int repetitions) {
  Plan *p = opaque;
  size_t count = p->n*p->n;
  DSPDoubleSplitComplex data = {p->rd, p->id};
  DSPDoubleSplitComplex scratch = {p->trd, p->tid};
  const double *source = input;
  for (int step=0; step<repetitions; ++step) {
    vDSP_ctozD((const DSPDoubleComplex *)source, 2, &data, 1, count);
#ifdef USE_SCRATCH
    vDSP_fft2d_ziptD(p->dual, &data, 1, p->n, &scratch, p->logn, p->logn, FFT_FORWARD);
#else
    vDSP_fft2d_zipD(p->dual, &data, 1, p->n, p->logn, p->logn, FFT_FORWARD);
#endif
    for (size_t j=0; j<count; ++j) {
      double a=p->rd[j], b=p->id[j], c=multiplier[2*j], d=multiplier[2*j+1];
      p->rd[j]=a*c-b*d; p->id[j]=a*d+b*c;
    }
#ifdef USE_SCRATCH
    vDSP_fft2d_ziptD(p->dual, &data, 1, p->n, &scratch, p->logn, p->logn, FFT_INVERSE);
#else
    vDSP_fft2d_zipD(p->dual, &data, 1, p->n, p->logn, p->logn, FFT_INVERSE);
#endif
    double scale=1./count;
    vDSP_vsmulD(p->rd, 1, &scale, p->rd, 1, count);
    vDSP_vsmulD(p->id, 1, &scale, p->id, 1, count);
    vDSP_ztocD(&data, 1, (DSPDoubleComplex *)output, 2, count);
    source=output;
  }
}

void free_plan(void *opaque) {
  Plan *p=opaque;
  vDSP_destroy_fftsetup(p->single); vDSP_destroy_fftsetupD(p->dual);
  free(p->tr); free(p->ti); free(p->trd); free(p->tid);
  free(p->r); free(p->i); free(p->rd); free(p->id); free(p);
}
