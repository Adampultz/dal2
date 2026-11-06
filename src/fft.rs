use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};
use rustfft::num_complex::{Complex, Complex32};
use std::sync::Arc;

pub struct Fft {
    forward_fft: Arc<dyn RealToComplex<f32>>,
    inverse_fft: Arc<dyn ComplexToReal<f32>>,
    forward_scratch: Vec<Complex<f32>>,
    inverse_scratch: Vec<Complex<f32>>,
    fft_size: usize,
}

impl Fft {
    pub fn new(fft_size: usize) -> Self {
        let mut planner = RealFftPlanner::<f32>::new();
        let forward_fft = planner.plan_fft_forward(fft_size);
        let inverse_fft = planner.plan_fft_inverse(fft_size);
        let forward_scratch_len = forward_fft.get_scratch_len();
        let inverse_scratch_len = inverse_fft.get_scratch_len();
        let forward_scratch = vec![Complex::new(0.0, 0.0); forward_scratch_len];
        let inverse_scratch = vec![Complex::new(0.0, 0.0); inverse_scratch_len];

        Self {
            forward_fft,
            forward_scratch,
            inverse_scratch,
            fft_size,
            inverse_fft,
        }
    }

    pub fn process_forward(&mut self, input: &mut [f32], output: &mut [Complex<f32>]) {
        self.forward_fft
            .process_with_scratch(input, output, &mut self.forward_scratch)
            .expect("forward FFT failure");
    }

    pub fn process_inverse(&mut self, input: &mut [Complex<f32>], output: &mut [f32]) {
        input[0].im = 0.0;
        input[input.len() - 1].im = 0.0;
        self.inverse_fft
        .process_with_scratch(input, output, &mut self.inverse_scratch)
        .expect("inverse fft failure");
    }

    pub fn fft_size(&self) -> usize {
        self.fft_size
    }
}