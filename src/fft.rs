use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};
use rustfft::num_complex::Complex;
use std::sync::Arc;

pub struct Fft {
    forward_fft: Arc<dyn RealToComplex<f32>>,
    scratch: Vec<Complex<f32>>,
    fft_size: usize,
}

impl Fft {
    pub fn new(fft_size: usize) -> Self {
        let mut planner = RealFftPlanner::<f32>::new();
        let forward_fft = planner.plan_fft_forward(fft_size);
        let scratch_len = forward_fft.get_scratch_len();
        let scratch = vec![Complex::new(0.0, 0.0); scratch_len];

        Self {
            forward_fft,
            scratch,
            fft_size,
        }
    }

    pub fn process_forward(&mut self, input: &mut [f32], output: &mut [Complex<f32>]) {
        self.forward_fft
            .process_with_scratch(input, output, &mut self.scratch)
            .expect("forward FFT failure");
    }

    pub fn fft_size(&self) -> usize {
        self.fft_size
    }
}