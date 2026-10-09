use crate::fft::{self, Fft};
use rustfft::num_complex::Complex;
use std::f32::consts::PI;
use crate::config::FftConfig;

pub struct Analysis {
    audio_buffer: Vec<f32>,
    spectrum: Vec<Complex<f32>>,
    win: Vec<f32>,
    magnitudes: Vec<f32>,
    norm_coeff: f32,
    fft: Fft,
    fft_size: usize,
    audio_buf_count: usize,
    hop_size: usize,
    audio_scratch_pad: Vec<f32>,
    num_fft_runs: usize,
    config: FftConfig,
}

impl Analysis {
    pub fn new(fft_size: usize, config: FftConfig) -> Self {
        let config = config;
        let fft = Fft::new(fft_size);
        let audio_buffer = vec![0.0_f32; config.audio_chunk_size];
        let num_fft_bins = fft_size / 2 + 1;
        let magnitudes = vec![0.0_f32; num_fft_bins];
        let spectrum: Vec<Complex<f32>> = vec![Complex::new(0.0, 0.0); num_fft_bins];
        let win: Vec<f32> = (0..fft_size)
            .map(|i| 0.5 * (1.0 - f32::cos((PI * 2.0_f32 * i as f32) / fft_size as f32)))
            .collect();
        let norm_coeff: f32 = 2.0 / hann_win.iter().sum::<f32>();
        let hop_size = (fft_size / config.hop_size_divisor) as usize;
        let num_fft_runs = (config.audio_chunk_size - fft_size) / hop_size + 1;
        let audio_scratch_pad = vec![0.0_f32; fft_size];


        Self {
            fft_size,
            spectrum,
            win,
            audio_buffer,
            audio_buf_count: 0,
            fft,
            magnitudes,
            norm_coeff,
            config,
            hop_size,
            num_fft_runs,
            audio_scratch_pad,
        }
    }

    pub fn get_mag_avg_per_chunk(&mut self, sample: f32) -> Option<&[f32]>{
        self.audio_buffer[self.audio_buf_count] = sample;
        self.audio_buf_count += 1;
        if self.audio_buf_count >= self.config.audio_chunk_size {
            let mut buffer_offset = 0_usize;
            for i in 0..self.num_fft_runs {
                let buffer_end = ((i + 1) * buffer_offset) - 1;
                self.audio_scratch_pad.copy_from_slice(&self.audio_buffer[buffer_offset..buffer_end]); 

                let mags = get_bin_magnitudes(&mut self.audio_scratch_pad, self.win,  );

                let _ = self.magnitudes.iter_mut().zip(mags).map(|(m, a)| *m += a);
                buffer_offset += self.hop_size;
            }
            // return Some(&self.magnitudes)
        }
        None
    }

}
                /// Returns the normalized magnitud

        pub fn get_bin_magnitudes(
            audio: &mut Vec<f32>, 
            fft: &mut Fft,
            window: &Vec<f32>, 
            spectrum: &mut Vec<Complex<f32>>, 
            magnitudes: &mut Vec<f32>,
            norm_coeff: f32,
            ) {
            for (s, w) in audio.iter_mut().zip(window.iter()) {
                *s *= w;
            }
            fft.process_forward( audio, spectrum);
            for (m,c) in magnitudes.iter_mut().zip(spectrum) {
            *m = c.norm() * norm_coeff;
            };
        } 