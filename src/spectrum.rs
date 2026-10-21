use crate::config::{Config, FftConfig};
use crate::fft::Fft;
use rustfft::num_complex::Complex;
use std::f32::consts::PI;

pub struct Analysis {
    hop_size: usize,
    fft_size: usize,
    num_fft_runs: usize,
    frame_analysis: FrameAnalyzer,
    magnitudes: Vec<f32>,
}

pub struct FrameAnalyzer {
    spectrum: Vec<Complex<f32>>,
    norm_coeff: f32,
    fft: Fft,
    win: Vec<f32>,
    audio_frame: Vec<f32>,
    magnitudes: Vec<f32>,
    num_fft_bins: usize,
}

pub struct LogFilterbank {
    weights: Vec<f32>,
    weights_len: Vec<usize>,
    start_idx_per_band: Vec<usize>,
    mags_filtered_log: Vec<f32>,
    eps: f32,
    normalize_log_mags: bool,
}

impl  LogFilterbank {
    pub fn new(config: &Config, fft_size: usize) ->Self {
        let num_octaves = (config.env.freq_max_hz / config.env.freq_min_hz).log2();
        let num_bands = (num_octaves * config.fft.num_bands_per_octave as f32).ceil() as usize + 1;
        let filter_points: Vec<f32> = (0..(num_bands + 2)).map(|i| config.env.freq_min_hz * 2.0_f32.powf((i as f32 - 1.0_f32) / config.fft.num_bands_per_octave as f32)).collect();
        let fft_resolution = fft_size as f32 / config.audio.sample_rate as f32;
        let mut start_idx_per_band = Vec::new();
        let mut weights = Vec::new();
        let mut weights_len = Vec::new();
        let mags_filtered_log = vec![0.0_f32; num_bands];
        let eps = config.reward.eps;
        let normalize_log_mags = config.reward.normalize_log_mags;
        for i in 0..num_bands {
            let center = filter_points[i + 1] * fft_resolution;
            let l_edge = (filter_points[i] * fft_resolution).min(center - 1.0);
            let u_edge = (filter_points[i + 2] * fft_resolution).max(center + 1.0);
            let l_edge_ceil = l_edge.ceil() as usize;
            start_idx_per_band.push(l_edge.ceil() as usize); 
            let bin_range = u_edge.floor() as usize - l_edge_ceil + 1;
            weights_len.push(bin_range);
            for k in 0..bin_range {
                let idx = k + l_edge_ceil;
                if idx <= center.floor() as usize {
                    weights.push((idx as f32 - l_edge) / (center - l_edge));
                } else {
                    weights.push((u_edge - idx as f32) / (u_edge - center));
                }
            }
        };
            
        Self {
            weights,
            start_idx_per_band,
            weights_len,
            mags_filtered_log,
            eps,
            normalize_log_mags,
        }
    }

    pub fn get_log_filter_bank_len(&self) -> usize {
        self.mags_filtered_log.len()
    }

    pub fn log_filter_bank(&mut self, magnitudes: &Vec<f32>) ->&[f32]{
        self.mags_filtered_log.fill(0.0_f32);
        let mut offset = 0_usize;
        for (i, start) in self.start_idx_per_band.iter().enumerate() {
            let mut bin_sum = 0.0_f32;
            for (k, w) in self.weights[offset..(offset + self.weights_len[i])].iter().enumerate() {
                bin_sum += magnitudes[k + start] * w;
            }
            self.mags_filtered_log[i] = if self.normalize_log_mags {
                ((bin_sum + self.eps).ln() - self.eps.ln()) / -self.eps.ln()
            } else {
                (bin_sum + self.eps).ln()
            };
  
            offset += self.weights_len[i];
        }

        &self.mags_filtered_log
    }
}

impl FrameAnalyzer {
    pub fn new(fft_size: usize) -> Self{
        let num_fft_bins = fft_size / 2 + 1;
        let spectrum: Vec<Complex<f32>> = vec![Complex::new(0.0, 0.0); num_fft_bins];
        let audio_frame = vec![0.0_f32; fft_size];
        let win: Vec<f32> = (0..fft_size)
            .map(|i| 0.5 * (1.0 - f32::cos((PI * 2.0_f32 * i as f32) / fft_size as f32)))
            .collect();
        let norm_coeff: f32 = 2.0 / win.iter().sum::<f32>();
        let magnitudes = vec![0.0_f32; num_fft_bins];
        let fft = Fft::new(fft_size);

        Self {
            spectrum,
            win,
            norm_coeff,
            fft,
            magnitudes,
            audio_frame,
            num_fft_bins,
        }
    }

    pub fn get_magnitudes_norm_frame(&mut self, audio_frame: &[f32]) -> &[f32]{
        self.audio_frame.copy_from_slice(audio_frame);

        for (s, w) in self.audio_frame.iter_mut().zip(self.win.iter()) {
            *s *= w;
        }

        self.fft.process_forward(&mut self.audio_frame, &mut self.spectrum);
        for (m, c) in self.magnitudes.iter_mut().zip(&self.spectrum) {
            *m = c.norm() * self.norm_coeff;
        }

        &self.magnitudes
    }

    pub fn get_num_fft_bins(&self) -> usize {
        self.num_fft_bins
    }
}

impl Analysis {
    pub fn new(fft_size: usize, config: &FftConfig) -> Self {
        let hop_size = (fft_size / config.hop_size_divisor) as usize;
        let num_fft_runs = (config.audio_chunk_size - fft_size) / hop_size + 1;
        let frame_analysis = FrameAnalyzer::new(fft_size);
        let magnitudes = vec![0.0_f32; frame_analysis.get_num_fft_bins()];

        Self {
            hop_size,
            fft_size,
            num_fft_runs,
            frame_analysis,
            magnitudes,
        }
    }

    pub fn get_mag_avg_per_chunk(&mut self, audio_chunk: &[f32]) -> &[f32] {
            self.magnitudes.fill(0.0);
            let mut buffer_offset = 0_usize;
            for _i in 0..self.num_fft_runs {
                let buffer_end = buffer_offset + self.fft_size;
                
                let mags_scratch_pad = self.frame_analysis.get_magnitudes_norm_frame(
                    &audio_chunk[buffer_offset..buffer_end]);

                for (m, s) in self.magnitudes.iter_mut().zip(mags_scratch_pad) {
                    *m += s;
                }

                buffer_offset += self.hop_size;
            }
            // Divide the summed magnitudes by the number of runs
            for m in self.magnitudes.iter_mut() {
                *m /= self.num_fft_runs as f32;
            };
            &self.magnitudes
        }

        pub fn get_magnitudes(&self) -> &[f32]{
            &self.magnitudes
        }
    
    pub fn get_num_bins(&self) -> usize {
        self.frame_analysis.get_num_fft_bins()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const AMPLITUDE: f32 = 0.5;
    const BIN: usize = 100;
    const TOLERANCE: f32 = 1e-3;

    fn assert_close(actual: f32, expected: f32, what: &str) {
        assert!(
            (actual - expected).abs() < TOLERANCE,
            "{what}: expected {expected}, got {actual}"
        );
    }

    /// A sine with exactly `bin` cycles per `fft_size` samples. Its frequency
    /// falls exactly on FFT bin `bin` (independent of the sample rate), and any
    /// frame of `fft_size` consecutive samples contains a whole number of cycles.
    fn on_bin_sine(len: usize, fft_size: usize, bin: usize, amplitude: f32) -> Vec<f32> {
        (0..len)
            .map(|n| amplitude * (2.0 * PI * bin as f32 * n as f32 / fft_size as f32).sin())
            .collect()
    }

    /// Expected spectrum of an on-bin sine with a Hann window and the
    /// "peak = amplitude" normalization: the bin itself shows the amplitude,
    /// its two neighbours half of it (the Hann window's main lobe), all bins
    /// further away nothing.
    fn assert_on_bin_spectrum(mags: &[f32], fft_size: usize) {
        assert_eq!(mags.len(), fft_size / 2 + 1, "number of bins");
        assert_close(mags[BIN], AMPLITUDE, "peak bin");
        assert_close(mags[BIN - 1], AMPLITUDE / 2.0, "lower neighbour");
        assert_close(mags[BIN + 1], AMPLITUDE / 2.0, "upper neighbour");
        assert_close(mags[BIN + 50], 0.0, "far-away bin");
    }

    #[test]
    fn frame_analyzer_peak_equals_amplitude_for_on_bin_sine() {
        let fft_size = 1024;
        let mut analyzer = FrameAnalyzer::new(fft_size);
        let frame = on_bin_sine(fft_size, fft_size, BIN, AMPLITUDE);

        let mags = analyzer.get_magnitudes_norm_frame(&frame);

        assert_on_bin_spectrum(mags, fft_size);
    }

    /// Analyzes the same chunk twice. The averaged spectrum must be correct and
    /// identical both times: this fails if the accumulator isn't reset between
    /// chunks (the second average would double).
    #[test]
    fn analysis_averages_frames_and_resets_between_chunks() {
        let fft_size = 1024;
        let config = FftConfig {
            fft_scales: vec![fft_size],
            audio_chunk_size: 4096,
            hop_size_divisor: 4,
            cutoff_freq: 8000.0,
            num_bands_per_octave: 12,
        };
        let mut analysis = Analysis::new(fft_size, &config);
        let chunk = on_bin_sine(config.audio_chunk_size, fft_size, BIN, AMPLITUDE);

        for _ in 0..2 {
            let averaged = analysis.get_mag_avg_per_chunk(&chunk);
            assert_on_bin_spectrum(averaged, fft_size);
        }
    }
}

