use crate::config::{Config, FftConfig, RewardConfig};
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

pub struct PeakAnalysis {
    log_mags: Vec<f32>,
    bin_index: Vec<(usize, usize)>,
    median_mags: Vec<f32>,
    median_scratch_vec: Vec<f32>,
    bin_candidates: Vec<(usize, f32)>,
    selected_peaks: Vec<(usize, f32)>,
    peak_freqs: Vec<f32>,
    peak_amps: Vec<f32>,
}

impl PeakAnalysis {
    pub fn new(num_peaks: usize, num_bins: usize, config: &FftConfig) ->Self {
        let selected_peaks = Vec::with_capacity(num_peaks);
        let log_mags = vec![0.0_f32; num_bins];
        let median_mags = vec![0.0_f32; num_bins];
        // let mut bin_index = vec![(0_usize, 0_usize); num_bins];
        let half_min = (config.envelope_minimum_bins / 2) as f32;
        let mut max_win_size = 0_usize;
        let bin_index: Vec<(usize, usize)> = (0..num_bins).map(|i| {
            let i_f = i as f32;
            let oct_start = i_f * 2.0_f32.powf(-config.envelope_width);
            let oct_end = i_f * 2.0_f32.powf(config.envelope_width);
            let start = oct_start.min(i_f - half_min).floor();
            let end = oct_end.max(i_f + half_min).ceil();
            let start = start.max(1.0) as usize;
            let end = end.min((num_bins - 1) as f32) as usize;
            if (end - start + 1) > max_win_size {max_win_size = end - start + 1};
            (start, end)
            }
        ).collect();
        let median_scratch_vec= vec![0.0_f32; max_win_size];
        let bin_candidates: Vec<(usize, f32)> = Vec::with_capacity(num_bins / 2 + 1);
        let peak_freqs = Vec::with_capacity(num_peaks);
        let peak_amps = Vec::with_capacity(num_peaks);

        Self {
            log_mags,
            bin_index,
            median_mags,
            median_scratch_vec,
            bin_candidates,
            selected_peaks,
            peak_freqs,
            peak_amps,
        }
    }

    fn log_magnitudes(&mut self, magnitudes: &[f32], config: &RewardConfig) -> &Vec<f32> {
        for (i, val) in magnitudes.iter().enumerate() {
            self.log_mags[i] = (*val + config.eps).ln();
        };

        &self.log_mags
    }

    fn median_bin(&mut self) -> &Vec<f32> {
        for (i, val) in self.median_mags.iter_mut().enumerate() {
                let bin = self.bin_index[i];
                let length = bin.1 - bin.0 + 1;
                self.median_scratch_vec[0..length].copy_from_slice(&self.log_mags[bin.0..=bin.1]);
                let (_before, median, _after) = self.median_scratch_vec[0..length]
                    .select_nth_unstable_by(length / 2, |a,b| b.total_cmp(a));
                *val = *median;
        }
        &self.median_mags
    }  

    pub fn freqs_amps(&mut self, magnitudes: &[f32], config: &Config) ->(&[f32], &[f32]) {
        self.log_magnitudes(magnitudes, &config.reward);
        self.median_bin();
        bin_candidates(&self.log_mags, 
            &self.median_mags, 
            &mut self.bin_candidates,
            config.fft.minimum_contrast_db,
            config.fft.absolute_floor_db);
        select_bins_greedy(&mut self.bin_candidates, 
            &mut self.selected_peaks, 
            config.fft.minimum_spacing_cents,
            config.fft.minimum_spacing_bins,
            config.env.k);
        get_freqs_amps(&mut self.selected_peaks,
            &self.log_mags, 
            &mut self.peak_freqs, 
            &mut self.peak_amps,
            config.audio.sample_rate, 
            config.fft.fft_scales[config.env.obs_mag_scale_id]);

        (&self.peak_freqs, &self.peak_amps)
    }

}

///Takes a vector of log magnitudes, a vector of median bins, and populates a vector with peak candidates///
    fn bin_candidates(log_magnitudes: &[f32], 
        median_bins: &[f32], 
        bin_candidates: &mut Vec<(usize, f32)>, 
        contrast_thresh_db: f32,
        floor_thresh_db: f32){
        let con_thresh_log = contrast_thresh_db * 10.0_f32.ln() / 20.0;
        let floor_thresh_log = floor_thresh_db * 10.0_f32.ln() / 20.0;
        let mut max_mag_log = f32::NEG_INFINITY;
        bin_candidates.clear();
        for i in 1..(log_magnitudes.len() - 1) {
            if log_magnitudes[i] > max_mag_log {max_mag_log = log_magnitudes[i]}
        };

        for i in 1..(log_magnitudes.len() - 1) {
            let value = log_magnitudes[i];
            if value > log_magnitudes[i - 1] && value > log_magnitudes[i + 1] && value > (max_mag_log + floor_thresh_log) {
                let cand_val = value - median_bins[i];
                if cand_val > con_thresh_log {bin_candidates.push((i, cand_val))}};
        };
        //Sort candidates in descending order
        bin_candidates.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
    }

    /// Filter the peak candidates according to the distance in cents and bins ///
    fn select_bins_greedy(bin_candidates: &mut Vec<(usize, f32)>,
        selected_peaks: &mut Vec<(usize, f32)>,
        min_spacing_cents: f32,
        min_spacing_bins: usize,
        num_selections: usize) {

            selected_peaks.clear();
            // Iterate over the candidates
            for i in 0..bin_candidates.len() {
                    let mut unique_peak = true;
                    // Compare each candidate to every already selected peak
                    for n in selected_peaks.iter() {
                        let distance_cents = (1200.0 * (bin_candidates[i].0 as f32 / n.0 as f32).log2()).abs();
                        let distance_bins = bin_candidates[i].0.abs_diff(n.0);
                        // If the candidate is below the distance threshold, terminate the loop
                        if distance_cents < min_spacing_cents || distance_bins < min_spacing_bins {
                            unique_peak = false;
                            break
                        }
                    }
                    // Only push candidate if it is above the threhold
                    if unique_peak {selected_peaks.push(bin_candidates[i])};
                    // If number of selected peaks is equal to number of strings/oscillators
                    if selected_peaks.len() >= num_selections {break};          
            }
    }

    fn get_freqs_amps(selected_peaks: &mut Vec<(usize, f32)>, 
        log_magnitudes: &[f32],
        peak_freqs: &mut Vec<f32>,
        peak_amps: &mut Vec<f32>,
        sample_rate: usize,
        fft_size: usize) {
            // Sort by ascending frequency
            selected_peaks.sort_unstable_by(|a, b| a.0.cmp(&b.0));
            peak_freqs.clear();
            peak_amps.clear();
            for (i, _val) in selected_peaks.iter() {
                let idx = *i;
                let a = log_magnitudes[idx - 1];
                let b = log_magnitudes[idx];
                let c = log_magnitudes[idx + 1];
                let offset = 0.5 * (a - c) / (a - 2.0 * b + c);
                let height = b - 0.25 * (a - c) * offset;
                let freq = (idx as f32 + offset) * sample_rate as f32 / fft_size as f32;
                let amps = height.exp();
                peak_freqs.push(freq);
                peak_amps.push(amps);
            }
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

    // /// Analyzes the same chunk twice. The averaged spectrum must be correct and
    // /// identical both times: this fails if the accumulator isn't reset between
    // /// chunks (the second average would double).
    // #[test]
    // fn analysis_averages_frames_and_resets_between_chunks() {
    //     let fft_size = 1024;
    //     let config = FftConfig {
    //         fft_scales: vec![fft_size],
    //         audio_chunk_size: 4096,
    //         hop_size_divisor: 4,
    //         cutoff_freq: 8000.0,
    //         num_bands_per_octave: 12,
    //     };
    //     let mut analysis = Analysis::new(fft_size, &config);
    //     let chunk = on_bin_sine(config.audio_chunk_size, fft_size, BIN, AMPLITUDE);

    //     for _ in 0..2 {
    //         let averaged = analysis.get_mag_avg_per_chunk(&chunk);
    //         assert_on_bin_spectrum(averaged, fft_size);
    //     }
    // }
}

